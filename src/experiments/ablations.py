"""Ablation matrix of the co-evolved defender (Milestone 5).

Usage:
    python -m src.experiments.ablations --config configs/ablations.yaml
    python -m src.experiments.ablations --stage eval     # re-score the saved models
    python -m src.experiments.ablations --quick          # smoke run

Every variant is trained from scratch with the Milestone 3 hyper-parameters on the *same number* of labelled
episodes with the *same seeds*, and changes one component of ``full``:

| variant | archive | temporal memory | heterogeneous graph |
|---|---|---|---|
| ``full`` | yes | yes | yes |
| ``no_archive`` | latest generation only | yes | yes |
| ``no_temporal`` | yes | no (static snapshots) | yes |
| ``homogeneous`` | yes | yes | no (one node type, one edge type) |
| ``homogeneous_wide`` | yes | yes | no, but widened to the parameter count of ``full`` |

``no_modifies`` is a *shortcut control*, not a component: it keeps the whole model but hides the two modify-count
features. Before the fix, layering agents were the only accounts that ever modified an order, so those features named
the attacker; benign market makers, execution algorithms and large passive traders now amend orders too
(``EpisodeConfig.benign_modify_prob``), and this control checks that the modify counts no longer carry the result.
``shortcut_check`` also re-scores the finished Milestone 3 and 4 defenders with the features hidden.

- *Archive*: the co-evolution episodes of all three Milestone 4 rounds. Without it, the same seeds, scripted
  attackers and market conditions are re-simulated with every RL policy drawn from the final generation. This
  isolates *which policies* the defender sees. The Milestone 4 ``no_archive`` lineage also saw a third of the new
  episodes, so it mixed two effects; its result is quoted next to this one.
- *Homogeneous*: ``gnn_model.homogeneous_graph``. Removing types also removes most parameters, which is why
  ``homogeneous_wide`` exists.

Training from scratch rather than through the minimax loop keeps the attackers fixed, so variants differ only in
the ablated part. ``full`` is therefore *not* the Milestone 4 defender ``coevo_g3``.

Evaluation uses the Milestone 4 H2 episodes, which no variant trains on. Uncertainty has two sources: episodes
(paired bootstrap of the seed-averaged PR-AUC difference) and training seeds (reported individually).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from src.defender.gnn_model import GNNConfig, TemporalHeteroGNN, predict, train_gnn
from src.evaluation.h2_evaluation import load_config as load_coevolution_config
from src.evaluation.metrics import best_f1_threshold, detection_metrics, recall_by_type
from src.simulator.config import SimulationConfig, from_dict
from src.training.coevolution import (
    BaseDefender,
    CoevolutionConfig,
    EpisodeSpec,
    PolicyArchive,
    PolicyRef,
    _loader,
    _metas,
    final_scores,
    load_base_defender,
    parallel,
    simulate_and_cache,
)
from src.utils.io import load_yaml, save_json, save_yaml

LABELS = {"full": "Full model", "no_archive": "No policy archive", "no_temporal": "No temporal memory",
          "homogeneous": "Homogeneous graph", "homogeneous_wide": "Homogeneous, matched size",
          "no_modifies": "Modify counts hidden"}
GROUPS = {"heldout_pooled": ["heldout_family", "heldout_regime", "heldout_policy"], "heldout_family": ["heldout_family"],
          "heldout_policy": ["heldout_policy"], "in_distribution": ["in_distribution"]}
GROUP_TITLES = {"heldout_pooled": "All held-out splits", "heldout_family": "Held-out families",
                "heldout_policy": "Held-out PPO policies", "in_distribution": "Archive policies"}


@dataclass
class Variant:
    """One cell of the matrix. The defaults are ``full``."""

    name: str
    archive: bool = True
    temporal: bool = True
    heterogeneous: bool = True
    modifies: bool = True  # False: shortcut control
    match_parameters: bool = False  # widen until the parameter count is that of the full model

    def removed(self) -> list[str]:
        return [c for c in ("archive", "temporal", "heterogeneous", "modifies") if not getattr(self, c)]

    def gnn_config(self, base: dict[str, Any], seed: int) -> GNNConfig:
        cfg = dataclasses.replace(GNNConfig(**base), temporal=self.temporal, heterogeneous=self.heterogeneous,
                                  use_modifies=self.modifies, seed=seed)
        return matched_width(cfg, count_parameters(GNNConfig(**base))) if self.match_parameters else cfg


def default_variants() -> list[Variant]:
    return [Variant("full"), Variant("no_archive", archive=False), Variant("no_temporal", temporal=False),
            Variant("homogeneous", heterogeneous=False),
            Variant("homogeneous_wide", heterogeneous=False, match_parameters=True), Variant("no_modifies", modifies=False)]


@dataclass
class AblationConfig:
    run_name: str = "default"
    output_dir: str = "results/ablations"
    coevolution_config: str = "configs/coevolution.yaml"  # must point at a finished Milestone 4 run
    workers: int = 3
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    n_boot: int = 1_000
    latest_policy_seed: int = 0
    max_episodes: int | None = None  # smoke runs only: cap on train episodes
    gnn: dict[str, Any] = field(default_factory=dict)  # overrides of the Milestone 3 GNN settings
    variants: list[Variant] = field(default_factory=default_variants)

    def __post_init__(self) -> None:
        self.variants = [v if isinstance(v, Variant) else from_dict(Variant, v) for v in self.variants]
        names = [v.name for v in self.variants]
        if len(set(names)) != len(names) or "full" not in names:
            raise ValueError("variants need unique names including 'full'")
        for v in self.variants:
            if len(v.removed()) != int(v.name != "full"):
                raise ValueError(f"{v.name}: a controlled ablation removes exactly one component (full removes none)")

    @property
    def run_path(self) -> Path:
        return Path(self.output_dir) / self.run_name


def count_parameters(cfg: GNNConfig) -> int:
    return sum(p.numel() for p in TemporalHeteroGNN(cfg).parameters())


def matched_width(cfg: GNNConfig, target: int) -> GNNConfig:
    """``cfg`` with the hidden width whose parameter count is closest to ``target``."""
    widths = range(cfg.hidden, 8 * cfg.hidden, 2)
    best = min(widths, key=lambda h: abs(count_parameters(dataclasses.replace(cfg, hidden=h)) - target))
    return dataclasses.replace(cfg, hidden=best)


# ------------------------------------------------------------------ data
def latest_only_spec(meta: dict, latest: list[PolicyRef], rng: np.random.Generator) -> EpisodeSpec:
    """The same episode (seed, scripted attackers, market) with each RL policy drawn from the final generation."""
    spec = dict(meta["spec"])
    policies = [latest[int(rng.integers(len(latest)))] for _ in spec["policies"]]
    return EpisodeSpec(**{**spec, "split": spec["split"].replace("coevo_", "latest_"), "policies": policies})


@dataclass
class Dataset:
    """Cached episodes: (directory, meta) pairs."""

    train: list[tuple[Path, dict]]
    val: list[tuple[Path, dict]]


def build_datasets(ab: AblationConfig, sim: SimulationConfig, coevo: CoevolutionConfig, base: BaseDefender,
                   need_latest: bool, log) -> dict[bool, Dataset]:
    """archive? -> the training and validation episodes. Both have the same size, seeds and Milestone 3 replay."""
    cache = coevo.run_path / "cache"
    archive = PolicyArchive.load(coevo.run_path / "archive.json")
    new = {k: [m for g in range(1, coevo.generations + 1) for m in _metas(cache, f"coevo_{k}_g{g}")] for k in ("train", "val")}
    if not new["train"] or not new["val"]:
        raise FileNotFoundError(f"{cache} has no co-evolution episodes: run the Milestone 4 experiment first")
    if ab.max_episodes is not None:
        new = {k: ms[-ab.max_episodes:] for k, ms in new.items()}
    m3 = {"train": [(base.episode_dir(m), m) for m in base.train_metas], "val": [(base.episode_dir(m), m) for m in base.val_metas]}

    def dataset(metas: dict[str, list[dict]], root: Path) -> Dataset:
        return Dataset(*(m3[k] + [(root / f"{m['split']}_{m['seed']}", m) for m in metas[k]] for k in ("train", "val")))

    out = {True: dataset(new, cache)}
    if need_latest:
        latest = archive.generation(archive.latest_generation)
        rng = np.random.default_rng(ab.latest_policy_seed)
        specs = {k: [latest_only_spec(m, latest, rng) for m in ms] for k, ms in new.items()}
        root, e = ab.run_path / "cache", coevo.episodes
        jobs = [(s, coevo.env, sim, root, base.window_s, base.first_snapshot_s, e.inject_start_min_s, e.inject_start_max_s)
                for k in specs for s in specs[k]]
        log(f"[data] {len(jobs)} latest-generation episodes")
        metas = parallel(simulate_and_cache, jobs, ab.workers)
        n = len(specs["train"])
        out[False] = dataset({"train": metas[:n], "val": metas[n:]}, root)
    if ab.max_episodes is not None:
        out = {k: Dataset(d.train[-ab.max_episodes:], d.val[-ab.max_episodes:]) for k, d in out.items()}
    return out


def check_isolation(datasets: dict[bool, Dataset], eval_metas: list[dict], archive: PolicyArchive) -> None:
    """No evaluation seed, held-out family or non-archive policy in any variant's training data."""
    eval_seeds = {m["seed"] for m in eval_metas}
    allowed = {"spoofer", "layering"} | {e.agent_type for e in archive.entries}
    for d in datasets.values():
        for _, m in d.train + d.val:
            positives = {t for t, y in zip(m["agent_types"], m["labels"]) if y}
            if m["seed"] in eval_seeds or positives - allowed:
                raise ValueError(f"training episode {m['split']}_{m['seed']} leaks evaluation data: {positives - allowed}")


# ------------------------------------------------------------------ train and score
def train_variant(variant: Variant, seed: int, gnn: dict[str, Any], data: Dataset, out: Path) -> dict:
    """Worker: train one (variant, seed), pick its threshold on validation, save both."""
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    cfg = variant.gnn_config(gnn, seed)
    train, val = ([_loader(p / "graphs.pt", m["labels"]) for p, m in part] for part in (data.train, data.val))
    model, history = train_gnn(train, val, cfg)
    y, s = final_scores(model, val)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    info = {"variant": variant.name, "seed": seed, "threshold": best_f1_threshold(y, s), "config": dataclasses.asdict(cfg),
            "parameters": sum(p.numel() for p in model.parameters()), "epochs": len(history),
            "val_auprc": float(average_precision_score(y, s)), "train_episodes": len(train), "train_s": time.perf_counter() - t0}
    save_json(info, out.with_suffix(".json"))
    return info


def score_variants(eval_dirs: list[tuple[Path, dict]], models: dict[str, TemporalHeteroGNN]) -> pd.DataFrame:
    """Last-snapshot risk of every active account of every evaluation episode, one column per model."""
    parts = []
    for path, m in eval_dirs:
        graphs = torch.load(path / "graphs.pt", weights_only=False)
        df = pd.DataFrame({"split": m["split"].removeprefix("h2_"), "episode": m["seed"], "agent_type": m["agent_types"],
                           "label": m["labels"]})
        for name, model in models.items():
            df[name] = predict(model, graphs)[-1]
        parts.append(df[graphs[-1]["account"].x[:, 0].numpy() > 0])
    return pd.concat(parts, ignore_index=True)


def shortcut_check(eval_dirs: list[tuple[Path, dict]], coevo: CoevolutionConfig, base: BaseDefender) -> pd.DataFrame:
    """The finished Milestone 3 and 4 defenders, as they are and with the modify counts hidden (no retraining)."""
    final = json.loads((coevo.run_path / "defenders.json").read_text(encoding="utf-8"))["coevo"][-1]
    stored = {"Milestone 3 GNN": (base.gnn_path, base.bundle["thresholds"]["gnn"]), "Milestone 4 co-evolved GNN": (final["path"], final["threshold"])}
    models = {}
    for name, (path, _) in stored.items():
        for use in (True, False):
            m = TemporalHeteroGNN(GNNConfig(**{**base.gnn_config, "use_modifies": use}))
            m.load_state_dict(torch.load(path, weights_only=True))
            models[f"{name}|{use}"] = m.eval()
    frame = score_variants(eval_dirs, models)
    rows = []
    for col in models:
        name, use = col.split("|")
        row = {"defender": name, "modify_counts": "visible" if use == "True" else "hidden"}
        for group, splits in GROUPS.items():
            p = frame[frame["split"].isin(splits)]
            # a group without positives (only in tiny smoke runs) has no PR-AUC
            row[f"auprc_{group}"] = (average_precision_score(p["label"], p[col]) if (p["label"] == 1).any()
                                     else float("nan"))
        recall = recall_by_type(frame[frame["label"] == 1], col, stored[name][1])
        rows.append({**row, **{f"recall_{t}": recall[t] for t in ("layering", "spoofer") if t in recall}})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ analysis
def seed_mean_diff(frame: pd.DataFrame, cols_a: list[str], cols_b: list[str], n_boot: int, seed: int = 0) -> tuple[float, float, float]:
    """Mean PR-AUC over ``cols_a`` minus mean over ``cols_b``, with a 95% paired episode-bootstrap interval."""
    groups = [g for _, g in frame.groupby("episode")]
    ys = [g["label"].to_numpy(dtype=bool) for g in groups]
    xs = [g[cols_a + cols_b].to_numpy() for g in groups]
    na = len(cols_a)

    def diff(pick) -> float | None:
        y = np.concatenate([ys[i] for i in pick])
        if not y.any():
            return None
        x = np.concatenate([xs[i] for i in pick])
        ap = [average_precision_score(y, x[:, j]) for j in range(x.shape[1])]
        return float(np.mean(ap[:na]) - np.mean(ap[na:]))

    nan = float("nan")
    if not groups:  # a group with no episodes (only in tiny smoke runs): no estimate
        return nan, nan, nan
    point = diff(range(len(groups)))
    rng = np.random.default_rng(seed)
    vals = [d for d in (diff(rng.integers(0, len(groups), len(groups))) for _ in range(n_boot)) if d is not None]
    if point is None or not vals:  # no positives in the group
        return nan, nan, nan
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return point, float(lo), float(hi)


def analyse(frame: pd.DataFrame, info: list[dict], n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(per seed metrics, per variant summary with the paired difference full - variant, recall by attacker type)."""
    per_seed, types = [], []
    cols = {}
    for i in info:
        col = f"{i['variant']}_s{i['seed']}"
        cols.setdefault(i["variant"], []).append(col)
        for group, splits in {**GROUPS, "benign": ["benign"]}.items():
            p = frame[frame["split"].isin(splits)]
            met = detection_metrics(p["label"].to_numpy(), p[col].to_numpy(), i["threshold"])
            negatives = int((p["label"] == 0).sum())
            per_seed.append({"variant": i["variant"], "seed": i["seed"], "group": group, **met,
                             "false_alert_rate": met["fp"] / max(negatives, 1)})
        rec = recall_by_type(frame[frame["label"] == 1], col, i["threshold"])
        types += [{"variant": i["variant"], "agent_type": t, "recall": r} for t, r in rec.items()]
    per_seed = pd.DataFrame(per_seed)
    rows = []
    for group, splits in GROUPS.items():
        part = frame[frame["split"].isin(splits)]
        for v, c in cols.items():
            p = per_seed[(per_seed["variant"] == v) & (per_seed["group"] == group)]
            row = {"group": group, "variant": v, "auprc": p["auprc"].mean(), "auprc_min": p["auprc"].min(),
                   "auprc_max": p["auprc"].max(), "recall": p["recall"].mean(), "precision": p["precision"].mean()}
            if v != "full":
                row["full_minus"], row["diff_lo"], row["diff_hi"] = seed_mean_diff(part, cols["full"], c, n_boot)
                row["component_helps"] = bool(row["diff_lo"] > 0)
            rows.append(row)
    recall = pd.DataFrame(types).groupby(["agent_type", "variant"])["recall"].mean().unstack()
    return per_seed, pd.DataFrame(rows), recall[[v for v in LABELS if v in recall.columns]]


# ------------------------------------------------------------------ pipeline
def run_ablations(ab: AblationConfig, stage: str = "all", log=print) -> pd.DataFrame:
    sim, coevo, _ = load_coevolution_config(load_yaml(ab.coevolution_config))
    base = load_base_defender(coevo.base_defender_run, coevo.m3_replay_episodes)
    gnn = {**base.gnn_config, **ab.gnn}
    run = ab.run_path
    (run / "models").mkdir(parents=True, exist_ok=True)
    cache = coevo.run_path / "cache"
    eval_metas = [m for s in ("heldout_family", "heldout_regime", "heldout_policy", "in_distribution", "benign")
                  for m in _metas(cache, f"h2_{s}")]
    if ab.max_episodes is not None:
        eval_metas = [m for i, m in enumerate(eval_metas) if i % 6 == 0]
    path = {(v.name, s): run / "models" / f"{v.name}_s{s}.pt" for v in ab.variants for s in ab.seeds}
    if stage == "all":
        data = build_datasets(ab, sim, coevo, base, any(not v.archive for v in ab.variants), log)
        check_isolation(data, eval_metas, PolicyArchive.load(coevo.run_path / "archive.json"))
        jobs = [(v, s, gnn, data[v.archive], path[v.name, s]) for s in ab.seeds for v in ab.variants
                if not path[v.name, s].with_suffix(".json").exists()]
        log(f"[train] {len(jobs)} models, {len(data[True].train)} train / {len(data[True].val)} val episodes each")
        for i in parallel(train_variant, jobs, ab.workers):
            log(f"  {i['variant']} seed {i['seed']}: val PR-AUC {i['val_auprc']:.3f}, {i['epochs']} epochs, {i['train_s']:.0f}s")
    info = [json.loads(p.with_suffix(".json").read_text(encoding="utf-8")) for p in path.values()]
    models = {}
    for i, p in zip(info, path.values()):
        m = TemporalHeteroGNN(GNNConfig(**i["config"]))
        m.load_state_dict(torch.load(p, weights_only=True))
        models[f"{i['variant']}_s{i['seed']}"] = m.eval()
    torch.set_num_threads(4)
    log(f"[eval] scoring {len(eval_metas)} episodes with {len(models)} models")
    eval_dirs = [(cache / f"{m['split']}_{m['seed']}", m) for m in eval_metas]
    frame = score_variants(eval_dirs, models)
    frame.to_csv(run / "scores.csv", index=False)
    per_seed, summary, recall = analyse(frame, info, ab.n_boot)
    write_report(ab, coevo, info, per_seed, summary, recall, shortcut_check(eval_dirs, coevo, base))
    return summary


def write_report(ab: AblationConfig, coevo: CoevolutionConfig, info: list[dict], per_seed, summary, recall, shortcut) -> None:
    from src.evaluation.defender_benchmark import _md_table
    from src.evaluation.milestone5_plots import plot_ablation

    run = ab.run_path
    per_seed.to_csv(run / "per_seed.csv", index=False)
    summary.to_csv(run / "summary.csv", index=False)
    recall.to_csv(run / "recall_by_type.csv")
    shortcut.to_csv(run / "shortcut_check.csv", index=False)
    plot_ablation(summary, per_seed, LABELS, GROUP_TITLES, run / "ablation_auprc.png")
    size = pd.DataFrame(info).groupby("variant", sort=False).agg(
        parameters=("parameters", "first"), val_auprc=("val_auprc", "mean"), epochs=("epochs", "mean"),
        train_episodes=("train_episodes", "first")).reset_index()
    lines = [f"# Milestone 5: ablation matrix, run `{ab.run_name}`", "",
             f"{len(ab.variants)} variants x {len(ab.seeds)} training seeds, trained from scratch on the same episode seeds, "
             "evaluated on the Milestone 4 H2 episodes. Definitions: `src/experiments/ablations.py`.", "",
             "`full_minus` is the PR-AUC of the full model minus the variant, averaged over training seeds, with a 95% "
             "paired episode bootstrap. `component_helps` means the interval lies above 0.", ""]
    for g in GROUPS:
        t = summary[summary["group"] == g].drop(columns="group")
        lines += [f"## {GROUP_TITLES[g]}", "", _md_table(t), ""]
    benign = per_seed[per_seed["group"] == "benign"].groupby("variant", sort=False)["false_alert_rate"].mean().reset_index()
    lines += ["## Benign false-alert rate (benign split)", "", _md_table(benign, ".4f"), "",
              "## Recall by attacker type (mean over training seeds, own validation threshold)", "",
              _md_table(recall.reset_index()), "", "## Models", "", _md_table(size), "",
              "## Shortcut check: finished defenders with the modify counts hidden", "",
              "Benign market makers, execution algorithms and large passive traders amend orders too, so a large drop "
              "here would mean the defenders still lean on modify counts. No retraining here.", "",
              _md_table(shortcut), ""]
    m4 = coevo.run_path / "h2_paired_differences.csv"
    if m4.exists():
        d = pd.read_csv(m4)
        d = d[d["comparator"] == "gnn_coevo_no_archive"][["group", "auprc_diff", "diff_lo", "diff_hi"]]
        lines += ["## For comparison: archive ablation inside the Milestone 4 loop", "",
                  "Co-evolved GNN minus its `no_archive` lineage. That lineage also trained on fewer new episodes.", "",
                  _md_table(d), ""]
    (run / "report.md").write_text("\n".join(lines), encoding="utf-8")


def load_config(raw: dict[str, Any]) -> AblationConfig:
    if set(raw) != {"ablations"}:
        raise KeyError(f"expected one top-level key 'ablations', got {sorted(raw)}")
    return from_dict(AblationConfig, raw["ablations"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/ablations.yaml")
    parser.add_argument("--stage", choices=["all", "eval"], default="all")
    parser.add_argument("--run-name")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ab = load_config(load_yaml(args.config))
    if args.quick:
        ab = dataclasses.replace(ab, run_name="quick", seeds=[0], max_episodes=2, n_boot=50, gnn={"epochs": 1})
    ab = dataclasses.replace(ab, **{k: v for k, v in (("run_name", args.run_name), ("workers", args.workers)) if v})
    ab.run_path.mkdir(parents=True, exist_ok=True)
    save_yaml({"ablations": dataclasses.asdict(ab)}, ab.run_path / "config_used.yaml")
    summary = run_ablations(ab, args.stage, lambda m: print(m, flush=True))
    print(summary[summary["group"] == "heldout_pooled"].round(3).to_string(index=False))
    print(f"Report: {ab.run_path / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

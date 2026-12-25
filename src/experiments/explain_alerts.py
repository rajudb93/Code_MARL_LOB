"""Explain the alerts of the co-evolved defender on the Milestone 4 H2 episodes (Milestone 5).

Usage:
    python -m src.experiments.explain_alerts --config configs/explainability.yaml
    python -m src.experiments.explain_alerts --quick          # 4 episodes, few IG steps

Explains *every* alert of the chosen generation (``generation``; first snapshot at or above its own threshold), plus up to ``missed_per_type``
manipulators of each type that were never flagged, so the report also shows what the detector did not see.
Ground-truth types appear in the outputs for evaluation only; no explanation uses them.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pickle
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.defender.explainability import ExplainConfig, explain_alert, first_alert
from src.defender.gnn_model import GNNConfig, TemporalHeteroGNN, predict
from src.evaluation.h2_evaluation import load_config as load_coevolution_config
from src.simulator.config import from_dict
from src.training.coevolution import _metas, load_base_defender, parallel
from src.utils.io import load_yaml, save_json, save_yaml


@dataclass
class ExplainRunConfig:
    run_name: str = "default"
    output_dir: str = "results/explainability"
    coevolution_config: str = "configs/coevolution.yaml"
    defender: str = "coevo"  # lineage in defenders.json
    # Index into the lineage: 0 = its starting (Milestone 3) defender with its Milestone 3 threshold, -1 = final
    # generation. 0 because in the v3 run every fine-tune kept the starting weights (coevo_g3 has the Milestone 3
    # GNN weights) and the final generation's threshold (0.0001) flags every account in every episode.
    generation: int = 0
    splits: list[str] = field(default_factory=lambda: [
        "heldout_family", "heldout_regime", "heldout_policy", "in_distribution", "benign"])
    workers: int = 3
    missed_per_type: int = 3
    flagged_per_type: int | None = None  # cap on explained alerts per family (None = all; quick runs use 2)
    figures_per_type: int = 1
    max_episodes: int | None = None
    explain: ExplainConfig = field(default_factory=ExplainConfig)

    @property
    def run_path(self) -> Path:
        return Path(self.output_dir) / self.run_name


def load_config(raw: dict[str, Any]) -> ExplainRunConfig:
    if set(raw) != {"explainability"}:
        raise KeyError(f"expected one top-level key 'explainability', got {sorted(raw)}")
    return from_dict(ExplainRunConfig, raw["explainability"])


def load_model(path: str, gnn_config: dict) -> TemporalHeteroGNN:
    model = TemporalHeteroGNN(GNNConfig(**gnn_config))
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


def scan_episode(root: Path, meta: dict, path: str, gnn_config: dict, threshold: float) -> list[dict]:
    """Every account that was flagged at any snapshot, and every manipulator, with its first alert."""
    torch.set_num_threads(1)
    graphs = torch.load(root / "graphs.pt", weights_only=False)
    risks = predict(load_model(path, gnn_config), graphs)
    active = graphs[-1]["account"].x[:, 0].numpy() > 0
    rows = []
    for a in range(risks.shape[1]):
        k = first_alert(risks[:, a], threshold)
        if active[a] and (k is not None or meta["labels"][a]):
            rows.append({"split": meta["split"].removeprefix("h2_"), "episode": meta["seed"], "account": a,
                         "agent_type": meta["agent_types"][a], "manipulative": bool(meta["labels"][a]), "flagged": k is not None,
                         "max_risk": float(risks[:, a].max())})
    return rows


def explain_one(root: Path, meta: dict, row: dict, path: str, gnn_config: dict, threshold: float, window_s: float,
                cfg: ExplainConfig) -> dict:
    torch.set_num_threads(1)
    graphs = torch.load(root / "graphs.pt", weights_only=False)
    with open(root / "episode.pkl", "rb") as f:
        ep = pickle.load(f)
    alert = explain_alert(load_model(path, gnn_config), ep, graphs, meta["times"], row["account"], threshold, window_s, cfg)
    return {**row, **alert, **_figure_data(ep, alert, cfg.context_s)}


def _figure_data(ep, alert: dict, context_s: float) -> dict:
    """The account's orders and fills around its key order, as known at the alert time."""
    if not alert["orders"]:
        return {"episode_orders": [], "episode_fills": []}
    key, t = alert["orders"][0], alert["alert_time"]
    lo, hi = key["submit_time"] - context_s, min(t, key["submit_time"] + key["lifetime_s"] + context_s)
    o = ep.orders
    m = o[(o["account"] == alert["account"]) & ~o["is_market"] & (o["submit_time"] <= hi) & (o["end_time"] >= lo)]
    orders = [{"side": "BUY" if r["side"] > 0 else "SELL", "price": float(r["price"]), "quantity": int(r["quantity"]),
               "start": float(max(r["submit_time"], lo)), "end": float(min(r["end_time"], hi)), "cancelled": bool(r["cancel_time"] <= hi)}
              for _, r in m.iterrows()]
    ex = ep.executions
    f = ex[(ex["account"] == alert["account"]) & (ex["time"] >= lo) & (ex["time"] <= hi)]
    fills = [{"time": float(r["time"]), "price": float(r["price"]), "side": "BUY" if r["side"] > 0 else "SELL"} for _, r in f.iterrows()]
    return {"episode_orders": orders, "episode_fills": fills}


# ------------------------------------------------------------------ aggregation
def family(agent_type: str) -> str:
    return "ppo" if agent_type.startswith("ppo:") else agent_type


def aggregate(alerts: list[dict]) -> dict[str, pd.DataFrame]:
    """Across alerts: feature and relation contributions per attacker family, and the faithfulness checks."""
    feats, rels, checks = [], [], []
    for a in alerts:
        fam = family(a["agent_type"])
        scale = sum(abs(f["contribution"]) for f in a["features"]) or 1.0
        feats += [{"family": fam, "flagged": a["flagged"], "feature": f["feature"], "contribution": f["contribution"],
                   "share": abs(f["contribution"]) / scale} for f in a["features"]]
        rels.append({"family": fam, "flagged": a["flagged"], **a["edge_contribution_by_relation"],
                     "all_own_edges": a["logit"] - a["no_edges_logit"]})
        d = a["deletion"]
        checks.append({"family": fam, "flagged": a["flagged"], "feature_gap": a["feature_gap"], "edge_gap": a["edge_gap"],
                       "feature_converged": a["feature_converged"], "edge_converged": a["edge_converged"],
                       "feature_change": abs(a["logit"] - a["reference_logit"]), "edge_change": abs(a["logit"] - a["no_edges_logit"]),
                       "drop_top": d["drop_top"], "drop_random": d["drop_random"],
                       "top_beats_random": d["drop_top"] > d["drop_random"] if d["orders_deleted"] else np.nan})
    f = pd.DataFrame(feats).groupby(["family", "flagged", "feature"])[["contribution", "share"]].mean().reset_index()
    f = f.sort_values(["family", "flagged", "share"], ascending=[True, False, False])
    r = pd.DataFrame(rels).groupby(["family", "flagged"]).mean().reset_index()
    c = pd.DataFrame(checks)
    c["top_beats_random"] = c["top_beats_random"].astype(float)
    return {"features": f, "relations": r, "checks": c}


def write_report(cfg: ExplainRunConfig, scan: pd.DataFrame, alerts: list[dict], threshold: float, defender: str) -> None:
    from src.evaluation.defender_benchmark import _md_table
    from src.evaluation.milestone5_plots import plot_alert

    run = cfg.run_path
    agg = aggregate(alerts)
    for name, df in agg.items():
        df.to_csv(run / f"{name}.csv", index=False)
    scan.to_csv(run / "accounts.csv", index=False)
    save_json(alerts, run / "alerts.json")
    c = agg["checks"]
    valid = c.dropna(subset=["drop_top"])
    table = pd.DataFrame(alerts)[["split", "episode", "account", "agent_type", "flagged", "alert_time", "risk"]]
    counts = scan.assign(family=scan["agent_type"].map(family)).groupby(["family", "manipulative"]).agg(
        accounts=("flagged", "size"), flagged=("flagged", "sum")).reset_index()
    lines = [f"# Milestone 5: alert explanations, run `{cfg.run_name}`", "",
             f"Defender `{defender}`, threshold {threshold:.5f}. {int(table['flagged'].sum())} alerts explained, plus "
             f"{int((~table['flagged']).sum())} manipulators that were never flagged. An alert is the first snapshot at or above the "
             "threshold. Method and caveats: `src/defender/explainability.py`.", "", "## Accounts", "", _md_table(counts), "",
             "## Are the explanations faithful to the model?", "",
             f"- Feature contributions add up to the score change: median error {c['feature_gap'].median():.3f} logit against a median "
             f"change of {c['feature_change'].median():.1f} (worst error {c['feature_gap'].max():.2f}).",
             f"- Edge contributions: median error {c['edge_gap'].median():.3f} against a median change of "
             f"{c['edge_change'].median():.1f} (worst {c['edge_gap'].max():.2f}).",
             f"- Within the {cfg.explain.ig_tolerance:.0%} error limit: features {c['feature_converged'].mean():.0%}, edges "
             f"{c['edge_converged'].mean():.0%} of explanations. The others are marked in `alerts.json`.",
             f"- Deleting the edges of the top {cfg.explain.deletion_orders} orders lowers the logit by {valid['drop_top'].mean():.2f} on "
             f"average, deleting random orders of the same account by {valid['drop_random'].mean():.2f}. The top orders win in "
             f"{valid['top_beats_random'].mean():.0%} of {len(valid)} cases.", "",
             _md_table(valid.groupby(["family", "flagged"])[["drop_top", "drop_random", "top_beats_random"]].mean().reset_index()), "",
             "## Contribution of the account's own edges (mean logit)", "", _md_table(agg["relations"]), "",
             "## Top features by attacker family", "",
             "`share` is the feature's part of all absolute contributions, averaged over alerts.", ""]
    for (fam, flagged), t in agg["features"].groupby(["family", "flagged"], sort=False):
        lines += [f"### {fam} ({'flagged' if flagged else 'missed'})", "", _md_table(t.head(6)[["feature", "contribution", "share"]]), ""]
    lines += ["## Example explanations", ""]
    shown: dict[tuple, int] = {}
    for a in sorted(alerts, key=lambda a: (not a["flagged"], a["agent_type"], a["episode"])):
        key = (family(a["agent_type"]), a["flagged"])
        if shown.get(key, 0) >= cfg.figures_per_type:
            continue
        shown[key] = shown.get(key, 0) + 1
        fig = f"alert_{key[0]}_{'flagged' if key[1] else 'missed'}_{shown[key]}.png"
        title = f"Account {a['account']}, episode {a['episode']} (true type: {a['agent_type']})"
        plot_alert({**a, "title": title}, run / fig)
        edges = pd.DataFrame(a["edges"][:5])
        lines += [f"### {title}", "", a["summary"], "", f"![{title}]({fig})", ""]
        if len(edges):
            lines += ["Top edges:", "", _md_table(edges[["relation", "time", "order_row", "contribution"]]), ""]
        if a["events"]:
            ev = pd.DataFrame(a["events"])
            extra = f" (first 14 of {len(ev)})" if len(ev) > 14 else ""
            lines += [f"Events around the key order{extra}:", "", _md_table(ev.head(14)[["time", "event", "order_row", "side", "quantity", "detail"]]), ""]
    (run / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run(cfg: ExplainRunConfig, log=print) -> list[dict]:
    _, coevo, _ = load_coevolution_config(load_yaml(cfg.coevolution_config))
    base = load_base_defender(coevo.base_defender_run, 1)
    final = json.loads((coevo.run_path / "defenders.json").read_text(encoding="utf-8"))[cfg.defender][cfg.generation]
    path, threshold = final["path"], float(final["threshold"])
    cache = coevo.run_path / "cache"
    metas = [m for s in cfg.splits for m in _metas(cache, f"h2_{s}")]
    if cfg.max_episodes is not None:
        metas = metas[:: max(1, len(metas) // cfg.max_episodes)][: cfg.max_episodes]
    root = {(m["split"].removeprefix("h2_"), m["seed"]): (cache / f"{m['split']}_{m['seed']}", m) for m in metas}
    cfg.run_path.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rows = [r for out in parallel(scan_episode, [(p, m, path, base.gnn_config, threshold) for p, m in root.values()], cfg.workers) for r in out]
    scan = pd.DataFrame(rows)
    log(f"[scan] {len(metas)} episodes: {int(scan['flagged'].sum())} alerts in {time.perf_counter() - t0:.0f}s")
    missed = scan[~scan["flagged"]].groupby(scan["agent_type"].map(family)).head(cfg.missed_per_type)
    flagged = scan[scan["flagged"]]
    if cfg.flagged_per_type is not None:
        flagged = flagged.groupby(flagged["agent_type"].map(family)).head(cfg.flagged_per_type)
    todo = pd.concat([flagged, missed]).to_dict("records")
    jobs = [(*root[r["split"], r["episode"]], r, path, base.gnn_config, threshold, base.window_s, cfg.explain) for r in todo]
    alerts = parallel(explain_one, jobs, cfg.workers, log, "explained")
    log(f"[explain] {len(alerts)} accounts at {time.perf_counter() - t0:.0f}s")
    write_report(cfg, scan, alerts, threshold, path)
    return alerts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/explainability.yaml")
    parser.add_argument("--run-name")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(load_yaml(args.config))
    if args.quick:
        cfg = dataclasses.replace(cfg, run_name="quick", max_episodes=4, missed_per_type=1, flagged_per_type=2,
                                  explain=dataclasses.replace(cfg.explain, ig_steps=4, max_ig_steps=8, deletion_draws=2))
    cfg = dataclasses.replace(cfg, **{k: v for k, v in (("run_name", args.run_name), ("workers", args.workers)) if v})
    cfg.run_path.mkdir(parents=True, exist_ok=True)
    save_yaml({"explainability": dataclasses.asdict(cfg)}, cfg.run_path / "config_used.yaml")
    run(cfg, lambda m: print(m, flush=True))
    print(f"Report: {cfg.run_path / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Milestone 4: held-out evaluation of the co-evolved defender (Hypothesis H2).

H2: a GNN detector trained through co-evolution with attackers performs better
on *unseen* manipulation strategies than a model trained on a fixed dataset
with standard supervised learning.

**Evaluation episodes** use fresh seeds (``EvalSplitConfig``). Each has the
calibrated market, the Milestone 3 hard negatives, and a *benign* PPO trader
(the Milestone 2 no-cancel policy). No detector ever trained on that benign
policy, so it is an unseen benign type for the false-positive check.

- ``heldout_family``: momentum ignition and wash trading. No defender and no
  archive policy saw these families.
- ``heldout_regime``: spoofing and layering with parameters outside every
  training range (``episodes.HELDOUT_REGIME_DIMENSIONS``).
- ``heldout_policy``: PPO attackers that are not in the archive: the
  Milestone 2 policy from another training seed, and a best response trained
  against the *final* co-evolved defender. The best response is adapted to
  that defender, which makes the test harder for the co-evolved model, not
  easier.
- ``in_distribution``: training families and archive policies on new seeds.
  This is not H2. It checks forgetting and gives the cross-play matrix
  (every defender generation against every archive policy).
- ``benign``: no manipulators at all. It gives the false-alert rate on benign
  activity.

**Isolation** (``audit_isolation``) is checked on the configuration before
simulating and on the cached data afterwards: disjoint seeds, held-out
families absent from all training data, the training regime only in
training, and held-out and benign policies never in the archive or in any
training episode. Any violation raises ``IsolationError``.

**Metrics**: precision, recall and F1 at each model's own validation threshold
(max F1 on the validation data of its own training pipeline), PR-AUC with a
95% episode-cluster bootstrap, ROC-AUC, and false-alert rates by benign agent
type.

**Pre-registered H2 decision rule** (fixed before the run). H2 is supported if
both hold:

1. On the pooled held-out splits (family + regime + policy), the co-evolved
   GNN's PR-AUC exceeds every non-coevolved comparator (Milestone 3 GNN and
   static GNN, fixed-data GNN with matched volume, rules, GBM, logistic
   regression, probabilistic NAM). The 95% paired episode-bootstrap interval of
   each difference must lie above 0.
2. Its false-alert rate on benign accounts in the ``benign`` split is at most
   ``max(max_benign_false_alert_rate, Milestone 3 GNN's rate)``.

The no-archive ablation and the GBM refit on co-evolution data are reported
next to the verdict but are not comparators. Both are co-evolution-trained
variants: they explain *where* a gain comes from.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.baselines.features import FEATURES
from src.defender.episodes import HELDOUT_REGIME_DIMENSIONS
from src.defender.gnn_model import GNNConfig, TemporalHeteroGNN, predict
from src.evaluation.attacker_eval import SIGNATURE_THRESHOLDS, h1_verdict
from src.evaluation.metrics import bootstrap_auprc, detection_metrics, paired_bootstrap_diff, recall_by_type
from src.simulator.config import SimulationConfig, from_dict
from src.training.coevolution import (
    BaseDefender,
    CoevolutionConfig,
    CoevolutionState,
    EpisodeSpec,
    PolicyArchive,
    PolicyRef,
    _simulate,
    attacker_curves,
    describe,
    load_base_defender,
)
from src.utils.io import load_yaml, save_json

FINAL_MODELS = {
    "gnn_coevo": "Co-evolved temporal GNN (archive)",
    "gnn_coevo_no_archive": "Co-evolved GNN, no archive (ablation)",
    "gbm_coevo": "GBM on co-evolution data (control)",
    "gnn_fixed_matched": "Temporal GNN, fixed data, matched volume",
    "gnn_m3": "Temporal GNN (Milestone 3, fixed data)",
    "gnn_static_m3": "Static GNN (Milestone 3)",
    "rules": "Rule-based surveillance",
    "gbm": "Supervised GBM",
    "logreg": "Supervised logistic regression",
    "pnn": "Probabilistic NAM",
}
COEVOLVED = ("gnn_coevo", "gnn_coevo_no_archive", "gbm_coevo")
COMPARATORS = ("gnn_m3", "gnn_static_m3", "gnn_fixed_matched", "rules", "gbm", "logreg", "pnn")
POLICY_SOURCES = ("none", "heldout", "archive")
LINEAGE_MODEL = {"coevo": "gnn_coevo", "no_archive": "gnn_coevo_no_archive", "fixed_matched": "gnn_fixed_matched"}


class IsolationError(ValueError):
    """A held-out strategy, regime, policy or seed leaked into training."""


@dataclass
class EvalSplitConfig:
    name: str
    seed_start: int
    num_episodes: int
    attacker_types: list[str] = field(default_factory=list)
    param_regime: str = "train"
    max_attackers: int = 3
    zero_attacker_prob: float = 0.1
    policy_source: str = "none"  # none | heldout | archive
    benign_policy: bool = True
    held_out: bool = True

    def __post_init__(self) -> None:
        if self.policy_source not in POLICY_SOURCES:
            raise ValueError(f"policy_source must be one of {POLICY_SOURCES}")

    @property
    def seeds(self) -> list[int]:
        return list(range(self.seed_start, self.seed_start + self.num_episodes))


def _default_eval_splits() -> list[EvalSplitConfig]:
    return [
        EvalSplitConfig("heldout_family", 60_000, 12, ["momentum_ignition", "wash_trader"]),
        EvalSplitConfig("heldout_regime", 61_000, 12, ["spoofer", "layering"], param_regime="heldout"),
        EvalSplitConfig("heldout_policy", 62_000, 12, [], policy_source="heldout"),
        EvalSplitConfig("in_distribution", 63_000, 14, ["spoofer", "layering"], policy_source="archive",
                        held_out=False),
        EvalSplitConfig("benign", 64_000, 8, [], held_out=False),
    ]


@dataclass
class H2Config:
    splits: list[EvalSplitConfig] = field(default_factory=_default_eval_splits)
    diagnostic_seeds: list[int] = field(default_factory=lambda: list(range(65_000, 65_004)))
    n_boot: int = 1_000
    max_benign_false_alert_rate: float = 0.01
    make_plots: bool = True

    def __post_init__(self) -> None:
        names = [s.name for s in self.splits]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate split names {names}")
        seeds = [s for sp in self.splits for s in sp.seeds] + list(self.diagnostic_seeds)
        if len(seeds) != len(set(seeds)):
            raise ValueError("evaluation seed ranges overlap")
        if not any(s.held_out for s in self.splits):
            raise ValueError("need at least one held-out split")

    @property
    def all_seeds(self) -> set[int]:
        return {s for sp in self.splits for s in sp.seeds} | set(self.diagnostic_seeds)


def load_config(raw: dict[str, Any]) -> tuple[SimulationConfig, CoevolutionConfig, H2Config]:
    unknown = set(raw) - {"simulation", "coevolution", "h2"}
    if unknown:
        raise KeyError(f"unknown top-level config keys: {sorted(unknown)}")
    sim = SimulationConfig.from_dict(raw.get("simulation") or {})
    coevo = from_dict(CoevolutionConfig, raw.get("coevolution") or {})
    body = dict(raw.get("h2") or {})
    splits = body.pop("splits", None)
    h2 = from_dict(H2Config, body)
    if splits is not None:
        h2 = dataclasses.replace(h2, splits=[from_dict(EvalSplitConfig, s) for s in splits])
    return sim, coevo, h2


# ------------------------------------------------------------------ isolation
def _m3_split_config(base_run: Path) -> list[dict]:
    path = Path(base_run) / "config_used.yaml"
    if not path.exists():
        return []
    return list((load_yaml(path).get("benchmark") or {}).get("splits") or [])


def _m2_market_seeds(policy_paths: list[str]) -> set[int]:
    seeds: set[int] = set()
    for p in policy_paths:
        cfg = Path(p).parent.parent / "config_used.yaml"
        if cfg.exists():
            seeds |= set(((load_yaml(cfg).get("attacker") or {}).get("env") or {}).get("market_seeds") or [])
    return seeds


def audit_isolation(
    coevo: CoevolutionConfig, h2: H2Config, archive: PolicyArchive, heldout_refs: list[PolicyRef],
    benign_ref: PolicyRef, train_metas: list[dict] | None = None, eval_metas: list[dict] | None = None,
    m3_splits: list[dict] | None = None, m2_market_seeds: set[int] | None = None, strict: bool = True,
) -> dict:
    """Every isolation check behind H2. Config-level checks always run, data-level ones when metas are given.

    ``train_metas`` are all episodes any defender trained or validated on (Milestone 3 replay and
    co-evolution rounds); ``eval_metas`` are the H2 episodes.
    """
    checks: list[dict] = []

    def check(name: str, ok: bool, detail: Any = "") -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    m3_splits = m3_splits or []
    m3_train_types = {t for s in m3_splits if s.get("name") in ("train", "val") for t in s.get("attacker_types", [])}
    m3_seeds = {s for sp in m3_splits for s in range(sp["seed_start"], sp["seed_start"] + sp["num_episodes"])}
    defender_seeds = coevo.episodes.all_seeds(coevo.generations) | m3_seeds
    if train_metas:
        defender_seeds |= {m["seed"] for m in train_metas}
    attacker_seeds = set(coevo.env.market_seeds) | (m2_market_seeds or set())
    eval_seeds = h2.all_seeds
    check("eval seeds disjoint from every defender training/validation seed",
          not eval_seeds & defender_seeds, sorted(eval_seeds & defender_seeds)[:5])
    check("eval seeds disjoint from attacker training market seeds",
          not eval_seeds & attacker_seeds, sorted(eval_seeds & attacker_seeds)[:5])

    train_families = set(coevo.episodes.scripted_types) | m3_train_types
    for sp in h2.splits:
        if sp.held_out and sp.attacker_types and sp.param_regime == "train":
            bad = set(sp.attacker_types) & train_families
            check(f"{sp.name}: attacker families never used in training", not bad, sorted(bad))
        if sp.held_out and sp.param_regime == "heldout":
            ok = bool(sp.attacker_types) and set(sp.attacker_types) <= set(HELDOUT_REGIME_DIMENSIONS)
            check(f"{sp.name}: uses the held-out parameter regime", ok, sp.attacker_types)
    forbidden_names = {r.name for r in heldout_refs} | {benign_ref.name}
    for ref in [*heldout_refs, benign_ref]:
        check(f"policy {ref.name} not in the archive", ref.name not in archive and ref.path not in archive, ref.path)
    check("archive holds adversaries only", all(e.allow_cancel for e in archive.entries))

    if train_metas is not None:
        heldout_families = {t for sp in h2.splits if sp.held_out and sp.param_regime == "train"
                            for t in sp.attacker_types}
        seen_types = {t for m in train_metas for t in m["agent_types"]}
        leaked = sorted(seen_types & (heldout_families | {f"ppo:{n}" for n in forbidden_names}))
        check("training data contains no held-out family, held-out policy or benign policy", not leaked, leaked)
        positives = {t for m in train_metas for t, y in zip(m["agent_types"], m["labels"]) if y}
        allowed = train_families | {e.agent_type for e in archive.entries}
        check("every training positive is a training family or an archive policy",
              positives <= allowed, sorted(positives - allowed))
        regimes = {m.get("param_regime", "train") for m in train_metas}
        check("training data uses only the training parameter regime", regimes <= {"train"}, sorted(regimes))
        used = {p["name"] for m in train_metas for p in (m.get("spec") or {}).get("policies", [])}
        check("training episodes run archive policies only", used <= {e.name for e in archive.entries},
              sorted(used - {e.name for e in archive.entries}))
    if eval_metas is not None and train_metas is not None:
        overlap = {m["seed"] for m in eval_metas} & {m["seed"] for m in train_metas}
        check("cached eval episodes share no seed with cached training episodes", not overlap, sorted(overlap)[:5])

    passed = all(c["passed"] for c in checks)
    out = {"passed": passed, "checks": checks}
    if strict and not passed:
        failed = [c for c in checks if not c["passed"]]
        raise IsolationError(f"isolation violated: {failed}")
    return out


# ------------------------------------------------------------------ episodes
def heldout_policy_refs(coevo: CoevolutionConfig, state: CoevolutionState) -> list[PolicyRef]:
    refs = [PolicyRef(f"heldout_{Path(p).stem}", str(p), generation=-1, parent="milestone2") for p in coevo.heldout_policies]
    if state.best_response is not None:
        refs.append(state.best_response)
    return refs


def benign_policy_ref(coevo: CoevolutionConfig) -> PolicyRef:
    return PolicyRef("benign_no_cancel", coevo.benign_policy, allow_cancel=False, generation=-1, parent="milestone2")


def eval_specs(h2: H2Config, archive: PolicyArchive, heldout: list[PolicyRef], benign: PolicyRef) -> list[EpisodeSpec]:
    """H2 episode specs. Policies are assigned round-robin, so every held-out or archive policy is covered."""
    specs = []
    for sp in h2.splits:
        source = {"none": [], "heldout": heldout, "archive": archive.entries}[sp.policy_source]
        if sp.policy_source != "none" and not source:
            raise ValueError(f"split {sp.name} needs {sp.policy_source} policies, none available")
        for i, seed in enumerate(sp.seeds):
            pols = [source[i % len(source)]] if source else []
            if sp.benign_policy:
                pols.append(benign)
            specs.append(EpisodeSpec(f"h2_{sp.name}", seed, list(sp.attacker_types), sp.param_regime,
                                     sp.max_attackers if sp.attacker_types else 0, sp.zero_attacker_prob, pols))
    return specs


def diagnostic_specs(h2: H2Config, refs: list[PolicyRef]) -> list[EpisodeSpec]:
    """Each policy alone (plus hard negatives) on the diagnostic seeds, for the strategy table."""
    return [EpisodeSpec(f"diag_{r.name}", s, [], "train", 0, 0.0, [r]) for r in refs for s in h2.diagnostic_seeds]


# ------------------------------------------------------------------ scoring
@dataclass
class Detectors:
    """Every scorer of the H2 comparison with its own validation threshold."""

    gnns: dict[str, TemporalHeteroGNN]
    tabular: dict[str, Any]
    pnn: Any
    thresholds: dict[str, float]

    @property
    def names(self) -> list[str]:
        return [*self.gnns, *self.tabular, "pnn"]


def _gnn(cfg: dict, path: str | Path) -> TemporalHeteroGNN:
    model = TemporalHeteroGNN(GNNConfig(**cfg))
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval()


def load_detectors(base: BaseDefender, state: CoevolutionState) -> Detectors:
    b = base.bundle
    gnns = {"gnn_m3": _gnn(base.gnn_config, base.gnn_path),
            "gnn_static_m3": _gnn(b["gnn_config"]["gnn_static"], base.run_dir / "gnn_static.pt")}
    thr = {"gnn_m3": b["thresholds"]["gnn"], "gnn_static_m3": b["thresholds"]["gnn_static"]}
    for lin, gens in state.defenders.items():
        gnns[LINEAGE_MODEL[lin]] = _gnn(base.gnn_config, gens[-1]["path"])
        thr[LINEAGE_MODEL[lin]] = gens[-1]["threshold"]
        for g, d in enumerate(gens):  # every generation, for cross-play
            gnns[f"{lin}_g{g}"] = _gnn(base.gnn_config, d["path"])
            thr[f"{lin}_g{g}"] = d["threshold"]
    tabular = {name: b[name] for name in ("rules", "gbm", "logreg")}
    thr.update({name: b["thresholds"][name] for name in ("rules", "gbm", "logreg", "pnn")})
    if state.gbm_coevo is not None:
        with open(state.gbm_coevo["path"], "rb") as f:
            tabular["gbm_coevo"] = pickle.load(f)
        thr["gbm_coevo"] = state.gbm_coevo["threshold"]
    return Detectors(gnns, tabular, b["pnn"], thr)


def score_episode(meta: dict, root: Path, det: Detectors) -> pd.DataFrame:
    """Final-snapshot scores of every account of one cached episode from every detector."""
    graphs = torch.load(root / "graphs.pt", weights_only=False)
    feats = np.load(root / "features.npz")["features"][-1]
    X = pd.DataFrame(feats, columns=list(FEATURES))
    with open(root / "episode.pkl", "rb") as f:
        ep = pickle.load(f)
    out = pd.DataFrame({"split": meta["split"].removeprefix("h2_"), "episode": meta["seed"],
                        "account": np.arange(meta["num_accounts"]), "agent_type": meta["agent_types"],
                        "label": meta["labels"], "active": X["log_submits"].to_numpy() > 0})
    for name, model in det.gnns.items():
        out[name] = predict(model, graphs)[-1]
    for name, model in det.tabular.items():
        out[name] = model.score(X)
    t = float(meta["times"][-1])
    out["pnn"] = det.pnn.account_scores(ep, t, det.pnn.order_scores(ep))
    return out


# ------------------------------------------------------------------ metrics
def evaluate(frame: pd.DataFrame, models: list[str], thresholds: dict[str, float], groups: dict[str, list[str]],
             n_boot: int) -> pd.DataFrame:
    """Detection metrics per (group of splits, model) on active accounts at the last snapshot."""
    rows = []
    for group, splits in groups.items():
        part = frame[frame["split"].isin(splits) & frame["active"]]
        y = part["label"].to_numpy(dtype=bool)
        for m in models:
            met = detection_metrics(y, part[m].to_numpy(), thresholds[m])
            lo, hi = bootstrap_auprc(part, m, n_boot) if y.any() else (math.nan, math.nan)
            negatives = int((~y).sum())
            rows.append({"group": group, "model": m, **met, "auprc_lo": lo, "auprc_hi": hi,
                         "false_alert_rate": met["fp"] / negatives if negatives else math.nan,
                         "threshold": thresholds[m]})
    return pd.DataFrame(rows)


def paired_differences(frame: pd.DataFrame, reference: str, others: list[str], groups: dict[str, list[str]],
                       n_boot: int) -> pd.DataFrame:
    rows = []
    for group, splits in groups.items():
        part = frame[frame["split"].isin(splits) & frame["active"]]
        if not part["label"].any():
            continue
        for m in others:
            d, lo, hi = paired_bootstrap_diff(part, reference, m, n_boot)
            rows.append({"group": group, "reference": reference, "comparator": m, "auprc_diff": d,
                         "diff_lo": lo, "diff_hi": hi, "significant": bool(lo > 0)})
    return pd.DataFrame(rows)


def alert_rates(frame: pd.DataFrame, models: list[str], thresholds: dict[str, float]) -> pd.DataFrame:
    """Alert rate per agent type and split: recall for manipulators, false-alert rate for benign types."""
    rows = []
    active = frame[frame["active"]]
    for split, part in active.groupby("split"):
        for m in models:
            rates = recall_by_type(part, m, thresholds[m])
            for agent_type, rate in rates.items():
                is_pos = bool(part.loc[part["agent_type"] == agent_type, "label"].any())
                rows.append({"split": split, "model": m, "agent_type": agent_type, "manipulative": is_pos,
                             "alert_rate": float(rate), "accounts": int((part["agent_type"] == agent_type).sum())})
    return pd.DataFrame(rows)


def crossplay(frame: pd.DataFrame, det: Detectors, archive: PolicyArchive, lineages: list[str],
              heldout_groups: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(1) every defender generation vs every archive policy on in-distribution episodes;
    (2) every defender generation on the pooled held-out splits (does co-evolution help as it goes?)."""
    from sklearn.metrics import average_precision_score

    rows = []
    part = frame[(frame["split"] == "in_distribution") & frame["active"]]
    for lin in lineages:
        g = 0
        while f"{lin}_g{g}" in det.gnns:
            col = f"{lin}_g{g}"
            for ref in archive.entries:
                eps = part.loc[part["agent_type"] == ref.agent_type, "episode"].unique()
                sub = part[part["episode"].isin(eps) & ((part["agent_type"] == ref.agent_type) | (part["label"] == 0))]
                y = (sub["agent_type"] == ref.agent_type).to_numpy()
                if not y.any():
                    continue
                s = sub[col].to_numpy()
                rows.append({"lineage": lin, "defender_generation": g, "policy": ref.name,
                             "policy_generation": ref.generation, "auprc": float(average_precision_score(y, s)),
                             "recall": float((s[y] >= det.thresholds[col]).mean()),
                             "mean_rank_pct": float(np.mean([(s[~y] < v).mean() for v in s[y]]))})
            g += 1
    matrix = pd.DataFrame(rows)
    gen_rows = []
    for group, splits in heldout_groups.items():
        p = frame[frame["split"].isin(splits) & frame["active"]]
        if not p["label"].any():
            continue
        for lin in lineages:
            g = 0
            while f"{lin}_g{g}" in det.gnns:
                col = f"{lin}_g{g}"
                gen_rows.append({"group": group, "lineage": lin, "defender_generation": g,
                                 "auprc": float(average_precision_score(p["label"], p[col])),
                                 "recall": float((p.loc[p["label"] == 1, col] >= det.thresholds[col]).mean())})
                g += 1
    return matrix, pd.DataFrame(gen_rows)


def h2_verdict(metrics: pd.DataFrame, diffs: pd.DataFrame, h2: H2Config, reference: str = "gnn_coevo",
               comparators: tuple[str, ...] = COMPARATORS) -> dict:
    """Apply the pre-registered decision rule (module docstring)."""
    pooled = diffs[(diffs["group"] == "heldout_pooled") & diffs["comparator"].isin(comparators)]
    per = {r["comparator"]: {"auprc_diff": r["auprc_diff"], "ci": [r["diff_lo"], r["diff_hi"]],
                             "significant": r["significant"]} for _, r in pooled.iterrows()}
    beats_all = bool(len(per) and all(v["significant"] for v in per.values()))
    benign = metrics[metrics["group"] == "benign"].set_index("model")["false_alert_rate"]
    ref_fa = float(benign.get(reference, math.nan))
    m3_fa = float(benign.get("gnn_m3", math.nan))
    limit = max(h2.max_benign_false_alert_rate, 0.0 if math.isnan(m3_fa) else m3_fa)
    fa_ok = bool(not math.isnan(ref_fa) and ref_fa <= limit)
    pooled_m = metrics[metrics["group"] == "heldout_pooled"].set_index("model")
    best_comp = pooled_m.loc[[c for c in comparators if c in pooled_m.index], "auprc"].idxmax()
    by_split = {}
    for group in sorted(set(diffs["group"]) - {"heldout_pooled"}):
        d = diffs[(diffs["group"] == group) & diffs["comparator"].isin(comparators)]
        by_split[group] = {"beats_all_comparators": bool(len(d) and d["significant"].all()),
                           "worst_diff": float(d["auprc_diff"].min()) if len(d) else math.nan}
    return {
        "h2_supported": beats_all and fa_ok,
        "reference": reference,
        "pooled_auprc": float(pooled_m.loc[reference, "auprc"]),
        "best_comparator": best_comp, "best_comparator_auprc": float(pooled_m.loc[best_comp, "auprc"]),
        "beats_all_comparators": beats_all, "comparisons": per,
        "benign_false_alert_rate": ref_fa, "benign_false_alert_limit": limit, "false_alert_ok": fa_ok,
        "by_split": by_split,
    }


# ------------------------------------------------------------------ pipeline
@dataclass
class H2Result:
    run_dir: Path
    metrics: pd.DataFrame
    diffs: pd.DataFrame
    verdict: dict
    audit: dict


def run_h2(sim: SimulationConfig, coevo: CoevolutionConfig, h2: H2Config, state: CoevolutionState, log=print) -> H2Result:
    run_dir = coevo.run_path
    base = load_base_defender(coevo.base_defender_run)  # full replay set: only metas, for the audit
    heldout = heldout_policy_refs(coevo, state)
    benign = benign_policy_ref(coevo)
    m3_splits = _m3_split_config(Path(coevo.base_defender_run))
    m2_seeds = _m2_market_seeds([*coevo.initial_attackers, *coevo.heldout_policies, coevo.benign_policy])
    audit_isolation(coevo, h2, state.archive, heldout, benign, m3_splits=m3_splits, m2_market_seeds=m2_seeds)
    log("[h2] config-level isolation checks passed")

    t0 = time.perf_counter()
    eval_metas = _simulate(eval_specs(h2, state.archive, heldout, benign), coevo, sim, base, log, "h2 episodes")
    diag_refs = [*state.archive.entries, *heldout, benign]
    diag_metas = _simulate(diagnostic_specs(h2, diag_refs), coevo, sim, base, log, "diagnostic episodes",
                           diagnostics=True)
    log(f"[h2] episodes ready in {time.perf_counter() - t0:.0f}s")

    train_metas = base.train_metas + base.val_metas + [m for ms in state.metas.values() for m in ms]
    audit = audit_isolation(coevo, h2, state.archive, heldout, benign, train_metas, eval_metas, m3_splits, m2_seeds)
    save_json(audit, run_dir / "isolation_audit.json")
    log(f"[h2] data-level isolation checks passed ({len(audit['checks'])} checks)")

    t0 = time.perf_counter()
    torch.set_num_threads(coevo.torch_threads)
    det = load_detectors(base, state)
    cache = run_dir / "cache"
    frame = pd.concat([score_episode(m, cache / f"{m['split']}_{m['seed']}", det) for m in eval_metas],
                      ignore_index=True)
    log(f"[h2] scored {len(eval_metas)} episodes with {len(det.names)} detectors in {time.perf_counter() - t0:.0f}s")

    models = [m for m in FINAL_MODELS if m in frame.columns]
    held = [sp.name for sp in h2.splits if sp.held_out]
    groups = {"heldout_pooled": held, **{sp.name: [sp.name] for sp in h2.splits}}
    metrics = evaluate(frame, models, det.thresholds, groups, h2.n_boot)
    others = [m for m in models if m != "gnn_coevo"]
    diffs = paired_differences(frame, "gnn_coevo", others, {"heldout_pooled": held, **{s: [s] for s in held}},
                               h2.n_boot)
    rates = alert_rates(frame, models, det.thresholds)
    matrix, gen_table = crossplay(frame, det, state.archive, list(state.defenders), {"heldout_pooled": held})
    verdict = h2_verdict(metrics, diffs, h2)
    strategy = strategy_table(diag_metas, diag_refs)
    _write(run_dir, coevo, h2, frame, models, metrics, diffs, rates, matrix, gen_table, verdict, audit, strategy,
           state)
    return H2Result(run_dir, metrics, diffs, verdict, audit)


def strategy_table(diag_metas: list[dict], refs: list[PolicyRef]) -> tuple[pd.DataFrame, dict]:
    """H1 diagnostics of every policy, alone in the market, and the H1 signature verdict per policy."""
    info = {r.name: r for r in refs}
    rows = []
    for m in diag_metas:
        for p in m["policy_info"]:
            ref = info[p["policy"]]
            arm = "ppo_no_cancel" if not ref.allow_cancel else ref.name
            rows.append({"arm": arm, "policy": ref.name, "generation": ref.generation, "market_seed": m["seed"], **p})
    df = pd.DataFrame(rows)
    verdict = h1_verdict(df, None) if len(df) else {"arms": {}}
    return df, verdict


# ------------------------------------------------------------------ outputs
def _md(df: pd.DataFrame, fmt: str = ".3f") -> str:
    from src.evaluation.defender_benchmark import _md_table

    return _md_table(df, fmt)


def _write(run_dir: Path, coevo: CoevolutionConfig, h2: H2Config, frame, models, metrics, diffs, rates, matrix,
           gen_table, verdict, audit, strategy, state: CoevolutionState) -> None:
    keep = ["split", "episode", "account", "agent_type", "label", "active", *models]
    frame[keep].to_csv(run_dir / "h2_scores_final.csv", index=False)
    metrics.to_csv(run_dir / "h2_metrics.csv", index=False)
    diffs.to_csv(run_dir / "h2_paired_differences.csv", index=False)
    rates.to_csv(run_dir / "h2_alert_rate_by_type.csv", index=False)
    matrix.to_csv(run_dir / "crossplay.csv", index=False)
    gen_table.to_csv(run_dir / "heldout_by_generation.csv", index=False)
    diag, h1 = strategy
    diag.to_csv(run_dir / "strategy_diagnostics.csv", index=False)
    save_json({"verdict": verdict, "h1_per_policy": h1}, run_dir / "h2_verdict.json")
    curves = attacker_curves(coevo)
    if len(curves):
        curves.to_csv(run_dir / "attacker_curves.csv", index=False)
    if h2.make_plots:
        from src.evaluation.coevolution_plots import (
            plot_crossplay,
            plot_dynamics,
            plot_h2_auprc,
            plot_heldout_by_generation,
        )

        plot_h2_auprc(metrics, models, ["heldout_pooled", *[s.name for s in h2.splits if s.held_out]],
                      FINAL_MODELS, run_dir / "h2_auprc.png")
        if len(matrix):
            plot_crossplay(matrix, run_dir / "crossplay.png")
        if len(gen_table):
            plot_heldout_by_generation(gen_table, run_dir / "heldout_by_generation.png")
        if len(curves):
            plot_dynamics(curves, state.defenders, run_dir / "coevolution_dynamics.png")
    write_report(run_dir, coevo, h2, metrics, diffs, rates, matrix, gen_table, verdict, audit, strategy, state, curves)


def write_report(run_dir, coevo, h2, metrics, diffs, rates, matrix, gen_table, verdict, audit, strategy, state,
                 curves) -> None:
    diag, h1 = strategy
    d = describe(coevo)
    lines = [f"# Milestone 4: co-evolution and held-out evaluation (H2), run `{coevo.run_name}`", "",
             f"Co-evolution: {d['generations']} generations x {d['attackers_per_generation']} PPO attackers "
             f"({d['ppo_steps_per_attacker']:,} steps each, warm-started from the previous generation), detection "
             f"penalty ${d['detector_weight_dollars']:,.0f} per unit of streamed penalty score ({d['penalty']}"
             + (f", logit clipped to {d['penalty_logit_range']}" if d['penalty'] == 'logit' else "") + "). Defender rounds: "
             f"{d['episodes_per_round'][0]} train + {d['episodes_per_round'][1]} val new episodes per lineage, "
             f"archive sampling P(latest) = {d['archive_latest_prob']}, Milestone 3 replay of "
             f"{d['m3_replay_episodes'] or 'all'} episodes. Lineages: {', '.join(d['lineages'])}.", "",
             "## H2 verdict (pre-registered rule, see `src/evaluation/h2_evaluation.py`)", "",
             f"**H2 supported in this run: {'YES' if verdict['h2_supported'] else 'NO'}**", "",
             f"- Pooled held-out PR-AUC of the co-evolved GNN: {verdict['pooled_auprc']:.3f}; best non-coevolved "
             f"comparator: `{verdict['best_comparator']}` at {verdict['best_comparator_auprc']:.3f}.",
             f"- Beats every comparator with the 95% paired-bootstrap interval of the difference above 0: "
             f"{verdict['beats_all_comparators']}.",
             f"- Benign false-alert rate {verdict['benign_false_alert_rate']:.4f} (limit "
             f"{verdict['benign_false_alert_limit']:.4f}): {'OK' if verdict['false_alert_ok'] else 'too high'}.", ""]
    if len(diffs):
        show = diffs.copy()
        lines += ["### Paired PR-AUC differences (co-evolved GNN minus comparator, episode bootstrap)", "",
                  _md(show[["group", "comparator", "auprc_diff", "diff_lo", "diff_hi", "significant"]]), ""]
    show = metrics.assign(model=metrics["model"].map(FINAL_MODELS))[
        ["group", "model", "auprc", "auprc_lo", "auprc_hi", "roc_auc", "precision", "recall", "f1", "alerts",
         "positives", "false_alert_rate", "n"]]
    lines += ["## Detection metrics by split", "",
              "One row per (episode, account) at the last snapshot, active accounts only. Precision, recall "
              "and F1 use each model's own validation threshold.", "", _md(show), ""]
    benign_rates = rates[~rates["manipulative"]]
    if len(benign_rates):
        fp = benign_rates.groupby(["model", "agent_type"])["alert_rate"].mean().unstack(0)
        fp = fp.loc[:, [m for m in FINAL_MODELS if m in fp.columns]].reset_index()
        lines += ["## False-alert rate on benign activity (all eval splits, by agent type)", "",
                  "`ppo:benign_no_cancel` is a PPO trader that never cancels. No detector trained on it.", "",
                  _md(fp, ".4f"), ""]
    pos = rates[rates["manipulative"]]
    if len(pos):
        rec = pos.groupby(["model", "agent_type"])["alert_rate"].mean().unstack(0)
        rec = rec.loc[:, [m for m in FINAL_MODELS if m in rec.columns]].reset_index()
        lines += ["## Recall by manipulator type (all eval splits)", "", _md(rec), ""]
    if len(gen_table):
        lines += ["## Held-out PR-AUC of every defender generation", "",
                  "Generation 0 is the Milestone 3 GNN in every lineage.", "",
                  _md(gen_table.pivot_table(index="defender_generation", columns="lineage", values="auprc").reset_index()),
                  ""]
    if len(matrix):
        lines += ["## Cross-play: defender generation x archive policy (in-distribution episodes)", "",
                  "PR-AUC of one policy's accounts against all benign accounts of the episodes it ran in. "
                  "A drop in a column for later defender generations would be forgetting.", ""]
        for lin, part in matrix.groupby("lineage", sort=False):
            lines += [f"`{lin}`", "", _md(part.pivot_table(index="defender_generation", columns="policy",
                                                            values="auprc").reset_index()), ""]
    if len(diag):
        cols = ["pnl_cents", "orders", "fills", "cancel_ratio", "opposite_resting_share_aggressive",
                "imbalance_tilt_aggressive", "opposite_resting_share_passive", "imbalance_tilt_passive",
                "flip_after_cancel_rate"]
        tab = diag.groupby(["policy", "generation"])[cols].mean().reset_index().sort_values("generation")
        sig = {a: v["spoofing_signature"] for a, v in h1["arms"].items()}
        tab["spoofing_signature"] = [str(sig.get("ppo_no_cancel" if p == "benign_no_cancel" else p, "")) for p in tab["policy"]]
        lines += ["## Strategy evolution (each policy alone with the hard negatives, diagnostic seeds)", "",
                  f"Spoofing signature thresholds as in Milestone 2: {SIGNATURE_THRESHOLDS}.", "", _md(tab), ""]
    if len(curves):
        last = curves.sort_values("episode").groupby(["arm", "seed", "env"]).tail(10)
        cols = [c for c in ("return", "pnl_cents", "detector_risk", "detector_score", "fills", "cancels")
                if c in last.columns]
        lines += ["## Attacker training, last 10 episodes per env", "",
                  _md(last.groupby("generation")[cols].mean().reset_index()), ""]
    dtab = [{"lineage": lin, "generation": e["generation"], "val_auprc": e.get("val_auprc", math.nan),
             "threshold": e["threshold"], "train_episodes": e.get("train_episodes", 0)}
            for lin, gens in state.defenders.items() for e in gens]
    lines += ["## Defender rounds", "", _md(pd.DataFrame(dtab)), "",
              "## Archive", "", _md(pd.DataFrame(state.archive.to_list())[["name", "generation", "parent", "opponent"]]),
              "", "## Isolation audit", "",
              _md(pd.DataFrame(audit["checks"]).assign(detail=lambda x: x["detail"].astype(str))), "",
              "## Figures", "",
              "- `h2_auprc.png`, `heldout_by_generation.png`, `crossplay.png`, `coevolution_dynamics.png`", ""]
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

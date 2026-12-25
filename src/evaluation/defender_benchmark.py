"""Milestone 3 benchmark: temporal heterogeneous GNN versus rule, supervised and probabilistic baselines.

Steps:

1. **Episodes.** Each split is a disjoint range of seeds (split by episode, so
   no market path is shared between train and test). Episodes run in parallel
   worker processes. Each worker simulates the episode, prepares the remapped
   tables, builds the snapshot graphs and the per-account tabular features at
   every snapshot time, and caches them under ``<run_dir>/cache/``. Labels are
   stored separately (``meta.json``) and are only joined at training and
   evaluation time.
2. **Detectors.** All are trained on ``train`` and use ``val`` only for early
   stopping and for choosing the alert threshold (maximum F1). Tabular,
   supervised and GNN models train on every snapshot of the training episodes.
3. **Evaluation.** The unit is one (episode, account) at the last snapshot
   (accounts with at least one order). ``test`` holds unseen seeds with the
   training attacker types. ``test_heldout`` holds attacker types never seen in
   training (an early look at H2; the co-evolution comparison itself is
   Milestone 4). Also reported: AUPRC by snapshot time (streaming), alert rates
   per agent type (recall for attackers, false alerts for each benign type
   including the hard negatives), and single-feature shortcut AUPRCs.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.baselines.features import FEATURES, account_features
from src.baselines.probabilistic_nn import PNNConfig, SpoofabilityPNN, execution_data, price_move_data
from src.baselines.rule_based import RuleBasedSurveillance, RuleConfig
from src.baselines.supervised import SupervisedConfig, SupervisedDetector
from src.defender.episodes import EpisodeConfig, run_episode
from src.defender.gnn_model import GNNConfig, GraphEpisode, predict, train_gnn
from src.defender.graph_builder import build_sequence, prepare_episode, snapshot_times
from src.evaluation.metrics import best_f1_threshold, bootstrap_auprc, detection_metrics, recall_by_type
from src.simulator.config import SimulationConfig, from_dict
from src.utils.io import save_json, save_yaml

_SINGLE_THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
MODEL_LABELS = {
    "gnn": "Temporal hetero GNN",
    "gnn_static": "GNN, no temporal memory (ablation)",
    "rules": "Rule-based surveillance",
    "gbm": "Supervised GBM",
    "logreg": "Supervised logistic regression",
    "pnn": "Probabilistic NAM (Fabre & Challet-style)",
}
SHORTCUT_FEATURES = ("max_log_size", "max_depth_share", "cancel_ratio", "otr", "flip_after_cancel_rate",
                     "self_trade_frac")
# A single raw feature that ranks one attacker type above all benign accounts at least this well
# (AUPRC, either direction) "identifies it by itself" and is reported as a shortcut.
SHORTCUT_AUPRC = 0.9


@dataclass
class SplitConfig:
    name: str
    seed_start: int
    num_episodes: int
    attacker_types: list[str] = field(default_factory=lambda: ["spoofer", "layering"])
    episode: dict[str, Any] = field(default_factory=dict)  # overrides of the benchmark EpisodeConfig

    @property
    def seeds(self) -> list[int]:
        return list(range(self.seed_start, self.seed_start + self.num_episodes))

    def episode_config(self, base: EpisodeConfig) -> EpisodeConfig:
        """The benchmark episode settings with this split's attacker types and overrides."""
        if "attacker_types" in self.episode:
            raise ValueError(f"split {self.name}: set attacker_types on the split, not in its episode overrides")
        unknown = set(self.episode) - {f.name for f in dataclasses.fields(EpisodeConfig)}
        if unknown:
            raise KeyError(f"split {self.name}: unknown episode keys {sorted(unknown)}")
        return dataclasses.replace(base, attacker_types=list(self.attacker_types), **self.episode)


def _default_splits() -> list[SplitConfig]:
    return [
        SplitConfig("train", 10_000, 32),
        SplitConfig("val", 20_000, 8),
        SplitConfig("test", 30_000, 12),
        SplitConfig("test_heldout", 40_000, 12, ["momentum_ignition", "wash_trader"]),
    ]


@dataclass
class BenchmarkConfig:
    run_name: str = "default"
    output_dir: str = "results/defender"
    workers: int = 3
    torch_threads: int = 4
    window_s: float = 60.0
    first_snapshot_s: float = 600.0
    reuse_cache: bool = True
    make_plots: bool = True
    n_boot: int = 1_000
    run_static_ablation: bool = True
    splits: list[SplitConfig] = field(default_factory=_default_splits)
    episode: EpisodeConfig = field(default_factory=EpisodeConfig)
    gnn: GNNConfig = field(default_factory=GNNConfig)
    rules: RuleConfig = field(default_factory=RuleConfig)
    gbm: SupervisedConfig = field(default_factory=lambda: SupervisedConfig(kind="gbm"))
    logreg: SupervisedConfig = field(default_factory=lambda: SupervisedConfig(kind="logreg"))
    pnn: PNNConfig = field(default_factory=PNNConfig)

    def __post_init__(self) -> None:
        names = [s.name for s in self.splits]
        if not {"train", "val"} <= set(names) or len(set(names)) != len(names):
            raise ValueError(f"splits need unique names including 'train' and 'val', got {names}")
        seeds = [s for sp in self.splits for s in sp.seeds]
        if len(seeds) != len(set(seeds)):
            raise ValueError("split seed ranges overlap")
        for sp in self.splits:
            ep = sp.episode_config(self.episode)
            if ep.duration_s != self.episode.duration_s:
                raise ValueError(f"split {sp.name}: every split must use the same episode duration")
        if self.first_snapshot_s + self.window_s > self.episode.duration_s:
            raise ValueError("episode too short for one snapshot window")


def load_benchmark_config(raw: dict[str, Any]) -> tuple[SimulationConfig, BenchmarkConfig]:
    unknown = set(raw) - {"simulation", "benchmark"}
    if unknown:
        raise KeyError(f"unknown top-level config keys: {sorted(unknown)}")
    sim = SimulationConfig.from_dict(raw.get("simulation") or {})
    bench_raw = dict(raw.get("benchmark") or {})
    splits = bench_raw.pop("splits", None)
    bench = from_dict(BenchmarkConfig, bench_raw)
    if splits is not None:
        bench = dataclasses.replace(bench, splits=[from_dict(SplitConfig, s) for s in splits])
    return sim, bench


# ------------------------------------------------------------------ episodes
def _episode_dir(cache: Path, split: str, seed: int) -> Path:
    return cache / f"{split}_{seed}"


def cache_result(result, split: str, seed: int, out: Path, times: np.ndarray, window_s: float, tick_size: int,
                 simulate_s: float = math.nan, extra_meta: dict | None = None) -> dict:
    """Prepare, graph and featurise one finished episode, and cache it in the benchmark layout.

    Writes ``graphs.pt``, ``features.npz`` (account features at every snapshot), ``episode.pkl``
    (remapped tables) and ``meta.json`` (labels and agent types in node order, kept out of every input).
    Shared by the Milestone 3 benchmark and the Milestone 4 co-evolution and H2 episodes.
    """
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    ep = prepare_episode(
        result.events, result.trades, result.l1, len(result.agents),
        np.random.default_rng(np.random.SeedSequence([seed, 0xACC])), tick_size,
    )
    agents = result.agents
    n_events = len(result.events)
    graphs = build_sequence(ep, times, window_s)
    feats = np.stack([account_features(ep, t).to_numpy(dtype=np.float32) for t in times])
    # Labels in node (remapped) order; kept out of every model input.
    node = ep.account_perm[agents["account_id"].to_numpy()]
    labels = np.zeros(ep.num_accounts, dtype=int)
    types = np.empty(ep.num_accounts, dtype=object)
    labels[node] = agents["manipulative"].to_numpy().astype(int)
    types[node] = agents["agent_type"].to_numpy()
    torch.save(graphs, out / "graphs.pt")
    np.savez_compressed(out / "features.npz", features=feats)
    with open(out / "episode.pkl", "wb") as f:
        pickle.dump(ep, f, protocol=pickle.HIGHEST_PROTOCOL)
    meta = {
        "split": split,
        "seed": seed,
        "times": [float(t) for t in times],
        "num_accounts": int(ep.num_accounts),
        "labels": labels.tolist(),
        "agent_types": types.tolist(),
        "num_events": int(n_events),
        "num_orders": int(len(ep.orders)),
        "num_trades": int(len(ep.trades)),
        "mean_order_nodes": float(np.mean([g["order"].num_nodes for g in graphs])),
        "simulate_s": simulate_s,
        "total_s": simulate_s + time.perf_counter() - start,
        **(extra_meta or {}),
    }
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return meta


def build_episode_cache(
    sim: SimulationConfig, bench: BenchmarkConfig, split: SplitConfig, seed: int, cache: Path
) -> dict:
    """Simulate one episode and cache graphs, tabular features, tables and labels."""
    torch.set_num_threads(1)
    out = _episode_dir(cache, split.name, seed)
    meta_path = out / "meta.json"
    if bench.reuse_cache and meta_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))
    start = time.perf_counter()
    ep_cfg = split.episode_config(bench.episode)
    result = run_episode(seed, ep_cfg, sim)
    sim_s = time.perf_counter() - start
    times = snapshot_times(bench.first_snapshot_s, ep_cfg.duration_s, bench.window_s)
    return cache_result(result, split.name, seed, out, times, bench.window_s, sim.rules.tick_size, sim_s)


def _run_parallel(sim: SimulationConfig, bench: BenchmarkConfig, cache: Path, log) -> dict[str, list[dict]]:
    jobs = [(sp, s) for sp in bench.splits for s in sp.seeds]
    metas: dict[str, list[dict]] = {sp.name: [] for sp in bench.splits}
    if bench.workers <= 1:
        for sp, s in jobs:
            metas[sp.name].append(build_episode_cache(sim, bench, sp, s, cache))
        return metas
    saved = {k: os.environ.get(k) for k in _SINGLE_THREAD_ENV}
    os.environ.update({k: "1" for k in _SINGLE_THREAD_ENV})
    try:
        with ProcessPoolExecutor(bench.workers) as pool:
            futs = [(sp.name, pool.submit(build_episode_cache, sim, bench, sp, s, cache)) for sp, s in jobs]
            for i, (name, fut) in enumerate(futs):
                metas[name].append(fut.result())
                if log and (i + 1) % 8 == 0:
                    log(f"  episodes ready: {i + 1}/{len(futs)}")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return metas


# --------------------------------------------------------------- score table
def _score_frame(metas: dict[str, list[dict]], cache: Path) -> pd.DataFrame:
    """One row per (split, episode, snapshot, account) with features and labels."""
    parts = []
    for split, ms in metas.items():
        for m in ms:
            feats = np.load(_episode_dir(cache, split, m["seed"]) / "features.npz")["features"]
            k, n, _ = feats.shape
            df = pd.DataFrame(feats.reshape(k * n, -1), columns=list(FEATURES))
            df.insert(0, "split", split)
            df.insert(1, "episode", m["seed"])
            df.insert(2, "k", np.repeat(np.arange(k), n))
            df.insert(3, "t", np.repeat(m["times"], n))
            df.insert(4, "account", np.tile(np.arange(n), k))
            df.insert(5, "label", np.tile(m["labels"], k))
            df.insert(6, "agent_type", np.tile(np.asarray(m["agent_types"], dtype=object), k))
            df.insert(7, "active", df["log_submits"].to_numpy() > 0)
            df.insert(8, "final", df["k"].to_numpy() == k - 1)
            parts.append(df)
    return pd.concat(parts, ignore_index=True)


def _graph_loader(path: Path, labels: list[int]):
    def load() -> GraphEpisode:
        return GraphEpisode(torch.load(path, weights_only=False), np.asarray(labels))
    return load


# --------------------------------------------------------------------- run
@dataclass
class BenchmarkResult:
    run_dir: Path
    metrics: pd.DataFrame
    scores: pd.DataFrame
    timings: dict[str, float]


def run_benchmark(sim: SimulationConfig, bench: BenchmarkConfig, log=print) -> BenchmarkResult:
    run_dir = Path(bench.output_dir) / bench.run_name
    cache = run_dir / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    save_yaml({"simulation": sim.to_dict(), "benchmark": dataclasses.asdict(bench)}, run_dir / "config_used.yaml")
    torch.set_num_threads(bench.torch_threads)
    timings: dict[str, float] = {}

    def stage(name: str, t0: float) -> None:
        timings[name] = time.perf_counter() - t0
        log(f"[{name}] {timings[name]:.0f}s")

    t0 = time.perf_counter()
    n_eps = sum(sp.num_episodes for sp in bench.splits)
    log(f"[episodes] {n_eps} episodes of {bench.episode.duration_s:.0f}s on {bench.workers} worker(s)")
    metas = _run_parallel(sim, bench, cache, log)
    stage("episodes", t0)

    frame = _score_frame(metas, cache)
    train = frame[(frame["split"] == "train") & frame["active"]]
    X_train, y_train = train.loc[:, list(FEATURES)], train["label"].to_numpy()

    t0 = time.perf_counter()
    rules = RuleBasedSurveillance(bench.rules).fit(X_train, y_train)
    frame["rules"] = rules.score(frame.loc[:, list(FEATURES)])
    stage("rules", t0)

    t0 = time.perf_counter()
    supervised = {}
    for name, cfg in (("gbm", bench.gbm), ("logreg", bench.logreg)):
        supervised[name] = SupervisedDetector(cfg).fit(X_train, y_train)
        frame[name] = supervised[name].score(frame.loc[:, list(FEATURES)])
    stage("supervised", t0)

    t0 = time.perf_counter()
    pnn = SpoofabilityPNN(bench.pnn)
    rng = np.random.default_rng(bench.pnn.seed)
    px, py, ex, ey = [], [], [], []
    for m in metas["train"]:
        ep = _load_episode(cache, "train", m["seed"])
        X, y = price_move_data(ep, bench.pnn.horizon_s)
        px.append(X), py.append(y)
        X, y = execution_data(ep, bench.pnn.max_orders_per_episode, rng)
        ex.append(X), ey.append(y)
    pnn.fit_arrays(np.vstack(px), np.concatenate(py), np.vstack(ex), np.concatenate(ey))
    pnn_scores = np.zeros(len(frame))
    offset = 0
    for split, ms in metas.items():
        for m in ms:
            ep = _load_episode(cache, split, m["seed"])
            o_scores = pnn.order_scores(ep)
            for t in m["times"]:
                pnn_scores[offset: offset + ep.num_accounts] = pnn.account_scores(ep, t, o_scores)
                offset += ep.num_accounts
    frame["pnn"] = pnn_scores
    stage("pnn", t0)

    loaders = {
        split: [_graph_loader(_episode_dir(cache, split, m["seed"]) / "graphs.pt", m["labels"]) for m in ms]
        for split, ms in metas.items()
    }
    histories = {}
    variants = [("gnn", bench.gnn)]
    if bench.run_static_ablation:
        variants.append(("gnn_static", dataclasses.replace(bench.gnn, temporal=False)))
    for name, cfg in variants:
        t0 = time.perf_counter()
        log(f"[{name}] training on {len(loaders['train'])} episodes")
        model, histories[name] = train_gnn(loaders["train"], loaders["val"], cfg, log=log)
        torch.save(model.state_dict(), run_dir / f"{name}.pt")
        col = np.zeros(len(frame))
        offset = 0
        for split in metas:
            for load in loaders[split]:
                p = predict(model, load().graphs).reshape(-1)
                col[offset: offset + len(p)] = p
                offset += len(p)
        frame[name] = col
        stage(name, t0)

    models = [m for m in MODEL_LABELS if m in frame.columns]
    metrics, thresholds = _evaluate(frame, models, bench, metas)
    # Fitted detectors for later milestones (scoring PPO attackers, co-evolution).
    with open(run_dir / "detectors.pkl", "wb") as f:
        pickle.dump({"rules": rules, **supervised, "pnn": pnn, "thresholds": thresholds,
                     "window_s": bench.window_s, "first_snapshot_s": bench.first_snapshot_s,
                     "gnn_config": {name: dataclasses.asdict(cfg) for name, cfg in variants}}, f)
    _write_outputs(run_dir, frame, metrics, thresholds, models, histories, pnn, rules, bench, metas, timings)
    return BenchmarkResult(run_dir, metrics, frame, timings)


def _load_episode(cache: Path, split: str, seed: int):
    with open(_episode_dir(cache, split, seed) / "episode.pkl", "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------- evaluation
def _evaluate(frame: pd.DataFrame, models: list[str], bench: BenchmarkConfig, metas) -> tuple[pd.DataFrame, dict]:
    final = frame[frame["final"] & frame["active"]]
    val = final[final["split"] == "val"]
    thresholds = {m: best_f1_threshold(val["label"].to_numpy(), val[m].to_numpy()) for m in models}
    rows = []
    for split in [s for s in metas if s != "train"]:
        part = final[final["split"] == split]
        for m in models:
            met = detection_metrics(part["label"].to_numpy(), part[m].to_numpy(), thresholds[m])
            lo, hi = bootstrap_auprc(part, m, bench.n_boot) if part["label"].any() else (math.nan, math.nan)
            rows.append({"split": split, "model": m, **met, "auprc_lo": lo, "auprc_hi": hi,
                         "threshold": thresholds[m]})
    return pd.DataFrame(rows), thresholds


def _md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("" if math.isnan(v) else format(v, floatfmt))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _write_outputs(run_dir, frame, metrics, thresholds, models, histories, pnn, rules, bench, metas, timings) -> None:
    final = frame[frame["final"] & frame["active"]]
    keep = ["split", "episode", "account", "agent_type", "label", *models]
    final[keep].to_csv(run_dir / "scores_final.csv", index=False)
    metrics.to_csv(run_dir / "metrics.csv", index=False)

    # Streaming: AUPRC by snapshot on each test split.
    from sklearn.metrics import average_precision_score

    over_time = []
    for split in [s for s in metas if s.startswith("test")]:
        part = frame[(frame["split"] == split) & frame["active"]]
        for k, g in part.groupby("k"):
            if g["label"].any():
                over_time.append({"split": split, "k": int(k), "t": float(g["t"].iloc[0]),
                                  **{m: float(average_precision_score(g["label"], g[m])) for m in models}})
    over_time = pd.DataFrame(over_time)
    over_time.to_csv(run_dir / "auprc_over_time.csv", index=False)

    # Alert rates per agent type at the validation threshold.
    rates = []
    for split in [s for s in metas if s.startswith("test")]:
        part = final[final["split"] == split]
        for m in models:
            r = recall_by_type(part, m, thresholds[m])
            rates.append({"split": split, "model": m, **r.to_dict()})
    rates = pd.DataFrame(rates)
    rates.to_csv(run_dir / "alert_rate_by_type.csv", index=False)

    # Shortcut check: how well does a single raw feature rank accounts?
    shortcut = []
    for split in [s for s in metas if s.startswith("test")]:
        part = final[final["split"] == split]
        for f in SHORTCUT_FEATURES:
            shortcut.append({"split": split, "feature": f,
                             "auprc": float(average_precision_score(part["label"], part[f]))})
    shortcut = pd.DataFrame(shortcut)
    shortcut.to_csv(run_dir / "shortcut_features.csv", index=False)
    scan = single_feature_scan(final, [s for s in metas if s != "train"])
    scan.to_csv(run_dir / "single_feature_scan.csv", index=False)

    episodes = pd.DataFrame([{k: v for k, v in m.items() if k not in ("labels", "agent_types", "times")}
                             | {"attackers": int(np.sum(m["labels"])), "accounts": m["num_accounts"]}
                             for ms in metas.values() for m in ms])
    episodes.to_csv(run_dir / "episodes.csv", index=False)
    save_json({"metrics": metrics.to_dict(orient="records"), "thresholds": thresholds,
               "rule_thresholds": rules.thresholds, "histories": histories, "timings": timings},
              run_dir / "summary.json")
    shapes = pnn.shape_functions()
    for name, df in shapes.items():
        df.to_csv(run_dir / f"pnn_shape_{name}.csv", index=False)

    if bench.make_plots:
        from src.evaluation.defender_plots import plot_auprc_over_time, plot_pnn_shapes, plot_pr_curves

        plot_pr_curves(final, models, [s for s in metas if s.startswith("test")], run_dir / "pr_curves.png")
        if len(over_time):
            plot_auprc_over_time(over_time, models, run_dir / "auprc_over_time.png")
        plot_pnn_shapes(shapes, run_dir / "pnn_shape_functions.png")

    _write_report(run_dir, metrics, rates, shortcut, episodes, histories, timings, models, bench, scan)


def single_feature_scan(final: pd.DataFrame, splits: list[str], features=FEATURES) -> pd.DataFrame:
    """AUPRC of every single raw feature for each attacker type against all benign accounts.

    Positives are the accounts of one attacker type, negatives every benign account (other attacker
    types are left out). A feature can identify a type by a high *or* a low value, so both directions
    are scored and the better one is kept. ``identifies`` marks AUPRC >= ``SHORTCUT_AUPRC``.
    """
    from sklearn.metrics import average_precision_score

    rows = []
    for split in splits:
        part = final[final["split"] == split]
        benign = part[part["label"] == 0]
        for kind in sorted(part.loc[part["label"] == 1, "agent_type"].unique()):
            pos = part[(part["label"] == 1) & (part["agent_type"] == kind)]
            both = pd.concat([pos, benign])
            y = np.r_[np.ones(len(pos)), np.zeros(len(benign))]
            for f in features:
                x = both[f].to_numpy(dtype=float)
                up, down = average_precision_score(y, x), average_precision_score(y, -x)
                rows.append({"split": split, "attacker_type": kind, "feature": f, "auprc": float(max(up, down)),
                             "direction": "high" if up >= down else "low", "positives": len(pos),
                             "prevalence": float(y.mean()), "identifies": bool(max(up, down) >= SHORTCUT_AUPRC)})
    return pd.DataFrame(rows)


def _write_report(run_dir, metrics, rates, shortcut, episodes, histories, timings, models, bench,
                  scan: pd.DataFrame | None = None) -> None:
    lines = [f"# Milestone 3 defender benchmark: `{bench.run_name}`", ""]
    lines += [
        "Unit of evaluation: one (episode, account) at the last snapshot. Alert thresholds are chosen on "
        "`val` (max F1) and applied unchanged. AUPRC intervals are 95% episode-level bootstrap.", "",
        "## Episodes", "",
        _md_table(episodes.groupby("split").agg(
            episodes=("seed", "count"), attackers=("attackers", "sum"), accounts=("accounts", "mean"),
            orders=("num_orders", "mean"), order_nodes_per_snapshot=("mean_order_nodes", "mean"),
        ).reset_index(), ".0f"), "",
        "## Detection metrics", "",
    ]
    show = metrics.assign(model=metrics["model"].map(MODEL_LABELS))[
        ["split", "model", "auprc", "auprc_lo", "auprc_hi", "roc_auc", "precision", "recall", "f1", "alerts",
         "positives", "n"]]
    lines += [_md_table(show), "", "## Alert rate by agent type (recall for attackers, false-alert rate otherwise)", ""]
    if len(rates):
        lines += [_md_table(rates.assign(model=rates["model"].map(MODEL_LABELS))), ""]
    if len(shortcut):
        lines += ["## Single-feature shortcut AUPRC", "",
                  "If one raw feature ranked attackers well, a detector could rely on it. The hard negatives "
                  "are there to keep these low.", "", _md_table(shortcut), ""]
    if scan is not None and len(scan):
        top = (scan.sort_values("auprc", ascending=False).groupby(["split", "attacker_type"]).head(3)
               .sort_values(["split", "attacker_type", "auprc"], ascending=[True, True, False]))
        flagged = scan[scan["identifies"]]
        lines += ["## Single-feature scan per attacker type", "",
                  f"Every raw feature against each attacker type (positives) vs all benign accounts, best direction. "
                  f"AUPRC >= {SHORTCUT_AUPRC} means one feature identifies the type by itself. Top 3 per type:", "",
                  _md_table(top[["split", "attacker_type", "feature", "direction", "auprc", "positives", "prevalence"]]),
                  "", f"Features at or above {SHORTCUT_AUPRC}: "
                  + (", ".join(f"{r.feature} ({r.attacker_type}, {r.split}, {r.auprc:.2f})" for r in flagged.itertuples())
                     if len(flagged) else "none") + ".", ""]
    lines += ["## GNN training", ""]
    for name, hist in histories.items():
        best = max(hist, key=lambda h: h["val_auprc"])
        lines.append(f"- `{name}`: {len(hist)} epochs, best val AUPRC {best['val_auprc']:.3f} at epoch {best['epoch']}")
    lines += ["", "## Timings (s)", "", ", ".join(f"{k} {v:.0f}" for k, v in timings.items()), ""]
    lines += ["## Figures", "", "- `pr_curves.png`, `auprc_over_time.png`, `pnn_shape_functions.png`", ""]
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

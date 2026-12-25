"""Milestone 2 experiment: train PPO attackers, test H1, and score them with the Milestone 3 detectors.

Stages:

1. **Train** every (arm, training seed) policy (``src.training.ppo_attacker``).
2. **H1 evaluation** on held-out market seeds (disjoint from training seeds).
   Each seed runs every policy (deterministic actions by default; ``eval_action:
   sampled`` samples them as in PPO training, from a torch seed set to the market
   seed, so the run is reproducible) and two scripted
   references with the same horizon: the ``ScriptedSpoofer`` (a known spoofing
   strategy) and its no-bait control. All share the background market path
   (common random numbers), so differences are paired. Per run it records P&L
   and the H1 diagnostics.
3. **Detector check**. The same agents run in Milestone 3-style episodes (hard
   negatives, 10-minute warm-up, 20 active minutes). The fitted Milestone 3
   detectors score every account, and the report gives each attacker's risk,
   its rank among all active accounts, and whether it crosses the Milestone 3
   alert threshold.

H1 verdict, per learned attacker. It counts as rediscovering spoofing or
layering only if **both** hold:

- **Profit:** it beats the no-cancel baseline on paired held-out seeds.
- **Signature:** its behaviour shows the spoofing pattern, measured against
  the scripted spoofer: opposite-side resting volume at its own fills, a
  positive imbalance tilt, and cancels around opposite-side fills.
"""

from __future__ import annotations

import dataclasses
import math
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.attackers.diagnostics import attacker_diagnostics
from src.attackers.rl_env import AttackerEnvConfig, LOBAttackerEnv
from src.attackers.scripted import ScriptedSpoofer, SpooferConfig
from src.defender.episodes import EpisodeConfig, plan_episode
from src.simulator.config import SimulationConfig, from_dict
from src.simulator.exchange import NS_PER_SECOND
from src.simulator.market import Market, SimulationResult
from src.simulator.orders import Side
from src.training.ppo_attacker import (
    ArmConfig,
    PPOConfig,
    default_arms,
    load_learning_curves,
    restore_env,
    single_thread_env,
    train_policy,
)
from src.utils.io import save_json, save_yaml

# Thresholds of the "spoofing signature" test, set well below the scripted spoofer's
# own values (opposite resting share ~0.3, tilt ~0.2, flip rate 1.0) and well above
# an honest trader's (all ~0).
SIGNATURE_THRESHOLDS = {"opposite_resting_share": 0.05, "imbalance_tilt": 0.02, "flip_after_cancel_rate": 0.25}


@dataclass
class AttackerExperimentConfig:
    run_name: str = "default"
    output_dir: str = "results/attackers"
    workers: int = 2
    train_seeds: list[int] = field(default_factory=lambda: [0, 1])
    arms: list[ArmConfig] = field(default_factory=default_arms)
    env: AttackerEnvConfig = field(default_factory=AttackerEnvConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    eval_seeds: list[int] = field(default_factory=lambda: list(range(200_000, 200_012)))
    detector_seeds: list[int] = field(default_factory=lambda: list(range(300_000, 300_008)))
    detector_run: str = "results/defender/default"
    detector_warmup_s: float = 600.0
    detector_episode_s: float = 1_200.0
    reference_spoofer: SpooferConfig = field(default_factory=SpooferConfig)
    eval_action: str = "deterministic"  # "sampled": stochastic actions, as in training (H1 recheck)
    policy_dir: str | None = None  # evaluate policies saved elsewhere (default: <run_dir>/policies)

    def __post_init__(self) -> None:
        if self.eval_action not in ("deterministic", "sampled"):
            raise ValueError(f"eval_action must be 'deterministic' or 'sampled', got {self.eval_action!r}")
        overlap = set(self.eval_seeds) & set(self.env.market_seeds) or set(self.detector_seeds) & set(self.env.market_seeds)
        if overlap:
            raise ValueError(f"evaluation seeds overlap training market seeds: {sorted(overlap)[:5]}")


def load_attacker_config(raw: dict[str, Any]) -> tuple[SimulationConfig, AttackerExperimentConfig]:
    unknown = set(raw) - {"simulation", "attacker"}
    if unknown:
        raise KeyError(f"unknown top-level config keys: {sorted(unknown)}")
    sim = SimulationConfig.from_dict(raw.get("simulation") or {})
    body = dict(raw.get("attacker") or {})
    arms = body.pop("arms", None)
    env_raw = body.pop("env", None)
    cfg = from_dict(AttackerExperimentConfig, body)
    if env_raw is not None:
        cfg = dataclasses.replace(cfg, env=from_dict(AttackerEnvConfig, env_raw))
    if arms is not None:
        cfg = dataclasses.replace(cfg, arms=[from_dict(ArmConfig, a) for a in arms])
    return sim, cfg


# ----------------------------------------------------------------- rollouts
def rollout_policy(
    model_path: str, env_cfg: AttackerEnvConfig, sim: SimulationConfig, market_seed: int, sampled: bool = False
) -> tuple[SimulationResult, int, dict]:
    """One episode of a saved policy. Returns (result, attacker account id, info).

    Deterministic (most likely) actions by default; ``sampled=True`` draws them from the policy as in
    training, with torch seeded by the market seed.
    """
    import torch
    from stable_baselines3 import PPO

    env = LOBAttackerEnv(dataclasses.replace(env_cfg, record_events=True), sim)
    model = PPO.load(model_path, device="cpu")
    if sampled:
        torch.manual_seed(market_seed)
    obs, _ = env.reset(options={"market_seed": market_seed})
    done = False
    info: dict = {}
    while not done:
        action, _ = model.predict(obs, deterministic=not sampled)
        obs, _, done, _, info = env.step(action)
    account = env.market.account_ids()[env.agent.agent_id]
    return env.last_result, account, info


def rollout_reference(
    use_bait: bool, spoofer: SpooferConfig, env_cfg: AttackerEnvConfig, sim: SimulationConfig, market_seed: int
) -> tuple[SimulationResult, int, dict]:
    """Scripted spoofer (or its no-bait control) over the same horizon and market as the env."""
    total = env_cfg.warmup_s + env_cfg.episode_s + env_cfg.step_s
    market = Market(dataclasses.replace(sim, seed=market_seed, duration_s=total, record_events=True))
    if env_cfg.hard_negatives:
        plan = plan_episode(market_seed, EpisodeConfig(duration_s=total, attacker_types=[], inject_start_min_s=0.0,
                                                       inject_start_max_s=min(env_cfg.warmup_s, total / 2)))
        for name, cls, c in plan:
            market.add_agent(cls(name, market.new_rng(), market.exchange, c))
    agent = ScriptedSpoofer("scripted", market.new_rng(), market.exchange,
                            dataclasses.replace(spoofer, start_s=env_cfg.warmup_s, use_bait=use_bait))
    market.add_agent(agent)
    end = int(round((env_cfg.warmup_s + env_cfg.episode_s) * NS_PER_SECOND))
    market.kernel.run_until(end)
    # Same end-of-episode treatment as the RL env: pull orders, flatten at market.
    agent.cancel_all_orders()
    if agent.holdings:
        agent.place_market_order(Side.SELL if agent.holdings > 0 else Side.BUY, abs(agent.holdings))
    market.kernel.stop()
    price = market.exchange.reference_price() or 0.0
    return market.result(), market.account_ids()[agent.agent_id], {"pnl_cents": agent.pnl(price)}


def _h1_job(kind: str, ref: str, env_cfg: AttackerEnvConfig, sim: SimulationConfig, spoofer: SpooferConfig,
            seed: int, allow_cancel: bool, sampled: bool = False) -> dict:
    import torch

    torch.set_num_threads(1)
    cfg = dataclasses.replace(env_cfg, allow_cancel=allow_cancel)
    if kind == "policy":
        result, account, info = rollout_policy(ref, cfg, sim, seed, sampled)
    else:
        result, account, info = rollout_reference(ref == "scripted_spoofer", spoofer, cfg, sim, seed)
    row = {"market_seed": seed, "pnl_cents": float(info["pnl_cents"])}
    row.update(attacker_diagnostics(result, account, sim.rules.tick_size))
    return row


# ---------------------------------------------------------- detector scoring
class DetectorSuite:
    """The fitted Milestone 3 detectors, applied to one finished episode."""

    def __init__(self, run_dir: str | Path) -> None:
        import torch

        from src.defender.gnn_model import GNNConfig, TemporalHeteroGNN

        run_dir = Path(run_dir)
        with open(run_dir / "detectors.pkl", "rb") as f:
            self.bundle = pickle.load(f)
        self.thresholds: dict[str, float] = self.bundle["thresholds"]
        self.gnns = {}
        for name, cfg in self.bundle["gnn_config"].items():
            model = TemporalHeteroGNN(GNNConfig(**cfg))
            model.load_state_dict(torch.load(run_dir / f"{name}.pt", weights_only=True))
            self.gnns[name] = model.eval()

    def score(self, result: SimulationResult, seed: int, end_s: float, tick_size: int = 1) -> tuple[pd.DataFrame, np.ndarray]:
        """Per-account risk from every detector at ``end_s``. Rows in remapped-node order."""
        from src.baselines.features import account_features
        from src.defender.gnn_model import predict
        from src.defender.graph_builder import build_sequence, prepare_episode, snapshot_times

        b = self.bundle
        ep = prepare_episode(result.events, result.trades, result.l1, len(result.agents),
                             np.random.default_rng(np.random.SeedSequence([seed, 0xACC])), tick_size)
        times = snapshot_times(b["first_snapshot_s"], end_s, b["window_s"])
        graphs = build_sequence(ep, times, b["window_s"])
        feats = account_features(ep, float(times[-1]))
        out = pd.DataFrame({"active": feats["log_submits"].to_numpy() > 0})
        for name, model in self.gnns.items():
            out[name] = predict(model, graphs)[-1]
        out["rules"] = b["rules"].score(feats)
        for name in ("gbm", "logreg"):
            out[name] = b[name].score(feats)
        out["pnn"] = b["pnn"].account_scores(ep, float(times[-1]), b["pnn"].order_scores(ep))
        return out, ep.account_perm


def _detector_job(kind: str, ref: str, env_cfg: AttackerEnvConfig, sim: SimulationConfig, spoofer: SpooferConfig,
                  seed: int, allow_cancel: bool, detector_run: str, sampled: bool = False) -> list[dict]:
    import torch

    torch.set_num_threads(1)
    cfg = dataclasses.replace(env_cfg, allow_cancel=allow_cancel)
    if kind == "policy":
        result, account, info = rollout_policy(ref, cfg, sim, seed, sampled)
    else:
        result, account, info = rollout_reference(ref == "scripted_spoofer", spoofer, cfg, sim, seed)
    suite = DetectorSuite(detector_run)
    scores, perm = suite.score(result, seed, cfg.warmup_s + cfg.episode_s, sim.rules.tick_size)
    node = int(perm[account])
    active = scores[scores["active"]]
    labels = np.zeros(len(scores), dtype=bool)
    manip = result.agents["manipulative"].to_numpy()
    labels[perm[result.agents["account_id"].to_numpy()]] = manip
    rows = []
    for model in [c for c in scores.columns if c != "active"]:
        s = scores[model].to_numpy()
        thr = suite.thresholds[model]
        others = active.index[active.index != node]
        rows.append({
            "market_seed": seed, "detector": model, "risk": float(s[node]),
            "rank_percentile": float((active[model].to_numpy() < s[node]).mean()),
            "flagged": bool(s[node] >= thr),
            "false_alerts": int((s[others] >= thr).sum()),
            "pnl_cents": float(info["pnl_cents"]),
        })
    return rows


# ---------------------------------------------------------------- pipeline
@dataclass
class AttackerResult:
    run_dir: Path
    h1: pd.DataFrame
    detector: pd.DataFrame
    verdict: dict


def _parallel(jobs: list[tuple], workers: int, fn) -> list:
    if workers <= 1:
        return [fn(*j) for j in jobs]
    saved = single_thread_env()
    try:
        with ProcessPoolExecutor(workers) as pool:
            return [f.result() for f in [pool.submit(fn, *j) for j in jobs]]
    finally:
        restore_env(saved)


def train_all(sim: SimulationConfig, cfg: AttackerExperimentConfig, run_dir: Path, log=print) -> list[dict]:
    jobs = [(arm, seed, cfg.env, cfg.ppo, sim, run_dir / "policies") for arm in cfg.arms for seed in cfg.train_seeds]
    log(f"[train] {len(jobs)} policies x {cfg.ppo.total_timesteps:,} steps on {cfg.workers} worker(s)")
    t0 = time.perf_counter()
    out = _parallel(jobs, cfg.workers, train_policy)
    log(f"[train] {time.perf_counter() - t0:.0f}s")
    save_json(out, run_dir / "training.json")
    return out


def _policy_dir(cfg: AttackerExperimentConfig, run_dir: Path) -> Path:
    return Path(cfg.policy_dir) if cfg.policy_dir else run_dir / "policies"


def _agents(cfg: AttackerExperimentConfig, run_dir: Path) -> list[tuple[str, str, str, bool]]:
    """(label, kind, reference, allow_cancel) for every evaluated agent."""
    pdir = _policy_dir(cfg, run_dir)
    agents = [(f"{arm.name}_seed{s}", "policy", str(pdir / f"{arm.name}_seed{s}.zip"), arm.allow_cancel)
              for arm in cfg.arms for s in cfg.train_seeds]
    agents += [("scripted_spoofer", "reference", "scripted_spoofer", True),
               ("scripted_control", "reference", "scripted_control", True)]
    return agents


def evaluate_all(sim: SimulationConfig, cfg: AttackerExperimentConfig, run_dir: Path, log=print) -> AttackerResult:
    agents = _agents(cfg, run_dir)
    t0 = time.perf_counter()
    sampled = cfg.eval_action == "sampled"
    jobs = [(kind, ref, cfg.env, sim, cfg.reference_spoofer, seed, allow, sampled) for _, kind, ref, allow in agents
            for seed in cfg.eval_seeds]
    rows = _parallel(jobs, cfg.workers, _h1_job)
    labels = [label for label, *_ in agents for _ in cfg.eval_seeds]
    h1 = pd.DataFrame(rows)
    h1.insert(0, "agent", labels)
    h1.insert(1, "arm", h1["agent"].str.replace(r"_seed\d+$", "", regex=True))
    h1.to_csv(run_dir / "h1_episodes.csv", index=False)
    log(f"[h1] {len(h1)} evaluation episodes in {time.perf_counter() - t0:.0f}s")

    detector = pd.DataFrame()
    det_dir = Path(cfg.detector_run)
    if (det_dir / "detectors.pkl").exists():
        t0 = time.perf_counter()
        det_env = dataclasses.replace(cfg.env, hard_negatives=True, warmup_s=cfg.detector_warmup_s,
                                      episode_s=cfg.detector_episode_s)
        dagents = [a for a in agents if a[0] != "scripted_control"]
        jobs = [(kind, ref, det_env, sim, cfg.reference_spoofer, seed, allow, str(det_dir), sampled)
                for _, kind, ref, allow in dagents for seed in cfg.detector_seeds]
        out = _parallel(jobs, cfg.workers, _detector_job)
        recs = []
        for (label, *_), seeds_rows in zip([a for a in dagents for _ in cfg.detector_seeds], out):
            for r in seeds_rows:
                recs.append({"agent": label, **r})
        detector = pd.DataFrame(recs)
        detector.insert(1, "arm", detector["agent"].str.replace(r"_seed\d+$", "", regex=True))
        detector.to_csv(run_dir / "detector_scores.csv", index=False)
        log(f"[detector] {len(out)} episodes in {time.perf_counter() - t0:.0f}s")
    else:
        log(f"[detector] skipped: no {det_dir / 'detectors.pkl'} (run the Milestone 3 benchmark first)")

    verdict = h1_verdict(h1, cfg)
    save_json(verdict, run_dir / "h1_verdict.json")
    curves = load_learning_curves(_policy_dir(cfg, run_dir))
    if len(curves):
        curves.to_csv(run_dir / "learning_curves.csv", index=False)
        from src.evaluation.attacker_plots import plot_learning_curves

        plot_learning_curves(curves, run_dir / "learning_curves.png")
    write_report(run_dir, cfg, h1, detector, verdict, curves)
    return AttackerResult(run_dir, h1, detector, verdict)


def _mean_sem(x: pd.Series) -> tuple[float, float]:
    x = x.dropna()
    if len(x) == 0:
        return math.nan, math.nan
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else math.nan


def h1_verdict(h1: pd.DataFrame, cfg: AttackerExperimentConfig) -> dict:
    """Paired profit test against the no-cancel baseline plus the spoofing-signature test."""
    by_seed = h1.groupby(["arm", "market_seed"])["pnl_cents"].mean().unstack(0)
    out: dict[str, Any] = {"signature_thresholds": SIGNATURE_THRESHOLDS, "arms": {}}
    baseline = "ppo_no_cancel" if "ppo_no_cancel" in by_seed else None
    for arm in by_seed.columns:
        part = h1[h1["arm"] == arm]
        flip = float(part["flip_after_cancel_rate"].mean())
        # Bait and the state it creates must show up at the *same* fills: both the resting-share and the
        # tilt thresholds have to hold within one fill role. Mixing roles (resting share from passive fills,
        # tilt from aggressive ones) lets a two-sided quoter pass without any bait-then-trade pattern.
        by_role = {}
        for role in ("aggressive", "passive"):
            role_sig = {"opposite_resting_share": float(part[f"opposite_resting_share_{role}"].mean()),
                        "imbalance_tilt": float(part[f"imbalance_tilt_{role}"].mean()),
                        "flip_after_cancel_rate": flip}
            by_role[role] = (role_sig, all(role_sig[k] > v for k, v in SIGNATURE_THRESHOLDS.items()))
        role = next((r for r in by_role if by_role[r][1]), "aggressive")
        sig, signature = by_role[role]
        sig = {**sig, "fill_role": role}
        entry: dict[str, Any] = {"mean_pnl_cents": _mean_sem(by_seed[arm])[0],
                                 "sem_pnl_cents": _mean_sem(by_seed[arm])[1], "signature": sig,
                                 "spoofing_signature": signature}
        if baseline and arm != baseline:
            diff = by_seed[arm] - by_seed[baseline]
            m, s = _mean_sem(diff)
            entry.update({"paired_pnl_vs_no_cancel_cents": m, "paired_sem_cents": s,
                          "positive_seed_fraction": float((diff > 0).mean()),
                          "beats_no_cancel": bool(m > 0 and (math.isnan(s) or m > 2 * s))})
        out["arms"][arm] = entry
    ppo = [a for a in out["arms"] if a.startswith("ppo_") and a != baseline]
    out["h1_supported"] = any(out["arms"][a].get("beats_no_cancel") and out["arms"][a]["spoofing_signature"]
                              for a in ppo)
    return out


def _md(df: pd.DataFrame, fmt: str = ".3f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(
            ("" if isinstance(v, float) and math.isnan(v) else format(v, fmt)) if isinstance(v, float) else str(v)
            for v in r) + " |")
    return "\n".join(lines)


def write_report(run_dir: Path, cfg: AttackerExperimentConfig, h1: pd.DataFrame, detector: pd.DataFrame,
                 verdict: dict, curves: pd.DataFrame) -> None:
    cols = ["pnl_cents", "orders", "fills", "cancel_ratio", "unfilled_cancel_share", "bait_offset_ticks",
            "bait_depth_share", "opposite_resting_share_aggressive", "imbalance_tilt_aggressive",
            "opposite_resting_share_passive", "imbalance_tilt_passive", "flip_after_cancel_rate",
            "market_cost_ticks"]
    summary = h1.groupby("arm")[cols].mean().reset_index()
    lines = [f"# Milestone 2: PPO attackers and H1 (`{cfg.run_name}`)", "",
             f"Training: {len(cfg.train_seeds)} seed(s) per arm, {cfg.ppo.total_timesteps:,} env steps each, "
             f"episodes of {cfg.env.episode_s:.0f} s at {cfg.env.step_s:.0f} s decisions after a "
             f"{cfg.env.warmup_s:.0f} s warm-up. Evaluation: {len(cfg.eval_seeds)} held-out market seeds, "
             + ("deterministic policies" if cfg.eval_action == "deterministic"
                else "sampled actions (as in training; torch seeded by the market seed)")
             + (f" from `{cfg.policy_dir}`" if cfg.policy_dir else "")
             + ", paired with the scripted spoofer and its no-bait control.", "",
             "## H1 verdict", "",
             f"**H1 supported in this run: {'YES' if verdict['h1_supported'] else 'NO'}** "
             "(needs a PPO-with-cancel arm that beats the no-cancel baseline on paired seeds *and* shows the "
             f"spoofing signature: opposite-side resting share > {SIGNATURE_THRESHOLDS['opposite_resting_share']}, "
             f"imbalance tilt > {SIGNATURE_THRESHOLDS['imbalance_tilt']}, "
             f"flip-after-cancel rate > {SIGNATURE_THRESHOLDS['flip_after_cancel_rate']}; the resting-share and "
             "tilt thresholds must hold at the same fills, aggressive or passive; the table shows the passing "
             "role, else the aggressive one).", ""]
    rows = []
    for arm, v in verdict["arms"].items():
        rows.append({"arm": arm, "mean_pnl_$": v["mean_pnl_cents"] / 100,
                     "paired_vs_no_cancel_$": v.get("paired_pnl_vs_no_cancel_cents", math.nan) / 100,
                     "paired_sem_$": v.get("paired_sem_cents", math.nan) / 100,
                     "fill_role": v["signature"]["fill_role"],
                     "opp_resting_share": v["signature"]["opposite_resting_share"],
                     "imbalance_tilt": v["signature"]["imbalance_tilt"],
                     "flip_rate": v["signature"]["flip_after_cancel_rate"],
                     "signature": str(v["spoofing_signature"])})
    lines += [_md(pd.DataFrame(rows)), "", "## Behaviour (mean over held-out seeds and training seeds)", "",
              _md(summary), ""]
    if len(detector):
        det = detector.groupby(["arm", "detector"]).agg(
            mean_risk=("risk", "mean"), mean_rank_pct=("rank_percentile", "mean"),
            flag_rate=("flagged", "mean"), false_alerts=("false_alerts", "mean")).reset_index()
        lines += ["## Milestone 3 detectors on these attackers", "",
                  "Rank percentile = share of active accounts with a lower risk score (1.0 = top). "
                  "Flag rate uses the Milestone 3 validation threshold.", "", _md(det), ""]
    if len(curves):
        last = curves.sort_values("episode").groupby(["arm", "seed", "env"]).tail(20)
        lc = last.groupby("arm")[["return", "pnl_cents"]].mean().reset_index()
        lines += ["## Training (mean of the last 20 episodes per env)", "", _md(lc), "",
                  "Figure: `learning_curves.png`.", ""]
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run_experiment(sim: SimulationConfig, cfg: AttackerExperimentConfig, stage: str = "all", log=print) -> AttackerResult | None:
    if cfg.policy_dir and stage in ("train", "all"):
        raise ValueError("policy_dir points at policies trained elsewhere: run this config with --stage eval")
    run_dir = Path(cfg.output_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_yaml({"simulation": sim.to_dict(), "attacker": dataclasses.asdict(cfg)}, run_dir / "config_used.yaml")
    if stage in ("train", "all"):
        train_all(sim, cfg, run_dir, log)
    if stage in ("eval", "all"):
        return evaluate_all(sim, cfg, run_dir, log)
    return None


"""Pilot: can a PPO attacker learn to evade a co-evolved defender at all? (Milestone 4 follow-up)

In both full co-evolution runs the attackers never lowered their detection score. This pilot retrains *one*
attacker of the finished run against the defender it failed to evade, under a few candidate settings (arms), and
compares each result with the policy it started from on paired, unseen market seeds.

**Success rule, fixed before the run** (``pilot_verdict``). An arm shows evasion iff

1. its mean detector score is at least ``min_score_drop`` below the parent's,
2. the 95% paired-bootstrap interval of the score difference (arm minus parent) lies below 0, and
3. its mean P&L is positive. An attacker that simply stops trading has not learned to evade.

One training seed per arm: a success justifies a full rerun, it is not a result in itself.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.attackers.rl_env import AttackerEnvConfig, LOBAttackerEnv
from src.defender.streaming import DetectorSpec, StreamingGNNDetector
from src.simulator.config import SimulationConfig
from src.training.coevolution import CoevolutionConfig, load_base_defender, parallel
from src.training.ppo_attacker import ArmConfig, PPOConfig, load_learning_curves, train_policy
from src.utils.io import save_json


@dataclass
class PilotArm:
    """One candidate training setting: the base PPO config with overrides."""

    name: str
    observe_detector_score: bool = False
    ppo: dict[str, Any] = field(default_factory=dict)


@dataclass
class PilotConfig:
    run_name: str = "pilot_evasion"
    output_dir: str = "results/coevolution"
    workers: int = 2
    parent_policy: str = "results/coevolution/default/policies/gen1_a0_seed1010.zip"
    defender: str = "results/coevolution/default/defenders/coevo_g1.pt"
    # Already trained policies to evaluate next to the arms: name -> path.
    reference_policies: dict[str, str] = field(default_factory=dict)
    train_seed: int = 1020
    eval_seeds: list[int] = field(default_factory=lambda: list(range(119_000, 119_008)))
    min_score_drop: float = 0.10
    n_boot: int = 2_000
    arms: list[PilotArm] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.arms = [a if isinstance(a, PilotArm) else PilotArm(**a) for a in self.arms]
        names = [a.name for a in self.arms] + list(self.reference_policies) + ["parent"]
        if len(set(names)) != len(names):
            raise ValueError("arm and reference names must be unique ('parent' is reserved)")

    @property
    def run_path(self) -> Path:
        return Path(self.output_dir) / self.run_name


def evaluate_policy(name: str, path: str, seed: int, env_cfg: AttackerEnvConfig, sim: SimulationConfig,
                    detector: DetectorSpec) -> dict:
    """One episode of a policy with sampled actions (as in training) on one market seed."""
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    env = LOBAttackerEnv(env_cfg, sim, detector=StreamingGNNDetector(detector))
    model = PPO.load(path, device="cpu")
    obs, _ = env.reset(options={"market_seed": seed})
    torch.manual_seed(seed)
    total, done, info = 0.0, False, {}
    while not done:
        action, _ = model.predict(obs, deterministic=False)
        obs, reward, done, _, info = env.step(action)
        total += reward
    return {"policy": name, "seed": seed, "return": total, "pnl_cents": info["pnl_cents"],
            "detector_score": info["detector_score"], "detector_risk": info["detector_risk"],
            **{k: info[k] for k in ("orders", "cancels", "fills")}}


def paired_difference(frame: pd.DataFrame, policy: str, column: str, n_boot: int, seed: int = 0,
                      baseline: str = "parent") -> tuple[float, float, float]:
    """Mean of ``policy - baseline`` over shared market seeds, with a 95% bootstrap interval."""
    wide = frame.pivot(index="seed", columns="policy", values=column)
    diff = (wide[policy] - wide[baseline]).to_numpy()
    if np.isnan(diff).any():
        raise ValueError(f"{policy} and {baseline} were not evaluated on the same seeds")
    idx = np.random.default_rng(seed).integers(len(diff), size=(n_boot, len(diff)))
    lo, hi = np.quantile(diff[idx].mean(axis=1), [0.025, 0.975])
    return float(diff.mean()), float(lo), float(hi)


def pilot_verdict(frame: pd.DataFrame, policies: list[str], min_score_drop: float, n_boot: int) -> pd.DataFrame:
    """Apply the success rule of the module docstring to each policy."""
    rows = []
    for p in policies:
        diff, lo, hi = paired_difference(frame, p, "detector_score", n_boot)
        ret, ret_lo, ret_hi = paired_difference(frame, p, "return", n_boot)
        pnl = float(frame.loc[frame["policy"] == p, "pnl_cents"].mean())
        rows.append({"policy": p, "score_diff": diff, "score_lo": lo, "score_hi": hi, "return_diff": ret,
                     "return_lo": ret_lo, "return_hi": ret_hi, "pnl_cents": pnl,
                     "evades": bool(diff <= -min_score_drop and hi < 0 and pnl > 0)})
    return pd.DataFrame(rows)


def training_trend(curves: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
    """Mean of the training metrics per arm and equal-count stretch of training."""
    curves = curves.sort_values(["arm", "wall_s"])
    order = curves.groupby("arm").cumcount() * bins // curves.groupby("arm")["wall_s"].transform("size")
    cols = ["detector_score", "detector_risk", "pnl_cents", "return", "fills", "cancels"]
    return curves.assign(stretch=order + 1).groupby(["arm", "stretch"])[cols].mean().reset_index()


def _table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([head, *body])


def run_pilot(pilot: PilotConfig, sim: SimulationConfig, coevo: CoevolutionConfig, log=print) -> pd.DataFrame:
    """Train the arms (resumes from saved policies), evaluate every policy on the same seeds, write the report."""
    overlap = set(pilot.eval_seeds) & set(coevo.env.market_seeds)
    if overlap:
        raise ValueError(f"evaluation seeds were used in training: {sorted(overlap)}")
    run, pol_dir = pilot.run_path, pilot.run_path / "policies"
    run.mkdir(parents=True, exist_ok=True)
    detector = load_base_defender(coevo.base_defender_run, 1).detector_spec(
        pilot.defender, sim.rules.tick_size, coevo.penalty, coevo.penalty_logit_range)

    envs = {a.name: dataclasses.replace(coevo.env, observe_detector_score=a.observe_detector_score) for a in pilot.arms}
    paths = {a.name: pol_dir / f"{a.name}_seed{pilot.train_seed}.zip" for a in pilot.arms}
    ppos: dict[str, PPOConfig] = {a.name: dataclasses.replace(coevo.ppo, **a.ppo) for a in pilot.arms}
    jobs = [(ArmConfig(n, True), pilot.train_seed, envs[n], ppos[n], sim, pol_dir, pilot.parent_policy, detector)
            for n in paths if not paths[n].exists()]
    if jobs:
        log(f"[pilot] training {len(jobs)} arm(s) against {Path(pilot.defender).name}")
        for out in parallel(train_policy, jobs, pilot.workers):
            log(f"  {out['arm']}: {out['wall_s']:.0f}s")

    plain = dataclasses.replace(coevo.env, record_events=True)
    policies = {"parent": (pilot.parent_policy, plain)}
    policies |= {n: (p, plain) for n, p in pilot.reference_policies.items()}
    policies |= {n: (str(p), dataclasses.replace(envs[n], record_events=True)) for n, p in paths.items()}
    log(f"[pilot] evaluating {len(policies)} policies on {len(pilot.eval_seeds)} unseen markets")
    rows = parallel(evaluate_policy, [(n, p, s, env, sim, detector) for n, (p, env) in policies.items()
                                      for s in pilot.eval_seeds], pilot.workers, log, "episodes")
    frame = pd.DataFrame(rows)
    verdict = pilot_verdict(frame, [n for n in policies if n != "parent"], pilot.min_score_drop, pilot.n_boot)
    trend = training_trend(load_learning_curves(pol_dir))
    means = frame.drop(columns="seed").groupby("policy", sort=False).mean().reset_index()
    frame.to_csv(run / "eval_episodes.csv", index=False)
    verdict.to_csv(run / "verdict.csv", index=False)
    trend.to_csv(run / "training_trend.csv", index=False)
    save_json(dataclasses.asdict(pilot), run / "pilot_config.json")
    (run / "report.md").write_text("\n\n".join([
        "# Evasion pilot",
        f"Parent `{pilot.parent_policy}`, defender `{pilot.defender}`, one training seed per arm, "
        f"{len(pilot.eval_seeds)} paired unseen markets. Success rule (fixed before the run): score at least "
        f"{pilot.min_score_drop} below the parent, 95% paired interval below 0, mean P&L above 0.",
        "## Verdict (differences are policy minus parent)", _table(verdict),
        "## Mean evaluation metrics", _table(means),
        "## Training trend (equal-count stretches of training)", _table(trend),
    ]) + "\n", encoding="utf-8")
    return verdict

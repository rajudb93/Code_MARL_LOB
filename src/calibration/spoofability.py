"""Spoofability positive control: can displayed-but-cancelled liquidity move the market?

For each seed, two runs share the same background market and fundamental path
(common random numbers):

- *spoof*: a ``ScriptedSpoofer`` rests bait on the opposite side for
  ``lead_s`` seconds before each genuine trade, then cancels it;
- *control*: identical genuine trades with no bait.

The effect is the paired difference in execution edge (cents per share versus
the mid price when the bait was placed). A positive effect means the market
rewards spoofing, which H1 needs: a profit-maximising attacker can only
rediscover spoofing if spoofing can pay. The check passes when the mean paired
effect is positive and positive in at least ``min_positive_fraction`` of seeds.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np

from src.attackers.scripted import ScriptedSpoofer, SpooferConfig
from src.simulator.config import SimulationConfig
from src.simulator.market import Market


@dataclass
class SpoofabilityConfig:
    enabled: bool = True
    duration_s: float = 7_200.0
    min_positive_fraction: float = 0.8
    spoofer: SpooferConfig = field(default_factory=SpooferConfig)


@dataclass
class SpoofRun:
    seed: int
    use_bait: bool
    execution_edge: float
    pnl: float
    num_executions: int
    bait_placed: int
    bait_filled: int


def run_spoof_arm(sim_cfg: SimulationConfig, cfg: SpoofabilityConfig, seed: int, use_bait: bool) -> SpoofRun:
    sim = dataclasses.replace(sim_cfg, seed=seed, duration_s=cfg.duration_s, record_events=False)
    market = Market(sim)
    spoofer = ScriptedSpoofer(
        "spoofer", market.new_rng(), market.exchange, dataclasses.replace(cfg.spoofer, use_bait=use_bait)
    )
    market.add_agent(spoofer)
    market.kernel.run()
    mid = market.exchange.reference_price()
    return SpoofRun(
        seed=seed,
        use_bait=use_bait,
        execution_edge=spoofer.execution_edge(),
        pnl=spoofer.pnl(mid),
        num_executions=len(spoofer.executions),
        bait_placed=spoofer.bait_placed,
        bait_filled=spoofer.bait_filled,
    )


def summarise(runs: list[SpoofRun], cfg: SpoofabilityConfig) -> dict:
    by_seed: dict[int, dict[bool, SpoofRun]] = {}
    for r in runs:
        by_seed.setdefault(r.seed, {})[r.use_bait] = r
    rows = []
    for seed in sorted(by_seed):
        spoof, control = by_seed[seed][True], by_seed[seed][False]
        rows.append({
            "seed": seed,
            "edge_spoof": spoof.execution_edge,
            "edge_control": control.execution_edge,
            "effect": spoof.execution_edge - control.execution_edge,
            "pnl_spoof": spoof.pnl,
            "pnl_control": control.pnl,
            "bait_fill_rate": spoof.bait_filled / spoof.bait_placed if spoof.bait_placed else math.nan,
            "num_executions": spoof.num_executions,
        })
    effects = np.array([r["effect"] for r in rows])
    positive = float(np.mean(effects > 0))
    mean = float(effects.mean())
    sem = float(effects.std(ddof=1) / np.sqrt(len(effects))) if len(effects) > 1 else math.nan
    passed = mean > 0 and positive >= cfg.min_positive_fraction
    return {
        "passed": bool(passed),
        "criterion": (
            f"mean paired execution-edge effect > 0 and positive in >= "
            f"{cfg.min_positive_fraction:.0%} of seeds"
        ),
        "mean_effect_cents": mean,
        "sem_effect_cents": sem,
        "positive_fraction": positive,
        "per_seed": rows,
    }

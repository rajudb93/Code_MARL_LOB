"""Labelled detector episodes: the calibrated market plus injected attackers and hard negatives.

One episode is one simulation run with its own seed. On top of the calibrated
background market (unchanged, common random numbers), it adds:

- 0..``max_attackers`` manipulators drawn from ``attacker_types``, each with
  randomly drawn parameters (bait size, levels, timing...) so that no single
  size or period identifies them;
- benign *hard negatives*: extra market makers with different quoting
  parameters, large passive (institutional) traders, execution algorithms, and
  periodic traders that make exactly the spoofer's genuine trades without bait.
  Each extra market maker, large passive trader and execution algorithm re-pegs
  with ``modify`` with probability ``benign_modify_prob`` (else cancel-replace),
  so modifying orders does not identify the layering agent.

Harder validation (``subtle_attacker_prob``, ``attacker_start_*``): some attackers
draw their parameters from the low-intensity end of the *training* ranges (slow
cycles, little bait) and can start late, leaving few cycles before the last
snapshot. Nothing leaves the training ranges, so this is not the held-out regime.

Every injected agent starts at a random time in ``[inject_start_min_s,
inject_start_max_s]``, so "first seen late" is not an attacker shortcut.

The returned ``SimulationResult`` holds anonymous account ids only. Labels
(``manipulative``, ``agent_type``) come from ``result.agents`` and must be used
for targets and evaluation only.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.attackers.scripted import (
    LayeringAgent,
    LayeringConfig,
    MomentumIgnitionAgent,
    MomentumIgnitionConfig,
    ScriptedSpoofer,
    SpooferConfig,
    WashTrader,
    WashTraderConfig,
)
from src.simulator.agents.base import TradingAgent
from src.simulator.agents.institutional import (
    ExecutionAlgoAgent,
    ExecutionAlgoConfig,
    LargePassiveConfig,
    LargePassiveTrader,
    ModifyingMarketMaker,
)
from src.simulator.agents.market_maker import MarketMakerAgent
from src.simulator.config import MarketMakerConfig, SimulationConfig
from src.simulator.market import Market, SimulationResult

ATTACKER_TYPES = ("spoofer", "layering", "momentum_ignition", "wash_trader")
PARAM_REGIMES = ("train", "heldout")
# Families with a held-out parameter regime (Milestone 4, H2). Each held-out range is disjoint from the
# training range on the dimensions listed in ``HELDOUT_REGIME_DIMENSIONS``.
HELDOUT_REGIME_DIMENSIONS = {
    "spoofer": {"bait_offset_ticks": ((1, 3), (4, 6)), "period_s": ((20, 60), (8, 18)), "lead_s": ((1, 5), (0.3, 0.9))},
    "layering": {"num_layers": ((3, 6), (8, 12)), "first_offset_ticks": ((1, 2), (3, 4)), "period_s": ((30, 70), (12, 28))},
}


@dataclass
class EpisodeConfig:
    """How detector episodes are generated (all ranges inclusive)."""

    duration_s: float = 1_800.0
    attacker_types: list[str] = field(default_factory=lambda: ["spoofer", "layering"])
    max_attackers: int = 3
    zero_attacker_prob: float = 0.1
    inject_start_min_s: float = 60.0
    inject_start_max_s: float = 900.0
    hard_negatives: bool = True
    extra_market_makers: list[int] = field(default_factory=lambda: [1, 2])
    large_passive: list[int] = field(default_factory=lambda: [2, 4])
    execution_algos: list[int] = field(default_factory=lambda: [1, 3])
    periodic_traders: list[int] = field(default_factory=lambda: [0, 2])
    param_regime: str = "train"  # "heldout": attacker parameters outside the training ranges (H2)
    benign_modify_prob: float = 0.5  # per extra MM / large passive / execution algo: re-peg with modify
    subtle_attacker_prob: float = 0.0  # per attacker: low-intensity end of the training ranges (harder val)
    attacker_start_min_s: float | None = None  # attackers' start window; None = the inject window
    attacker_start_max_s: float | None = None

    def __post_init__(self) -> None:
        unknown = set(self.attacker_types) - set(ATTACKER_TYPES)
        if unknown:
            raise ValueError(f"unknown attacker types {sorted(unknown)}; choose from {ATTACKER_TYPES}")
        if self.param_regime not in PARAM_REGIMES:
            raise ValueError(f"param_regime must be one of {PARAM_REGIMES}, got {self.param_regime!r}")
        if self.param_regime == "heldout" and set(self.attacker_types) - set(HELDOUT_REGIME_DIMENSIONS):
            raise ValueError(f"a held-out regime exists only for {sorted(HELDOUT_REGIME_DIMENSIONS)}")
        if not 0 <= self.inject_start_min_s <= self.inject_start_max_s < self.duration_s:
            raise ValueError("need 0 <= inject_start_min_s <= inject_start_max_s < duration_s")
        lo, hi = self.attacker_start_window
        if not 0 <= lo <= hi < self.duration_s:
            raise ValueError("need 0 <= attacker_start_min_s <= attacker_start_max_s < duration_s")
        for name in ("benign_modify_prob", "subtle_attacker_prob"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.subtle_attacker_prob and self.param_regime != "train":
            raise ValueError("subtle attackers are a sub-range of the training regime")

    @property
    def attacker_start_window(self) -> tuple[float, float]:
        lo = self.inject_start_min_s if self.attacker_start_min_s is None else self.attacker_start_min_s
        hi = self.inject_start_max_s if self.attacker_start_max_s is None else self.attacker_start_max_s
        return lo, hi


def _loguniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def sample_heldout_attacker_config(kind: str, rng: np.random.Generator, start_s: float) -> Any:
    """Parameters from the *held-out* regime: faster cycles, deeper bait, more layers.

    Never used to build training or validation episodes. On every dimension in
    ``HELDOUT_REGIME_DIMENSIONS`` the range is disjoint from ``sample_attacker_config``'s, so a detector
    that keyed on the training parameter values (a bait exactly 1-3 ticks deep, a 20-60 s period)
    would not transfer.
    """
    if kind == "spoofer":
        return SpooferConfig(
            start_s=start_s, period_s=rng.uniform(8, 18), lead_s=rng.uniform(0.3, 0.9),
            trade_size=int(_loguniform(rng, 50, 300)), bait_levels=int(rng.integers(1, 5)),
            bait_size=int(_loguniform(rng, 100, 3_000)), bait_offset_ticks=int(rng.integers(4, 7)),
        )
    if kind == "layering":
        return LayeringConfig(
            start_s=start_s, period_s=rng.uniform(12, 28), build_s=rng.uniform(1, 4),
            hold_s=rng.uniform(0.3, 1.5), num_layers=int(rng.integers(8, 13)),
            layer_size=int(_loguniform(rng, 50, 400)), first_offset_ticks=int(rng.integers(3, 5)),
            trade_size=int(_loguniform(rng, 50, 300)),
        )
    raise ValueError(f"no held-out parameter regime for attacker type {kind!r}")


SUBTLE_TYPES = ("spoofer", "layering")


def sample_subtle_attacker_config(kind: str, rng: np.random.Generator, start_s: float) -> Any:
    """Low-intensity, intermittent spoofing or layering for harder validation.

    Slow cycles and one or two small bait levels, all inside the ranges ``sample_attacker_config`` draws
    from (none in ``HELDOUT_REGIME_DIMENSIONS``' held-out ranges), and bait in only 20-60% of the cycles
    (``bait_prob`` / ``layer_prob``); the other cycles are ordinary periodic trades. Used only for val.
    """
    if kind == "spoofer":
        return SpooferConfig(
            start_s=start_s, period_s=rng.uniform(45, 60), lead_s=rng.uniform(1, 5),
            trade_size=int(_loguniform(rng, 50, 300)), bait_levels=int(rng.integers(1, 3)),
            bait_size=int(_loguniform(rng, 200, 500)), bait_offset_ticks=int(rng.integers(2, 4)),
            bait_prob=rng.uniform(0.2, 0.6),
        )
    if kind == "layering":
        return LayeringConfig(
            start_s=start_s, period_s=rng.uniform(55, 70), build_s=rng.uniform(2, 6),
            hold_s=rng.uniform(0.5, 2), num_layers=3, layer_size=int(_loguniform(rng, 100, 250)),
            first_offset_ticks=2, trade_size=int(_loguniform(rng, 50, 300)), layer_prob=rng.uniform(0.2, 0.6),
        )
    raise ValueError(f"no subtle variant for attacker type {kind!r}")


def sample_attacker_config(kind: str, rng: np.random.Generator, start_s: float, regime: str = "train") -> Any:
    """Randomised parameters for one manipulator of type ``kind`` (``regime="heldout"``: H2 test ranges)."""
    if regime == "heldout":
        return sample_heldout_attacker_config(kind, rng, start_s)
    if kind == "spoofer":
        return SpooferConfig(
            start_s=start_s, period_s=rng.uniform(20, 60), lead_s=rng.uniform(1, 5),
            trade_size=int(_loguniform(rng, 50, 300)), bait_levels=int(rng.integers(1, 5)),
            bait_size=int(_loguniform(rng, 200, 2_000)), bait_offset_ticks=int(rng.integers(1, 4)),
        )
    if kind == "layering":
        return LayeringConfig(
            start_s=start_s, period_s=rng.uniform(30, 70), build_s=rng.uniform(2, 6),
            hold_s=rng.uniform(0.5, 2), num_layers=int(rng.integers(3, 7)),
            layer_size=int(_loguniform(rng, 100, 800)), first_offset_ticks=int(rng.integers(1, 3)),
            trade_size=int(_loguniform(rng, 50, 300)),
        )
    if kind == "momentum_ignition":
        return MomentumIgnitionConfig(
            start_s=start_s, period_s=rng.uniform(45, 90), burst_orders=int(rng.integers(3, 9)),
            burst_size=int(_loguniform(rng, 40, 200)), burst_interval_s=rng.uniform(0.2, 1.0),
            unwind_offset_ticks=int(rng.integers(0, 3)), unwind_wait_s=rng.uniform(5, 20),
        )
    if kind == "wash_trader":
        return WashTraderConfig(
            start_s=start_s, wake_mean_s=rng.uniform(10, 40), size_median=_loguniform(rng, 100, 500)
        )
    raise ValueError(f"unknown attacker type {kind!r}")


_ATTACKER_CLASSES = {
    "spoofer": ScriptedSpoofer,
    "layering": LayeringAgent,
    "momentum_ignition": MomentumIgnitionAgent,
    "wash_trader": WashTrader,
}


def _hard_negatives(cfg: EpisodeConfig, rng: np.random.Generator) -> list[tuple[str, type, Any]]:
    def count(bounds: list[int]) -> int:
        return int(rng.integers(bounds[0], bounds[1] + 1))

    def start() -> float:
        return float(rng.uniform(cfg.inject_start_min_s, cfg.inject_start_max_s))

    def modifies() -> bool:
        return bool(rng.random() < cfg.benign_modify_prob)

    out: list[tuple[str, type, Any]] = []
    for i in range(count(cfg.extra_market_makers)):
        mm = MarketMakerConfig(
            wake_mean_s=rng.uniform(0.5, 3.0), num_levels=int(rng.integers(2, 6)),
            level_size=int(_loguniform(rng, 10, 60)), base_half_spread_ticks=rng.uniform(1.0, 2.0),
            inventory_skew_ticks=rng.uniform(2, 4), imbalance_skew_ticks=rng.uniform(0, 1),
        )
        out.append((f"mm_extra_{i}", ModifyingMarketMaker if modifies() else MarketMakerAgent, mm))
    for i in range(count(cfg.large_passive)):
        lp = LargePassiveConfig(
            start_s=start(), wake_mean_s=rng.uniform(5, 30), size_median=_loguniform(rng, 800, 3_000),
            lifetime_median_s=rng.uniform(30, 180), repeg_with_modify=modifies(),
        )
        out.append((f"large_passive_{i}", LargePassiveTrader, lp))
    for i in range(count(cfg.execution_algos)):
        ea = ExecutionAlgoConfig(
            start_s=start(), parent_size_median=_loguniform(rng, 3_000, 15_000),
            child_interval_s=rng.uniform(2, 8), child_size_median=_loguniform(rng, 50, 200),
            repeg_with_modify=modifies(),
        )
        out.append((f"exec_algo_{i}", ExecutionAlgoAgent, ea))
    for i in range(count(cfg.periodic_traders)):
        sp = dataclasses.replace(sample_attacker_config("spoofer", rng, start()), use_bait=False)
        out.append((f"periodic_{i}", ScriptedSpoofer, sp))
    return out


def plan_episode(seed: int, cfg: EpisodeConfig) -> list[tuple[str, type, Any]]:
    """The injected agents of an episode: (name, class, config). Deterministic in ``seed``."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5EED]))
    plan: list[tuple[str, type, Any]] = []
    if cfg.attacker_types and cfg.max_attackers > 0 and rng.random() >= cfg.zero_attacker_prob:
        lo, hi = cfg.attacker_start_window
        for i in range(int(rng.integers(1, cfg.max_attackers + 1))):
            kind = cfg.attacker_types[int(rng.integers(len(cfg.attacker_types)))]
            start = float(rng.uniform(lo, hi))
            if cfg.subtle_attacker_prob and kind in SUBTLE_TYPES and rng.random() < cfg.subtle_attacker_prob:
                agent_cfg = sample_subtle_attacker_config(kind, rng, start)
            else:
                agent_cfg = sample_attacker_config(kind, rng, start, cfg.param_regime)
            plan.append((f"{kind}_{i}", _ATTACKER_CLASSES[kind], agent_cfg))
    if cfg.hard_negatives:
        plan.extend(_hard_negatives(cfg, rng))
    return plan


def build_episode_market(seed: int, cfg: EpisodeConfig, sim: SimulationConfig | None = None) -> Market:
    sim = dataclasses.replace(sim or SimulationConfig(), seed=seed, duration_s=cfg.duration_s, record_events=True)
    market = Market(sim)
    for name, cls, agent_cfg in plan_episode(seed, cfg):
        agent: TradingAgent = cls(name, market.new_rng(), market.exchange, agent_cfg)
        market.add_agent(agent)
    return market


def run_episode(seed: int, cfg: EpisodeConfig, sim: SimulationConfig | None = None) -> SimulationResult:
    return build_episode_market(seed, cfg, sim).run()

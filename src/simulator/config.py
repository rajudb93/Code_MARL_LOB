"""Typed simulation configuration loaded from YAML.

The defaults are the calibrated Milestone 1 market (configs/calibration.yaml
mirrors them), so ``SimulationConfig()`` is the validated background market.

Units: prices and fees in cents, times in seconds (converted to ns internally),
sizes in shares.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, TypeVar

from src.simulator.market_rules import MarketRules

T = TypeVar("T")


@dataclass
class OracleConfig:
    r_bar: float = 10_000.0
    kappa: float = 1e-4
    sigma: float = 1.0
    jump_rate: float = 0.002
    jump_sigma: float = 5.0
    hawkes_alpha: float = 0.0057
    hawkes_beta: float = 0.006
    subordinated_diffusion: bool = True
    grid_s: float = 0.1


@dataclass
class NoiseAgentConfig:
    count: int = 200
    wake_mean_s: float = 20.0
    market_order_prob: float = 0.2
    inside_spread_prob: float = 0.1
    limit_offset_mean_ticks: float = 3.0
    size_median: float = 50.0
    size_sigma: float = 0.8
    max_size: int = 5_000
    order_lifetime_s: float = 60.0
    attention_beta: float = 1.0


@dataclass
class ValueAgentConfig:
    count: int = 150
    wake_mean_s: float = 8.0
    obs_noise_sigma: float = 3.0
    margin_ticks: int = 1
    aggression_prob: float = 0.5
    max_edge_ticks: int = 5
    size_median: float = 100.0
    size_sigma: float = 0.6
    max_size: int = 5_000
    max_inventory: int = 5_000
    attention_beta: float = 2.0


@dataclass
class MomentumAgentConfig:
    count: int = 10
    wake_mean_s: float = 15.0
    short_window: int = 5
    long_window: int = 20
    threshold: float = 3e-4
    market_order_prob: float = 0.5
    size_median: float = 50.0
    size_sigma: float = 0.6
    max_size: int = 5_000
    max_signal_multiple: float = 3.0
    max_inventory: int = 1_000
    attention_beta: float = 1.0


@dataclass
class MarketMakerConfig:
    count: int = 1
    wake_mean_s: float = 1.0
    num_levels: int = 3
    level_spacing_ticks: int = 1
    base_half_spread_ticks: float = 1.0
    level_size: int = 20
    max_inventory: int = 10_000
    inventory_skew_ticks: float = 3.0
    vol_spread_sensitivity: float = 1.0
    vol_size_sensitivity: float = 0.5
    max_spread_multiple: float = 5.0
    imbalance_levels: int = 5
    imbalance_skew_ticks: float = 1.0


@dataclass
class ImbalanceAgentConfig:
    count: int = 20
    wake_mean_s: float = 15.0
    levels: int = 5
    threshold: float = 0.3
    market_order_prob: float = 0.5
    size_median: float = 50.0
    size_sigma: float = 0.6
    max_size: int = 5_000
    max_signal_multiple: float = 2.0
    max_inventory: int = 1_000
    attention_beta: float = 1.0


@dataclass
class SimulationConfig:
    seed: int = 0
    duration_s: float = 23_400.0
    warmup_s: float = 600.0
    sample_interval_s: float = 1.0
    record_events: bool = True
    vol_tau_short_s: float = 30.0
    vol_tau_long_s: float = 900.0
    rules: MarketRules = field(default_factory=MarketRules)
    oracle: OracleConfig = field(default_factory=OracleConfig)
    noise: NoiseAgentConfig = field(default_factory=NoiseAgentConfig)
    value: ValueAgentConfig = field(default_factory=ValueAgentConfig)
    momentum: MomentumAgentConfig = field(default_factory=MomentumAgentConfig)
    market_maker: MarketMakerConfig = field(default_factory=MarketMakerConfig)
    imbalance: ImbalanceAgentConfig = field(default_factory=ImbalanceAgentConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimulationConfig:
        return from_dict(cls, data)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def from_dict(cls: type[T], data: dict[str, Any] | None) -> T:
    """Build a (possibly nested) dataclass from a dict, rejecting unknown keys."""
    data = data or {}
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise KeyError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        default = fields[name].default_factory if fields[name].default_factory is not dataclasses.MISSING else None
        sub_cls = type(default()) if default is not None else None
        if sub_cls is not None and dataclasses.is_dataclass(sub_cls) and isinstance(value, dict):
            kwargs[name] = from_dict(sub_cls, value)
        else:
            kwargs[name] = value
    return cls(**kwargs)

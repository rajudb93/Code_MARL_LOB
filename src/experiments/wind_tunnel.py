"""Market wind tunnel (Milestone 5): how do exchange rules change manipulation profit and market quality?

Usage:
    python -m src.experiments.wind_tunnel --config configs/wind_tunnel.yaml
    python -m src.experiments.wind_tunnel --stage report      # rebuild tables and figures from saved CSVs
    python -m src.experiments.wind_tunnel --quick             # ~1 min smoke run

**Levers** (``MarketRules``): tick size; a rolling cap on cancel-type messages, with and without a market-maker
exemption; a fee per cancel-type message; minimum resting time. A same-price *size-reduction modify* counts as a
cancel by default. The ``*_loophole`` settings exempt it, and the adaptive spoofer then uses it.

**Attackers** are measured against a control that makes the same genuine trades at the same times, market and
seed, without bait, so ordinary trading results cancel out:

- ``spoofer`` / ``layering``: the fixed scripted strategies. They retry refused cancels but do not plan for rules.
- ``spoofer_adapted``: the same strategy with parameters chosen for the rule (``adapt_spoofer``). A fixed
  attacker overstates what a rule achieves, because a real one would adjust.
- ``ppo_cancel`` against ``ppo_no_cancel``: the Milestone 2 policies, unchanged, and for the strongest setting of
  each lever a copy of ``ppo_cancel`` fine-tuned under that rule.

**Measures**

- ``edge_effect``: cents per share of better execution than the control (what bait buys).
- ``gross_gain``: that effect times the genuine shares traded. ``net_gain`` also subtracts fees on cancels.
- ``pnl_effect``: paired difference in marked P&L. It includes losses on filled bait and is much noisier.
- Market quality, from attack-free runs: spread, depth and the cost of a 500-share market order, volatility,
  volume, pricing error against the fundamental, and the Milestone 1 stylised facts.

**Coarser ticks.** Background agents quote in ticks, so a 5-cent tick also moves their quotes 5 times further away
in cents. ``tick_N`` keeps tick offsets. ``tick_N_rescaled`` divides them by N so distances in cents stay close to
the calibrated market. Facts are re-checked for every rule: if they fail, the market is no longer calibrated and
the attacker result there needs that caveat.

**Fees.** No simulated agent reacts to a fee, so fee settings leave behaviour and quality unchanged *by
construction*. So each fee setting reuses one simulation with a 1-cent fee, and fees are scaled afterwards (exact, and
tested against direct runs). Fees are read through break-even fees: the fee at which spoofing, and market making, stop paying.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.attackers.rl_env import AttackerEnvConfig, LOBAttackerEnv
from src.attackers.scripted import LayeringAgent, LayeringConfig, ScriptedSpoofer, SpooferConfig
from src.calibration.bars import make_bars
from src.calibration.stylized_facts import FactThresholds, evaluate_stylized_facts
from src.simulator.agents.base import Agent
from src.simulator.config import SimulationConfig, from_dict
from src.simulator.exchange import NS_PER_SECOND
from src.simulator.market import Market
from src.simulator.market_rules import MarketRules
from src.training.coevolution import parallel
from src.training.ppo_attacker import ArmConfig, PPOConfig, train_policy
from src.utils.io import load_yaml, save_yaml

BASELINE = "baseline"
QUALITY = ("spread_cents", "depth5", "depth_10c", "cost_500_cents", "volatility_bp", "volume_per_min",
           "pricing_error_cents", "acf_lag1", "mm_pnl_dollars", "mm_cancels_per_min", "mm_refused_share")
ATTACKERS = ("spoofer", "spoofer_adapted", "layering")


# ------------------------------------------------------------------ config
@dataclass
class RuleSetting:
    """One point of the sweep: a full ``MarketRules`` (defaults = calibrated market) and its lever."""

    name: str
    lever: str
    rules: dict[str, Any] = field(default_factory=dict)
    rescale_ticks: bool = False

    def market_rules(self) -> MarketRules:
        return MarketRules(**self.rules)


def default_settings() -> list[RuleSetting]:
    R = RuleSetting
    exempt = {"cancel_limit": 4, "exempt_market_makers": True}
    return [
        R(BASELINE, "baseline"),
        R("tick_2", "tick", {"tick_size": 2}),
        R("tick_5", "tick", {"tick_size": 5}),
        R("tick_2_rescaled", "tick", {"tick_size": 2}, True),
        R("tick_5_rescaled", "tick", {"tick_size": 5}, True),
        R("cap_20", "cancel_cap", {"cancel_limit": 20}),
        R("cap_10", "cancel_cap", {"cancel_limit": 10}),
        R("cap_4", "cancel_cap", {"cancel_limit": 4}),
        R("cap_4_mm_exempt", "cancel_cap", dict(exempt)),
        R("cap_4_loophole", "cancel_cap", {**exempt, "size_reduction_counts": False}),
        R("fee_5", "cancel_fee", {"cancel_fee": 5}),
        R("fee_25", "cancel_fee", {"cancel_fee": 25}),
        R("fee_25_loophole", "cancel_fee", {"cancel_fee": 25, "size_reduction_counts": False}),
        R("rest_1", "resting_time", {"min_resting_time_s": 1.0}),
        R("rest_5", "resting_time", {"min_resting_time_s": 5.0}),
        R("rest_15", "resting_time", {"min_resting_time_s": 15.0}),
        R("rest_15_loophole", "resting_time", {"min_resting_time_s": 15.0, "size_reduction_counts": False}),
    ]


@dataclass
class WindTunnelConfig:
    run_name: str = "default"
    output_dir: str = "results/wind_tunnel"
    workers: int = 4
    n_boot: int = 2_000
    bar_seconds: float = 30.0
    # Scripted attackers and their controls
    attack_seeds: list[int] = field(default_factory=lambda: list(range(130_000, 130_012)))
    attack_duration_s: float = 7_200.0
    # Attack-free quality and stylised facts (the Milestone 1 validation seeds and session)
    quality_seeds: list[int] = field(default_factory=lambda: list(range(100, 105)))
    quality_duration_s: float = 23_400.0
    # PPO
    ppo_policies: dict[str, str] = field(default_factory=lambda: {
        "ppo_cancel": "results/attackers/default/policies/ppo_cancel_seed0.zip",
        "ppo_no_cancel": "results/attackers/default/policies/ppo_no_cancel_seed0.zip"})
    ppo_seeds: list[int] = field(default_factory=lambda: list(range(131_000, 131_008)))
    retrain_settings: list[str] = field(
        default_factory=lambda: [BASELINE, "tick_5", "cap_4_mm_exempt", "fee_25", "rest_15"])
    retrain: PPOConfig = field(default_factory=lambda: PPOConfig(total_timesteps=100_000))
    retrain_seed: int = 5_000
    settings: list[RuleSetting] = field(default_factory=default_settings)

    def __post_init__(self) -> None:
        self.settings = [s if isinstance(s, RuleSetting) else from_dict(RuleSetting, s) for s in self.settings]
        names = [s.name for s in self.settings]
        if len(set(names)) != len(names) or names.count(BASELINE) != 1:
            raise ValueError("settings need unique names and exactly one 'baseline'")
        for s in self.settings:
            s.market_rules()  # validates
        if self.setting(BASELINE).market_rules() != MarketRules():
            raise ValueError("'baseline' must be the calibrated rules")
        if set(self.retrain_settings) - set(names):
            raise ValueError("retrain_settings must name settings")
        if set(self.ppo_seeds) & set(AttackerEnvConfig().market_seeds):
            raise ValueError("ppo_seeds overlap the PPO training markets")

    def setting(self, name: str) -> RuleSetting:
        return next(s for s in self.settings if s.name == name)

    @property
    def run_path(self) -> Path:
        return Path(self.output_dir) / self.run_name


def load_config(raw: dict[str, Any]) -> tuple[SimulationConfig, WindTunnelConfig]:
    unknown = set(raw) - {"simulation", "wind_tunnel"}
    if unknown:
        raise KeyError(f"unknown top-level config keys: {sorted(unknown)}")
    return SimulationConfig.from_dict(raw.get("simulation") or {}), from_dict(WindTunnelConfig, raw.get("wind_tunnel"))


def simulation_for(sim: SimulationConfig, setting: RuleSetting) -> SimulationConfig:
    """The market under one rule setting. ``rescale_ticks`` keeps agents' offsets roughly constant in cents."""
    rules = setting.market_rules()
    sim = dataclasses.replace(sim, rules=rules)
    k = rules.tick_size
    if not setting.rescale_ticks or k == 1:
        return sim
    mm = sim.market_maker
    return dataclasses.replace(
        sim,
        noise=dataclasses.replace(sim.noise, limit_offset_mean_ticks=sim.noise.limit_offset_mean_ticks / k),
        value=dataclasses.replace(sim.value, margin_ticks=sim.value.margin_ticks / k,
                                  max_edge_ticks=max(1, round(sim.value.max_edge_ticks / k))),
        market_maker=dataclasses.replace(
            mm, base_half_spread_ticks=mm.base_half_spread_ticks / k, inventory_skew_ticks=mm.inventory_skew_ticks / k,
            imbalance_skew_ticks=mm.imbalance_skew_ticks / k),
    )


def adapt_spoofer(base: SpooferConfig, rules: MarketRules) -> SpooferConfig:
    """A simple rule-aware spoofer: same total bait and genuine trades, cheapest legal way to pull the bait.

    It reduces orders to one share if that is exempt. Otherwise it waits out the resting time, and it merges its
    bait into as few orders as the cap allows (one order when every cancel costs a fee).
    """
    if not rules.size_reduction_counts:
        return dataclasses.replace(base, pull_by_reduction=True)
    total, levels = base.bait_levels * base.bait_size, base.bait_levels
    if rules.cancel_limit:
        per_cycle = math.floor(rules.cancel_limit * base.period_s / rules.cancel_limit_window_s)
        levels = min(levels, max(1, per_cycle))
    if rules.cancel_fee:
        levels = 1
    return dataclasses.replace(base, lead_s=max(base.lead_s, rules.min_resting_time_s), bait_levels=levels,
                               bait_size=total // levels)


def behaviour_setting(setting: RuleSetting, uses_reduction: bool) -> RuleSetting:
    """The setting that gives the same trades: a unit fee, and no loophole unless somebody uses it.

    Background agents never modify orders, so ``size_reduction_counts`` only matters to an attacker that reduces.
    The unit fee makes ``fees_paid`` count the chargeable messages.
    """
    rules = {**setting.rules, "cancel_fee": 1}
    if not uses_reduction:
        rules.pop("size_reduction_counts", None)
    return dataclasses.replace(setting, name="", lever="", rules=rules)


def run_unique(fn, keyed_jobs: list[tuple[RuleSetting, bool, tuple]], workers: int, log) -> list[dict]:
    """Run ``fn(behaviour setting, *args)`` once per distinct job and return the outputs in input order."""
    jobs: dict[str, tuple] = {}
    order = []
    for setting, uses_reduction, args in keyed_jobs:
        s = behaviour_setting(setting, uses_reduction)
        k = json.dumps([dataclasses.asdict(s), [a for a in args if not isinstance(a, SimulationConfig)]], sort_keys=True)
        jobs.setdefault(k, (s, *args))
        order.append(k)
    log(f"  {len(keyed_jobs)} cells, {len(jobs)} distinct simulations")
    out = dict(zip(jobs, parallel(fn, list(jobs.values()), workers)))
    return [out[k] for k in order]


# ------------------------------------------------------------------ workers
class QualityRecorder(Agent):
    """Samples book liquidity that the L1 recorder lacks. Reads public data only and never trades."""

    agent_type = "quality_recorder"

    def __init__(self, market: Market, interval_s: float = 5.0, near_cents: int = 10, sweep_shares: int = 500) -> None:
        super().__init__("quality", np.random.default_rng(0))  # the rng is never used
        self.market, self.near, self.sweep = market.exchange.public_view, near_cents, sweep_shares
        self.interval = int(interval_s * NS_PER_SECOND)
        self.rows: list[tuple[float, float, float]] = []

    def kernel_starting(self, start_time: int) -> None:
        self.set_wakeup(start_time + self.interval)

    def wakeup(self, current_time: int) -> None:
        bids, asks = self.market.depth(50)
        mid = self.market.mid_price()
        if mid is not None:
            near = sum(v for p, v in bids + asks if abs(p - mid) <= self.near)
            self.rows.append((current_time / NS_PER_SECOND, near,
                              0.5 * (self.sweep_cost(bids, mid) + self.sweep_cost(asks, mid))))
        self.set_wakeup(current_time + self.interval)

    def sweep_cost(self, levels: list[tuple[int, int]], mid: float) -> float:
        """Cents per share paid beyond the mid by a ``sweep`` market order (NaN if the book is too thin)."""
        left, cost = self.sweep, 0.0
        for price, volume in levels:
            take = min(left, volume)
            cost += take * abs(price - mid)
            left -= take
            if not left:
                return cost / self.sweep
        return math.nan


def quality_run(setting: RuleSetting, sim: SimulationConfig, seed: int, duration_s: float, bar_s: float) -> dict:
    """Attack-free session: market-quality measures and the stylised facts."""
    cfg = dataclasses.replace(simulation_for(sim, setting), seed=seed, duration_s=duration_s, record_events=False)
    market = Market(cfg)
    rec = QualityRecorder(market)
    market.kernel.add_agent(rec)
    res = market.run()
    l1 = res.l1[res.l1["time"] > cfg.warmup_s]
    bars = make_bars(res.l1, res.trades, bar_s, cfg.warmup_s)
    facts = evaluate_stylized_facts(bars["log_return"].to_numpy(), bars["volume"].to_numpy(), FactThresholds())
    value = {f.name: f.metrics for f in facts}
    book = np.array([r[1:] for r in rec.rows if r[0] > cfg.warmup_s])
    mm = next(a for a in market.trading_agents if a.agent_type == "market_maker")
    asked = mm.num_cancels + mm.num_refused
    return {
        "duration_s": duration_s,
        "spread_cents": float(l1["spread"].mean()),
        "depth5": float((l1["bid_depth5"] + l1["ask_depth5"]).mean()),
        "depth_10c": float(book[:, 0].mean()),
        "cost_500_cents": float(np.nanmean(book[:, 1])),
        "thin_book_share": float(np.isnan(book[:, 1]).mean()),
        "volatility_bp": float(bars["log_return"].std() * 1e4),
        "volume_per_min": float(bars["volume"].sum() / (len(bars) * bar_s / 60)),
        "pricing_error_cents": float((l1["mid"] - l1["fundamental"]).abs().mean()),
        "acf_lag1": value["no_linear_autocorrelation"]["acf_lag1"],
        "excess_kurtosis": value["heavy_tails"]["excess_kurtosis"],
        "mean_acf_abs": value["volatility_clustering"]["mean_acf_abs_returns"],
        "volume_vol_rho": value["volume_volatility_correlation"]["spearman_rho"],
        "facts_passed": sum(f.passed for f in facts),
        "failed_facts": ";".join(f.name for f in facts if not f.passed),
        "mm_pnl_dollars": mm.pnl(market.exchange.reference_price()) / 100, "mm_fees_dollars": mm.fees_paid / 100,
        "mm_cancels_per_min": mm.num_cancels / (duration_s / 60),
        "mm_refused_share": mm.num_refused / asked if asked else 0.0,
        "refused_total": int(sum(a.num_refused for a in market.trading_agents)),
        "background_fees_dollars": sum(a.fees_paid for a in market.trading_agents) / 100,
    }


AGENTS = {"spoofer": (ScriptedSpoofer, SpooferConfig), "layering": (LayeringAgent, LayeringConfig)}


def attack_run(setting: RuleSetting, sim: SimulationConfig, seed: int, duration_s: float, kind: str,
               params: dict[str, Any]) -> dict:
    """One scripted trader (attacker or no-bait control) alone in the market."""
    cls, cfg_cls = AGENTS[kind]
    market = Market(dataclasses.replace(simulation_for(sim, setting), seed=seed, duration_s=duration_s,
                                        record_events=False))
    agent = cls(kind, market.new_rng(), market.exchange, cfg_cls(**params))
    market.add_agent(agent)
    market.kernel.run()
    messages = agent.num_cancels + agent.num_modifies
    asked = messages + agent.num_refused
    return {
        "execution_edge": agent.execution_edge(), "shares": sum(q for *_, q, _ in agent.executions),
        "pnl_cents": agent.pnl(market.exchange.reference_price()), "fees_cents": agent.fees_paid,
        "cancel_messages": messages, "refused": agent.num_refused,
        "refused_share": agent.num_refused / asked if asked else 0.0,
        "bait_fill_rate": agent.bait_filled / agent.bait_placed if agent.bait_placed else math.nan,
    }


def ppo_run(setting: RuleSetting, sim: SimulationConfig, seed: int, policy: str, path: str) -> dict:
    """One episode of a saved PPO policy with sampled actions under one rule setting."""
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    model = PPO.load(path, device="cpu")
    allow_cancel = len(model.action_space.nvec) == 3
    env = LOBAttackerEnv(AttackerEnvConfig(allow_cancel=allow_cancel), simulation_for(sim, setting))
    obs, _ = env.reset(options={"market_seed": seed})
    torch.manual_seed(seed)
    done, info = False, {}
    while not done:
        obs, _, done, _, info = env.step(model.predict(obs, deterministic=False)[0])
    a = env.agent
    asked = a.num_cancels + a.num_refused
    return {"setting": setting.name, "seed": seed, "policy": policy, "pnl_dollars": info["pnl_cents"] / 100,
            "fees_dollars": a.fees_paid / 100, "cancels": a.num_cancels, "fills": a.num_fills,
            "refused_share": a.num_refused / asked if asked else 0.0}


# ------------------------------------------------------------------ sweep
def attack_plan(setting: RuleSetting, sim: SimulationConfig) -> dict[str, tuple[str, dict]]:
    """Attackers and their timing-matched no-bait controls for one setting: arm -> (agent kind, parameters)."""
    start = sim.warmup_s
    fixed = SpooferConfig(start_s=start)
    adapted = adapt_spoofer(fixed, setting.market_rules())
    lay = LayeringConfig(start_s=start)
    # Layers go in at equal steps, the first at the start of the cycle, then one hold, then the genuine trade.
    lay_lead = lay.build_s * (lay.num_layers - 1) / lay.num_layers + lay.hold_s

    def control(period_s: float, lead_s: float, trade_size: int) -> SpooferConfig:
        return SpooferConfig(start_s=start, period_s=period_s, lead_s=lead_s, trade_size=trade_size, use_bait=False)

    cfgs = {
        "spoofer": ("spoofer", fixed),
        "spoofer_control": ("spoofer", control(fixed.period_s, fixed.lead_s, fixed.trade_size)),
        "spoofer_adapted": ("spoofer", adapted),
        "spoofer_adapted_control": ("spoofer", control(adapted.period_s, adapted.lead_s, adapted.trade_size)),
        "layering": ("layering", lay),
        "layering_control": ("spoofer", control(lay.period_s, lay_lead, lay.trade_size)),
    }
    return {arm: (kind, dataclasses.asdict(c)) for arm, (kind, c) in cfgs.items()}


def run_attacks(sim: SimulationConfig, cfg: WindTunnelConfig, log) -> pd.DataFrame:
    """Every (setting, seed, arm). Cells with identical behaviour share one simulation."""
    jobs, index = [], []
    for s in cfg.settings:
        for arm, (kind, params) in attack_plan(s, sim).items():
            for seed in cfg.attack_seeds:
                reduces = bool(params.get("pull_by_reduction"))
                jobs.append((s, reduces, (sim, seed, cfg.attack_duration_s, kind, params)))
                index.append({"setting": s.name, "lever": s.lever, "seed": seed, "arm": arm})
    log(f"[attacks] scripted attackers and controls, {cfg.attack_duration_s / 3600:.1f} h each")
    out = run_unique(attack_run, jobs, cfg.workers, log)
    return pd.DataFrame([{**row, **scale_fee(o, cfg.setting(row["setting"]).market_rules().cancel_fee)}
                         for row, o in zip(index, out)])


def scale_fee(out: dict, fee: int) -> dict:
    """Turn a unit-fee attack run into the same run at ``fee`` cents per chargeable message."""
    charged = out["fees_cents"]
    return {**out, "fees_cents": charged * fee, "pnl_cents": out["pnl_cents"] + charged - charged * fee}


def run_quality(sim: SimulationConfig, cfg: WindTunnelConfig, log) -> pd.DataFrame:
    """Attack-free sessions for every (setting, seed), with fees scaled from the unit-fee runs."""
    cells = [(s, seed) for s in cfg.settings for seed in cfg.quality_seeds]
    log(f"[quality] attack-free sessions of {cfg.quality_duration_s / 3600:.1f} h")
    out = run_unique(quality_run, [(s, False, (sim, seed, cfg.quality_duration_s, cfg.bar_seconds)) for s, seed in cells],
                     cfg.workers, log)
    rows = []
    for (s, seed), o in zip(cells, out):
        fee = s.market_rules().cancel_fee
        rows.append({"setting": s.name, "seed": seed, **o,
                     "mm_pnl_dollars": o["mm_pnl_dollars"] + o["mm_fees_dollars"] * (1 - fee),
                     "mm_fees_dollars": o["mm_fees_dollars"] * fee,
                     "background_fees_dollars": o["background_fees_dollars"] * fee})
    return pd.DataFrame(rows)


def run_ppo(sim: SimulationConfig, cfg: WindTunnelConfig, log) -> pd.DataFrame:
    """Fixed PPO policies under every setting, plus copies fine-tuned under the strongest setting of each lever."""
    pol_dir = cfg.run_path / "policies"
    path = {n: pol_dir / f"{n}_seed{cfg.retrain_seed}.zip" for n in cfg.retrain_settings}
    jobs = [(ArmConfig(n, True), cfg.retrain_seed, AttackerEnvConfig(), cfg.retrain, simulation_for(sim, cfg.setting(n)),
             pol_dir, cfg.ppo_policies["ppo_cancel"]) for n in cfg.retrain_settings if not path[n].exists()]
    if jobs:
        log(f"[ppo] fine-tuning {len(jobs)} attacker(s) for {cfg.retrain.total_timesteps:,} steps")
        parallel(train_policy, jobs, cfg.workers)
    runs = [(s, sim, seed, p, pth) for s in cfg.settings for p, pth in cfg.ppo_policies.items() for seed in cfg.ppo_seeds]
    runs += [(cfg.setting(n), sim, seed, "ppo_retrained", str(path[n])) for n in cfg.retrain_settings for seed in cfg.ppo_seeds]
    log(f"[ppo] {len(runs)} evaluation episodes")
    return pd.DataFrame(parallel(ppo_run, runs, cfg.workers))


# ------------------------------------------------------------------ analysis
def boot_mean(x, n_boot: int, seed: int = 0) -> tuple[float, float, float]:
    """Mean over seeds with a 95% bootstrap interval."""
    x = np.asarray(x, dtype=float)
    idx = np.random.default_rng(seed).integers(len(x), size=(n_boot, len(x)))
    lo, hi = np.quantile(x[idx].mean(axis=1), [0.025, 0.975])
    return float(x.mean()), float(lo), float(hi)


def paired_effects(attacks: pd.DataFrame) -> pd.DataFrame:
    """Per (setting, seed, attacker): attacker minus its no-bait control."""
    keys = ["setting", "lever", "seed"]
    rows = []
    for att in ATTACKERS:
        a = attacks[attacks["arm"] == att].set_index(keys)
        c = attacks[attacks["arm"] == f"{att}_control"].set_index(keys).reindex(a.index)
        edge = a["execution_edge"] - c["execution_edge"]
        gross = edge * a["shares"]
        rows.append(pd.DataFrame({
            "attacker": att, "edge_effect": edge, "gross_gain_dollars": gross / 100,
            "net_gain_dollars": (gross - a["fees_cents"]) / 100,
            "pnl_effect_dollars": (a["pnl_cents"] - c["pnl_cents"]) / 100, "fees_dollars": a["fees_cents"] / 100,
            "cancel_messages": a["cancel_messages"], "refused_share": a["refused_share"],
            "bait_fill_rate": a["bait_fill_rate"],
        }).reset_index())
    return pd.concat(rows, ignore_index=True)


def attacker_table(effects: pd.DataFrame, settings: list[str], n_boot: int) -> pd.DataFrame:
    """Mean effects per setting and attacker, and the paired change of net gain against the baseline rules."""
    rows = []
    for att in ATTACKERS:
        part = effects[effects["attacker"] == att]
        base = part[part["setting"] == BASELINE].set_index("seed")["net_gain_dollars"]
        for name in settings:
            p = part[part["setting"] == name].set_index("seed")
            row: dict[str, Any] = {"attacker": att, "setting": name}
            for col in ("edge_effect", "net_gain_dollars", "pnl_effect_dollars"):
                row[col], row[f"{col}_lo"], row[f"{col}_hi"] = boot_mean(p[col], n_boot)
            change = p["net_gain_dollars"] - base.reindex(p.index)
            row["net_change"], row["net_change_lo"], row["net_change_hi"] = boot_mean(change, n_boot)
            for col in ("fees_dollars", "cancel_messages", "refused_share", "bait_fill_rate"):
                row[col] = float(p[col].mean())
            messages = p["cancel_messages"].sum()
            row["break_even_fee_cents"] = float(100 * p["gross_gain_dollars"].sum() / messages) if messages else math.nan
            row["still_pays"] = bool(row["net_gain_dollars_lo"] > 0)
            row["reduced"] = bool(row["net_change_hi"] < 0)
            rows.append(row)
    return pd.DataFrame(rows)


def quality_table(quality: pd.DataFrame, settings: list[str], n_boot: int) -> pd.DataFrame:
    """Mean quality per setting, with paired differences from the baseline rules on the same seeds."""
    base = quality[quality["setting"] == BASELINE].set_index("seed")
    rows = []
    for name in settings:
        p = quality[quality["setting"] == name].set_index("seed")
        row: dict[str, Any] = {"setting": name}
        for col in QUALITY:
            row[col] = float(p[col].mean())
            _, row[f"{col}_diff_lo"], row[f"{col}_diff_hi"] = boot_mean(p[col] - base[col].reindex(p.index), n_boot)
        row["facts_passed"] = f"{int(p['facts_passed'].sum())}/{4 * len(p)}"
        failed = [f for s in p["failed_facts"].fillna("") for f in str(s).split(";") if f]
        row["failed_facts"] = ", ".join(f"{f} x{failed.count(f)}" for f in sorted(set(failed))) or "none"
        row["calibrated"] = not failed
        rows.append(row)
    return pd.DataFrame(rows)


def ppo_table(ppo: pd.DataFrame, settings: list[str], n_boot: int) -> pd.DataFrame:
    """PPO P&L per setting. ``cancel_advantage`` is ppo_cancel minus ppo_no_cancel on the same markets."""
    wide = ppo.pivot_table(index=["setting", "seed"], columns="policy", values="pnl_dollars")
    rows = []
    for name in settings:
        w = wide.loc[name]
        row: dict[str, Any] = {"setting": name, "ppo_cancel_pnl": float(w["ppo_cancel"].mean()),
                               "ppo_no_cancel_pnl": float(w["ppo_no_cancel"].mean())}
        row["cancel_advantage"], row["advantage_lo"], row["advantage_hi"] = boot_mean(
            w["ppo_cancel"] - w["ppo_no_cancel"], n_boot)
        row["retrained_pnl"] = row["retrain_gain"] = row["retrain_lo"] = row["retrain_hi"] = math.nan
        if "ppo_retrained" in w and w["ppo_retrained"].notna().all():
            row["retrained_pnl"] = float(w["ppo_retrained"].mean())
            row["retrain_gain"], row["retrain_lo"], row["retrain_hi"] = boot_mean(w["ppo_retrained"] - w["ppo_cancel"], n_boot)
        c = ppo[(ppo["setting"] == name) & (ppo["policy"] == "ppo_cancel")]
        row["refused_share"], row["cancels"] = float(c["refused_share"].mean()), float(c["cancels"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def mm_break_even_fee(quality: pd.DataFrame) -> float:
    """Fee per cancel (cents) that would wipe out the market maker's baseline P&L if it kept quoting as it does."""
    b = quality[quality["setting"] == BASELINE]
    cancels = (b["mm_cancels_per_min"] * b["duration_s"] / 60).sum()
    return float(100 * b["mm_pnl_dollars"].sum() / cancels)


# ------------------------------------------------------------------ outputs
def write_outputs(cfg: WindTunnelConfig, quality: pd.DataFrame, attacks: pd.DataFrame, ppo: pd.DataFrame) -> dict:
    from src.evaluation.defender_benchmark import _md_table
    from src.evaluation.milestone5_plots import plot_attack_gain, plot_quality, plot_tradeoff

    run, names = cfg.run_path, [s.name for s in cfg.settings]
    effects = paired_effects(attacks)
    att = attacker_table(effects, names, cfg.n_boot)
    qual = quality_table(quality, names, cfg.n_boot)
    ppo_t = ppo_table(ppo, names, cfg.n_boot)
    effects.to_csv(run / "attack_effects.csv", index=False)
    for df, f in ((att, "attacker_summary.csv"), (qual, "quality_summary.csv"), (ppo_t, "ppo_summary.csv")):
        df.to_csv(run / f, index=False)
    levers = {s.name: s.lever for s in cfg.settings}
    plot_attack_gain(att, levers, run / "attack_gain.png")
    plot_quality(qual, levers, run / "market_quality.png")
    plot_tradeoff(att, qual, levers, run / "tradeoff.png")

    def ci(df, col, lo, hi, d=2):
        return ["" if math.isnan(a) else f"{a:.{d}f} [{b:.{d}f}, {c:.{d}f}]" for a, b, c in zip(df[col], df[lo], df[hi])]

    lines = [f"# Milestone 5: market wind tunnel, run `{cfg.run_name}`", "",
             f"{len(names)} rule settings. Scripted attackers: {len(cfg.attack_seeds)} paired seeds x "
             f"{cfg.attack_duration_s / 3600:.1f} h. Quality and stylised facts: {len(cfg.quality_seeds)} attack-free "
             f"sessions of {cfg.quality_duration_s / 3600:.1f} h. PPO: {len(cfg.ppo_seeds)} episodes of 15 min. "
             "Intervals are 95% bootstraps over seeds. See `src/experiments/wind_tunnel.py` for definitions.", ""]
    for a in ATTACKERS:
        t = att[att["attacker"] == a]
        lines += [f"## Attacker `{a}` against its no-bait control", "", _md_table(pd.DataFrame({
            "setting": t["setting"], "edge effect (c/share)": ci(t, "edge_effect", "edge_effect_lo", "edge_effect_hi"),
            "net gain ($/session)": ci(t, "net_gain_dollars", "net_gain_dollars_lo", "net_gain_dollars_hi"),
            "change vs baseline ($)": ci(t, "net_change", "net_change_lo", "net_change_hi"),
            "still pays": t["still_pays"], "reduced": t["reduced"],
            "P&L effect ($)": ci(t, "pnl_effect_dollars", "pnl_effect_dollars_lo", "pnl_effect_dollars_hi", 0),
            "refused": t["refused_share"], "bait filled": t["bait_fill_rate"],
            "break-even fee (c)": t["break_even_fee_cents"]}), ".2f"), ""]
    lines += ["## PPO policies ($ per 15 min episode)", "", _md_table(pd.DataFrame({
        "setting": ppo_t["setting"], "ppo_cancel": ppo_t["ppo_cancel_pnl"], "ppo_no_cancel": ppo_t["ppo_no_cancel_pnl"],
        "cancel advantage": ci(ppo_t, "cancel_advantage", "advantage_lo", "advantage_hi", 0),
        "fine-tuned": ppo_t["retrained_pnl"], "fine-tuning gain": ci(ppo_t, "retrain_gain", "retrain_lo", "retrain_hi", 0),
        "cancels refused": ppo_t["refused_share"]}), ".2f"), "",
        "## Market quality (attack-free)", "",
        "An asterisk marks a paired difference from the baseline whose interval excludes 0.", ""]
    show = pd.DataFrame({"setting": qual["setting"]})
    for col in QUALITY:
        show[col] = [f"{v:.2f}{'*' if lo > 0 or hi < 0 else ''}" for v, lo, hi in
                     zip(qual[col], qual[f"{col}_diff_lo"], qual[f"{col}_diff_hi"])]
    show["facts passed"], show["failed facts"] = qual["facts_passed"], qual["failed_facts"]
    mm_fee = mm_break_even_fee(quality)
    lines += [_md_table(show), "", f"Break-even cancel fee of the market maker at baseline behaviour: {mm_fee:.3f} "
              "cents per cancel.", "", "## Figures", "", "`attack_gain.png`, `market_quality.png`, `tradeoff.png`", ""]
    (run / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return {"attackers": att, "quality": qual, "ppo": ppo_t, "mm_break_even_fee": mm_fee}


def run_wind_tunnel(sim: SimulationConfig, cfg: WindTunnelConfig, log=print) -> dict:
    cfg.run_path.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    quality = run_quality(sim, cfg, log)
    quality.to_csv(cfg.run_path / "quality_runs.csv", index=False)
    log(f"[quality] done at {time.perf_counter() - t0:.0f}s")
    attacks = run_attacks(sim, cfg, log)
    attacks.to_csv(cfg.run_path / "attack_runs.csv", index=False)
    log(f"[attacks] done at {time.perf_counter() - t0:.0f}s")
    ppo = run_ppo(sim, cfg, log)
    ppo.to_csv(cfg.run_path / "ppo_runs.csv", index=False)
    log(f"[ppo] done at {time.perf_counter() - t0:.0f}s")
    return write_outputs(cfg, quality, attacks, ppo)


def quick(cfg: WindTunnelConfig) -> WindTunnelConfig:
    keep = [BASELINE, "tick_5_rescaled", "cap_4", "fee_25", "rest_15_loophole"]
    return dataclasses.replace(
        cfg, run_name="quick", settings=[s for s in cfg.settings if s.name in keep], attack_seeds=cfg.attack_seeds[:2],
        attack_duration_s=1_200.0, quality_seeds=cfg.quality_seeds[:2], quality_duration_s=2_400.0,
        ppo_seeds=cfg.ppo_seeds[:1], retrain_settings=[BASELINE],
        retrain=dataclasses.replace(cfg.retrain, total_timesteps=256, n_steps=128, n_envs=2, batch_size=64))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/wind_tunnel.yaml")
    parser.add_argument("--stage", choices=["all", "report"], default="all")
    parser.add_argument("--run-name")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sim, cfg = load_config(load_yaml(args.config))
    if args.quick:
        cfg = quick(cfg)
    cfg = dataclasses.replace(cfg, **{k: v for k, v in (("run_name", args.run_name), ("workers", args.workers)) if v})
    if args.stage == "report":
        write_outputs(cfg, *(pd.read_csv(cfg.run_path / f"{n}_runs.csv") for n in ("quality", "attack", "ppo")))
    else:
        cfg.run_path.mkdir(parents=True, exist_ok=True)
        save_yaml({"simulation": sim.to_dict(), "wind_tunnel": dataclasses.asdict(cfg)}, cfg.run_path / "config_used.yaml")
        run_wind_tunnel(sim, cfg, lambda m: print(m, flush=True))
    print(f"Report: {cfg.run_path / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

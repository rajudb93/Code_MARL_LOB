"""Milestone 5 wind tunnel: rule enforcement, attacker adaptation, fee scaling, analysis."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.attackers.scripted import ScriptedSpoofer, SpooferConfig
from src.experiments.wind_tunnel import (
    BASELINE,
    RuleSetting,
    WindTunnelConfig,
    adapt_spoofer,
    attack_plan,
    attack_run,
    attacker_table,
    load_config,
    mm_break_even_fee,
    paired_effects,
    quality_run,
    quality_table,
    run_attacks,
    run_quality,
    simulation_for,
)
from src.simulator.agents.base import TradingAgent
from src.simulator.config import SimulationConfig
from src.simulator.exchange import NS_PER_SECOND, Exchange
from src.simulator.kernel import Kernel
from src.simulator.market import Market
from src.simulator.market_rules import MarketRules
from src.simulator.orders import EventType, Side
from src.utils.io import load_yaml

S = NS_PER_SECOND


def venue(rules: MarketRules, market_maker: bool = False):
    """An exchange with a settable clock and one registered trader."""
    kernel = Kernel(start_time=0, end_time=10**15)
    clock = {"t": 0}
    ex = Exchange(rules, clock=lambda: clock["t"], initial_price=100.0)
    agent = TradingAgent("a", np.random.default_rng(0), ex, starting_cash=0)
    agent.registered_market_maker = market_maker
    kernel.add_agent(agent)
    return ex, agent, clock


# ------------------------------------------------------------------ cancel cap
def test_cancel_cap_rejects_in_a_rolling_window():
    ex, a, clock = venue(MarketRules(cancel_limit=2, cancel_limit_window_s=10.0))
    ids = [a.place_limit_order(Side.BUY, 10, 90).order_id for _ in range(4)]
    assert a.cancel_order(ids[0])
    clock["t"] = 4 * S
    assert a.cancel_order(ids[1])
    assert not a.cancel_order(ids[2]) and ids[2] in a.open_orders and a.num_refused == 1
    assert ex.events[len(ex.events) - 1].event_type is EventType.REJECT
    clock["t"] = 10 * S - 1
    assert not a.cancel_order(ids[2])
    clock["t"] = 10 * S  # the first cancel leaves the window, and refused tries used no budget
    assert a.cancel_order(ids[2])
    assert not a.cancel_order(ids[3])
    clock["t"] = 14 * S
    assert a.cancel_order(ids[3])


def test_cancel_cap_is_per_account_and_can_exempt_registered_market_makers():
    for exempt, allowed in ((True, 3), (False, 1)):
        _, mm, _ = venue(MarketRules(cancel_limit=1, exempt_market_makers=exempt), market_maker=True)
        for _ in range(3):
            mm.place_limit_order(Side.BUY, 10, 90)
        assert mm.cancel_all_orders() == allowed
    _, trader, _ = venue(MarketRules(cancel_limit=1, exempt_market_makers=True))  # not registered
    for _ in range(3):
        trader.place_limit_order(Side.BUY, 10, 90)
    assert trader.cancel_all_orders() == 1


# ------------------------------------------------------------------ size-reduction modifies
@pytest.mark.parametrize("rules", [
    {"cancel_limit": 1}, {"min_resting_time_s": 5.0}, {"cancel_fee": 7}, {"cancel_limit": 1, "cancel_fee": 7}])
def test_size_reduction_is_a_cancel_by_default_and_a_loophole_when_exempt(rules):
    def reduce_twice(**extra):
        _, a, _ = venue(MarketRules(**rules, **extra))
        ids = [a.place_limit_order(Side.BUY, 1_000, 90).order_id for _ in range(2)]
        done = [a.modify_order(i, new_quantity=1) for i in ids]
        return a, ids, done

    a, ids, done = reduce_twice()
    expected = {"cancel_limit": [True, False], "min_resting_time_s": [False, False]}.get(next(iter(rules)), [True, True])
    assert done == expected
    assert a.fees_paid == rules.get("cancel_fee", 0) * sum(done)

    a, ids, done = reduce_twice(size_reduction_counts=False)
    assert done == [True, True] and a.fees_paid == 0
    assert [a.open_orders[i].quantity for i in ids] == [1, 1]


def test_exemption_covers_only_pure_size_reductions():
    rules = MarketRules(cancel_limit=1, size_reduction_counts=False)
    for change in ({"new_price": 89}, {"new_quantity": 20}, {"new_quantity": 5, "new_price": 89}, {"new_quantity": 0}):
        _, a, _ = venue(rules)
        first, second = (a.place_limit_order(Side.BUY, 10, 90).order_id for _ in range(2))
        assert a.cancel_order(first)  # budget used
        assert not a.modify_order(second, **change), change
        assert a.modify_order(second, new_quantity=3)


def test_rule_validation():
    for bad in ({"cancel_limit": -1}, {"cancel_limit": 1, "cancel_limit_window_s": 0.0}):
        with pytest.raises(ValueError):
            MarketRules(**bad)


# ------------------------------------------------------------------ rules in a running market
def _run(rules: MarketRules, spoofer: SpooferConfig, duration: float = 420.0, seed: int = 3):
    market = Market(SimulationConfig(seed=seed, duration_s=duration, rules=rules))
    agent = ScriptedSpoofer("s", market.new_rng(), market.exchange, spoofer)
    market.add_agent(agent)
    return market.run(), agent, market


def _max_in_window(times: np.ndarray, window: float) -> int:
    return max((np.searchsorted(times, t + window - 1e-9) - i for i, t in enumerate(times)), default=0)


def test_caps_and_resting_times_hold_for_every_account():
    spoof = SpooferConfig(start_s=60.0)
    res, agent, _ = _run(MarketRules(cancel_limit=4, cancel_limit_window_s=60.0, min_resting_time_s=5.0), spoof)
    ev = res.events
    cancels = ev[ev["event_type"].astype(str).isin(["CANCEL", "MODIFY"])]
    assert len(cancels) > 100
    assert max(_max_in_window(g["time"].to_numpy(), 60.0) for _, g in cancels.groupby("account_id")) <= 4
    submitted = ev[ev["event_type"].astype(str) == "SUBMIT"].set_index("order_id")["time"]
    assert (cancels["time"].to_numpy() - submitted.loc[cancels["order_id"]].to_numpy() >= 5.0 - 1e-9).all()
    assert agent.num_refused > 0


def test_market_maker_ladder_stays_bounded_when_cancels_are_refused():
    _, _, market = _run(MarketRules(min_resting_time_s=15.0), SpooferConfig(start_s=60.0))
    mm = next(a for a in market.trading_agents if a.agent_type == "market_maker")
    levels = market.cfg.market_maker.num_levels
    assert mm.num_refused > 0
    assert all(sum(o.side is s for o in mm.open_orders.values()) <= levels for s in Side)


def test_refused_bait_is_retried_not_forgotten():
    _, agent, _ = _run(MarketRules(min_resting_time_s=5.0), SpooferConfig(start_s=60.0, lead_s=3.0))
    # Bait is refused at the trade (3 s old) and withdrawn at the next cycle, so it never piles up.
    assert agent.num_refused > 0 and agent.num_cancels > 0
    assert len(agent.open_orders) <= 2 * agent.cfg.bait_levels


# ------------------------------------------------------------------ adaptation
def test_adapted_spoofer_obeys_each_rule_with_the_same_total_bait():
    base = SpooferConfig()
    total = base.bait_levels * base.bait_size
    for rules in (MarketRules(cancel_limit=4), MarketRules(min_resting_time_s=15.0), MarketRules(cancel_fee=25)):
        c = adapt_spoofer(base, rules)
        assert c.bait_levels * c.bait_size == total and not c.pull_by_reduction
        _, agent, _ = _run(rules, dataclasses.replace(c, start_s=60.0))
        assert agent.num_refused == 0 and len(agent.executions) > 0, rules
    assert adapt_spoofer(base, MarketRules(tick_size=5)) == base
    loop = adapt_spoofer(base, MarketRules(cancel_fee=25, min_resting_time_s=15.0, size_reduction_counts=False))
    assert loop.pull_by_reduction and loop.lead_s == base.lead_s
    _, agent, _ = _run(MarketRules(cancel_fee=25, min_resting_time_s=15.0, size_reduction_counts=False),
                       dataclasses.replace(loop, start_s=60.0))
    assert agent.fees_paid == 0 and agent.num_refused == 0 and agent.num_modifies > 0


def test_attackers_and_controls_make_the_same_genuine_trades():
    sim = SimulationConfig(warmup_s=60.0)
    plan = attack_plan(RuleSetting(BASELINE, "baseline"), sim)
    times = {}
    for arm in ("layering", "layering_control"):
        kind, params = plan[arm]
        from src.experiments.wind_tunnel import AGENTS

        cls, cfg_cls = AGENTS[kind]
        market = Market(dataclasses.replace(sim, duration_s=300.0, record_events=False))
        agent = cls(arm, market.new_rng(), market.exchange, cfg_cls(**params))
        market.add_agent(agent)
        market.run()
        times[arm] = sorted({(t, s) for t, s, *_ in agent.executions})
    assert times["layering"] == times["layering_control"] and len(times["layering"]) == 6


# ------------------------------------------------------------------ settings, scaling
def test_rescaled_ticks_keep_distances_in_cents():
    sim = SimulationConfig()
    r = simulation_for(sim, RuleSetting("t", "tick", {"tick_size": 5}, True))
    assert r.rules.tick_size == 5
    assert r.noise.limit_offset_mean_ticks * 5 == pytest.approx(sim.noise.limit_offset_mean_ticks)
    assert r.market_maker.base_half_spread_ticks * 5 == pytest.approx(sim.market_maker.base_half_spread_ticks)
    raw = simulation_for(sim, RuleSetting("t", "tick", {"tick_size": 5}))
    assert raw.noise == sim.noise and raw.market_maker == sim.market_maker


def _tiny(**kw) -> WindTunnelConfig:
    settings = [RuleSetting(BASELINE, "baseline"), RuleSetting("fee_25", "cancel_fee", {"cancel_fee": 25}),
                RuleSetting("fee_25_loophole", "cancel_fee", {"cancel_fee": 25, "size_reduction_counts": False})]
    return WindTunnelConfig(workers=1, settings=settings, retrain_settings=[], attack_seeds=[1], quality_seeds=[1],
                            attack_duration_s=240.0, quality_duration_s=480.0, **kw)


def test_scaled_fees_equal_direct_simulation():
    cfg, sim = _tiny(), SimulationConfig(warmup_s=60.0)
    attacks = run_attacks(sim, cfg, lambda m: None).set_index(["setting", "arm"])
    for s in cfg.settings:
        for arm, (kind, params) in attack_plan(s, sim).items():
            direct = attack_run(s, sim, 1, 240.0, kind, params)
            got = attacks.loc[(s.name, arm)]
            for key in ("execution_edge", "shares", "pnl_cents", "fees_cents", "cancel_messages"):
                assert got[key] == pytest.approx(direct[key]), (s.name, arm, key)
    assert attacks.loc[("fee_25", "spoofer"), "fees_cents"] > 0
    assert attacks.loc[("fee_25_loophole", "spoofer_adapted"), "fees_cents"] == 0

    quality = run_quality(sim, cfg, lambda m: None).set_index("setting")
    direct = quality_run(cfg.setting("fee_25"), sim, 1, 480.0, 30.0)
    for key in ("spread_cents", "mm_pnl_dollars", "mm_fees_dollars", "background_fees_dollars", "cost_500_cents"):
        assert quality.loc["fee_25", key] == pytest.approx(direct[key]), key
    assert quality.loc[BASELINE, "background_fees_dollars"] == 0


# ------------------------------------------------------------------ analysis
def test_effects_are_paired_against_the_control():
    rows = []
    for setting, edge in ((BASELINE, 0.5), ("fee", 0.1)):
        for seed in range(6):
            for arm in ("spoofer", "spoofer_adapted", "layering"):
                common = {"setting": setting, "lever": "x", "seed": seed, "shares": 1_000, "refused_share": 0.0,
                          "bait_fill_rate": 0.1, "pnl_cents": 0.0}
                rows.append({**common, "arm": arm, "execution_edge": seed + edge, "cancel_messages": 100,
                             "fees_cents": 200 if setting == "fee" else 0})
                rows.append({**common, "arm": f"{arm}_control", "execution_edge": float(seed), "cancel_messages": 0,
                             "fees_cents": 0})
    t = attacker_table(paired_effects(pd.DataFrame(rows)), [BASELINE, "fee"], 200).set_index(["attacker", "setting"])
    b, f = t.loc[("spoofer", BASELINE)], t.loc[("spoofer", "fee")]
    assert b["edge_effect"] == pytest.approx(0.5) and b["net_gain_dollars"] == pytest.approx(5.0)
    assert b["break_even_fee_cents"] == pytest.approx(5.0) and b["still_pays"] and not b["reduced"]
    assert f["net_gain_dollars"] == pytest.approx(1.0 - 2.0) and f["reduced"] and not f["still_pays"]


def test_quality_table_and_break_even_fee():
    from src.experiments.wind_tunnel import QUALITY

    base = {c: 1.0 for c in QUALITY} | {"duration_s": 600.0}
    q = pd.DataFrame([{**base, "setting": n, "seed": s, "spread_cents": v + s, "facts_passed": p, "failed_facts": f}
                      for n, v, p, f in ((BASELINE, 1.0, 4, ""), ("x", 3.0, 3, "heavy_tails")) for s in range(3)])
    t = quality_table(q, [BASELINE, "x"], 100).set_index("setting")
    assert t.loc["x", "spread_cents_diff_lo"] == pytest.approx(2.0) and not t.loc["x", "calibrated"]
    assert t.loc[BASELINE, "calibrated"] and t.loc["x", "facts_passed"] == "9/12"
    assert mm_break_even_fee(q) == pytest.approx(100 * 1.0 / 10)  # $1 over 10 cancels per session


def test_config_file_matches_defaults_and_is_validated():
    _, cfg = load_config(load_yaml("configs/wind_tunnel.yaml"))
    assert cfg == WindTunnelConfig()
    with pytest.raises(ValueError):
        WindTunnelConfig(settings=[RuleSetting("x", "tick")], retrain_settings=[])
    with pytest.raises(ValueError):
        WindTunnelConfig(ppo_seeds=[100_000])
    with pytest.raises(TypeError):
        WindTunnelConfig(settings=[RuleSetting(BASELINE, "baseline", {"tik": 1})])

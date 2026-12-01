"""Kernel, oracle, background agents, full-market integration and spoofability."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.attackers.scripted import ScriptedSpoofer, SpooferConfig
from src.calibration.spoofability import SpoofabilityConfig, run_spoof_arm, summarise
from src.simulator.agents.base import Agent, TradingAgent
from src.simulator.config import SimulationConfig
from src.simulator.exchange import NS_PER_SECOND
from src.simulator.kernel import Kernel
from src.simulator.market import Market, run_simulation
from src.simulator.oracle import MeanRevertingOracle
from src.simulator.orders import Side

H = 3600 * NS_PER_SECOND


class Recorder(Agent):
    def __init__(self, name, times, log):
        super().__init__(name, np.random.default_rng(0))
        self.times, self.log = list(times), log

    def kernel_starting(self, start_time):
        for t in self.times:
            self.set_wakeup(t)

    def wakeup(self, current_time):
        self.log.append((current_time, self.name))


# ------------------------------------------------------------------- kernel
def test_kernel_processes_wakeups_in_time_order_with_fifo_ties():
    log = []
    k = Kernel(0, 100)
    k.add_agent(Recorder("a", [30, 10, 50], log))
    k.add_agent(Recorder("b", [10, 40, 200], log))
    k.run()
    assert log == [(10, "a"), (10, "b"), (30, "a"), (40, "b"), (50, "a")]


def test_kernel_run_until_is_incremental():
    log = []
    k = Kernel(0, 100)
    k.add_agent(Recorder("a", [10, 20, 30], log))
    k.run_until(15)
    assert log == [(10, "a")] and k.current_time == 15
    k.run_until(100)
    assert len(log) == 3


def test_kernel_rejects_past_wakeup():
    k = Kernel(0, 100)
    k.add_agent(Recorder("a", [], []))
    k.run_until(50)
    with pytest.raises(ValueError):
        k.schedule_wakeup(0, 10)


# ------------------------------------------------------------------- oracle
def make_oracle(seed=1, end=6 * H, **kw):
    params = dict(r_bar=10_000, kappa=1e-3, sigma=1.0, jump_rate=0.0, jump_sigma=0.0)
    params.update(kw)
    return MeanRevertingOracle(rng=np.random.default_rng(seed), end_time=end, **params)


def test_oracle_is_reproducible_and_mean_reverting():
    a, b = make_oracle(1), make_oracle(1)
    assert np.array_equal(a.values, b.values)
    path = np.array([a.value_at(t * NS_PER_SECOND) for t in range(0, 6 * 3600, 10)])
    # Stationary std of an OU process is sigma / sqrt(2 kappa) ~ 22.4 cents.
    assert 10 < path[200:].std() < 40
    assert abs(path[200:].mean() - 10_000) < 30


def test_oracle_path_is_independent_of_query_pattern():
    a, b = make_oracle(7, jump_rate=0.002, jump_sigma=5), make_oracle(7, jump_rate=0.002, jump_sigma=5)
    for t in range(0, 3500, 1):
        a.value_at(t * NS_PER_SECOND)
    for t in range(0, 3500, 7):
        b.value_at(t * NS_PER_SECOND)
    t = 3500 * NS_PER_SECOND
    assert a.value_at(t) == b.value_at(t)
    assert a.value_at(10 * NS_PER_SECOND) == b.value_at(10 * NS_PER_SECOND)  # any order is fine


def test_oracle_is_a_step_function_without_lookahead():
    o = make_oracle(3, end=10 * NS_PER_SECOND, jump_rate=0.5, jump_sigma=50, grid_s=1.0)
    for shock in o.jump_times:
        before = o.value_at(int(shock) - 1) if shock > 0 else o.values[0]
        grid_start = (int(shock) // o.grid_ns) * o.grid_ns
        assert o.value_at(int(shock)) == o.value_at(grid_start)  # not visible inside its own step
        assert before == o.value_at(grid_start)
    with pytest.raises(ValueError):
        o.value_at(11 * NS_PER_SECOND)


def test_oracle_rejects_supercritical_hawkes():
    with pytest.raises(ValueError):
        make_oracle(jump_rate=0.1, jump_sigma=1, hawkes_alpha=1.0, hawkes_beta=0.5)


def test_hawkes_shocks_cluster_in_time():
    horizon = 200_000
    o = make_oracle(3, end=horizon * NS_PER_SECOND, kappa=0, sigma=0, jump_rate=0.002, jump_sigma=5,
                    hawkes_alpha=0.0057, hawkes_beta=0.006, grid_s=1.0)
    counts = np.histogram(o.jump_times / NS_PER_SECOND, bins=np.arange(0, horizon + 1, 600))[0]
    mean_rate = 0.002 / (1 - 0.95)
    assert 0.3 * mean_rate < len(o.jump_times) / horizon < 3 * mean_rate
    # Overdispersion: a Poisson process would have variance/mean ~ 1.
    assert counts.var() / counts.mean() > 3


def test_subordinated_diffusion_keeps_average_variance():
    kw = dict(kappa=0, sigma=1.0, jump_rate=0.002, jump_sigma=0.0, hawkes_alpha=0.0057,
              hawkes_beta=0.006, grid_s=1.0, end=400_000 * NS_PER_SECOND)
    sub = make_oracle(4, subordinated_diffusion=True, **kw)
    plain = make_oracle(4, subordinated_diffusion=False, **kw)
    v_sub, v_plain = np.diff(sub.values).var(), np.diff(plain.values).var()
    assert v_plain == pytest.approx(1.0, rel=0.05)
    assert 0.3 < v_sub / v_plain < 3  # same order of magnitude, but clustered
    moves = np.abs(np.diff(sub.values))
    a = moves[: len(moves) // 60 * 60].reshape(-1, 60).sum(1)  # 1-minute |moves|
    assert np.corrcoef(a[:-1], a[1:])[0, 1] > 0.2


# ----------------------------------------------------------- full market
@pytest.fixture(scope="module")
def short_result():
    cfg = dataclasses.replace(SimulationConfig(seed=11), duration_s=900.0, warmup_s=60.0)
    return run_simulation(cfg)


def test_simulation_produces_consistent_outputs(short_result):
    r = short_result
    assert len(r.trades) > 1000
    assert len(r.l1) == 900  # one snapshot per second
    assert set(r.agents["agent_type"]) == {"noise", "value", "momentum", "imbalance", "market_maker"}
    # Zero-sum inventory and conserved cash across all agents.
    assert r.agents["holdings"].sum() == 0
    assert r.agents["cash"].sum() == 0
    valid = r.l1.dropna(subset=["best_bid", "best_ask"])
    assert (valid["best_ask"] > valid["best_bid"]).all()
    assert valid["spread"].median() <= 3
    gap = (r.l1["mid"] - r.l1["fundamental"]).abs() / r.l1["fundamental"]
    assert gap.median() < 0.002


def test_event_log_is_consistent_with_trades(short_result):
    ev = short_result.events
    assert (ev["event_type"] == "EXECUTE").sum() == 2 * len(short_result.trades)
    assert {"SUBMIT", "CANCEL", "EXECUTE"} <= set(ev["event_type"])
    assert ev["time"].is_monotonic_increasing


def test_outputs_use_anonymous_account_ids(short_result):
    r = short_result
    agents = r.agents
    assert sorted(agents["account_id"]) == list(range(len(agents)))
    assert "agent_id" not in r.events.columns and "maker_agent_id" not in r.trades.columns
    assert set(r.events["account_id"]) <= set(agents["account_id"])
    # Account ids must not encode agent type or creation order.
    many = agents.groupby("agent_type").filter(lambda g: len(g) > 1).groupby("agent_type")["account_id"]
    assert ((by_type_range := many.max() - many.min()) > len(agents) // 2).all(), by_type_range
    assert not agents.sort_values("agent_id")["account_id"].is_monotonic_increasing


def test_every_agent_type_participates(short_result):
    by_type = short_result.agents.groupby("agent_type")
    assert (by_type["num_orders"].sum() > 0).all()
    assert (by_type["volume_traded"].sum() > 0).all()
    mm = short_result.agents[short_result.agents["agent_type"] == "market_maker"].iloc[0]
    assert mm["num_cancels"] > 100  # the market maker re-quotes continuously


def test_inventory_caps_are_respected(short_result):
    a = short_result.agents
    for kind, cap in (("momentum", 1000), ("imbalance", 1000), ("value", 5000)):
        assert a.loc[a["agent_type"] == kind, "holdings"].abs().max() <= cap


def test_same_seed_is_deterministic_and_different_seed_differs():
    cfg = dataclasses.replace(SimulationConfig(seed=5), duration_s=300.0, warmup_s=30.0)
    a, b = run_simulation(cfg), run_simulation(cfg)
    c = run_simulation(dataclasses.replace(cfg, seed=6))
    assert a.trades.equals(b.trades) and a.events.equals(b.events)
    assert not a.trades["price"].equals(c.trades["price"])


class OracleWatcher(TradingAgent):
    """Never trades; only reads the fundamental."""

    def __init__(self, name, rng, exchange, oracle):
        super().__init__(name, rng, exchange, wake_mean_s=5.0)
        self.oracle = oracle

    def wakeup(self, current_time):
        self.oracle.value_at(current_time)
        self.schedule_next_wakeup()


def test_non_trading_observer_does_not_change_the_market():
    """Common random numbers: adding an agent must not perturb the background market."""
    cfg = dataclasses.replace(SimulationConfig(seed=3), duration_s=600.0, record_events=False)
    base = Market(cfg)
    base.kernel.run()
    watched = Market(cfg)
    watched.add_agent(OracleWatcher("watcher", watched.new_rng(), watched.exchange, watched.oracle))
    watched.kernel.run()
    t1, t2 = base.exchange.trades, watched.exchange.trades
    assert list(t1.price) == list(t2.price) and list(t1.time) == list(t2.time)


def test_market_maker_quotes_both_sides_around_mid():
    cfg = dataclasses.replace(SimulationConfig(seed=2), duration_s=60.0)
    m = Market(cfg)
    m.kernel.run_until(10 * NS_PER_SECOND)
    mm = next(a for a in m.trading_agents if a.agent_type == "market_maker")
    bids, asks = mm.quote_prices()
    assert len(bids) == cfg.market_maker.num_levels and len(asks) == cfg.market_maker.num_levels
    assert max(bids) < min(asks)
    assert bids == sorted(bids, reverse=True) and asks == sorted(asks)


def test_market_maker_skews_quotes_towards_heavier_side():
    cfg = dataclasses.replace(SimulationConfig(seed=2), duration_s=60.0)
    m = Market(cfg)
    m.kernel.run_until(10 * NS_PER_SECOND)
    mm = next(a for a in m.trading_agents if a.agent_type == "market_maker")
    mm.cancel_all_orders()
    neutral = mm.quote_prices()
    other = next(a for a in m.trading_agents if a.agent_type == "noise")
    bid = m.exchange.book.best_bid()
    for i in range(1, 4):  # heavy displayed bids behind the touch
        other.place_limit_order(Side.BUY, 20_000, bid - i)
    skewed = mm.quote_prices()
    assert m.exchange.public_view.imbalance(5) > 0.5
    assert skewed[1][0] >= neutral[1][0] and skewed[0][0] >= neutral[0][0]
    assert (skewed[0][0], skewed[1][0]) != (neutral[0][0], neutral[1][0])


def test_market_maker_stops_quoting_side_at_inventory_limit():
    cfg = dataclasses.replace(SimulationConfig(seed=2), duration_s=60.0)
    m = Market(cfg)
    m.kernel.run_until(5 * NS_PER_SECOND)
    mm = next(a for a in m.trading_agents if a.agent_type == "market_maker")
    mm.holdings = cfg.market_maker.max_inventory
    mm.wakeup(m.kernel.current_time)
    assert {o.side for o in mm.open_orders.values()} == {Side.SELL}


def test_momentum_signal_direction():
    m = Market(SimulationConfig(seed=0))
    mom = next(a for a in m.trading_agents if a.agent_type == "momentum")
    n = m.cfg.momentum.long_window
    for p in np.linspace(10_000, 10_100, n):
        mom.history.append(p)
    assert mom.signal() > 0
    mom.history.clear()
    for p in np.linspace(10_100, 10_000, n):
        mom.history.append(p)
    assert mom.signal() < 0


def test_imbalance_trader_follows_heavier_side():
    cfg = dataclasses.replace(SimulationConfig(seed=4), duration_s=60.0)
    m = Market(cfg)
    m.kernel.run_until(10 * NS_PER_SECOND)
    trader = next(a for a in m.trading_agents if a.agent_type == "imbalance")
    other = next(a for a in m.trading_agents if a.agent_type == "noise")
    ask = m.exchange.book.best_ask()
    for i in range(1, 4):
        other.place_limit_order(Side.SELL, 20_000, ask + i)
    before = trader.holdings
    trader.rng = np.random.default_rng(0)
    trader._trade()
    assert m.exchange.public_view.imbalance(5) < -0.3
    assert trader.holdings < before  # sold into the (apparently) ask-heavy book


# ---------------------------------------------------------- spoofability
def test_spoofer_cycle_places_and_cancels_bait():
    cfg = dataclasses.replace(SimulationConfig(seed=1), duration_s=900.0, record_events=True)
    m = Market(cfg)
    sp = ScriptedSpoofer("spoofer", m.new_rng(), m.exchange, SpooferConfig(start_s=60, period_s=30, lead_s=3))
    m.add_agent(sp)
    m.kernel.run()
    assert len(sp.executions) > 0 and sp.bait_placed > 0
    # Only the bait of a cycle cut off by the end of the run can still be resting.
    assert len(sp.open_orders) <= sp.cfg.bait_levels
    assert all(o.original_quantity == sp.cfg.bait_size for o in sp.open_orders.values())
    sides = {side for _, side, *_ in sp.executions}
    assert sides == {1, -1}  # alternates buys and sells
    assert abs(sp.holdings) <= sp.cfg.trade_size + sp.bait_filled


@pytest.mark.slow
def test_spoofing_pays_in_the_calibrated_market():
    """Positive control for H1: bait improves execution versus a paired no-bait control."""
    sim = SimulationConfig()
    cfg = SpoofabilityConfig(duration_s=3600.0)
    runs = [run_spoof_arm(sim, cfg, seed, bait) for seed in (0, 1) for bait in (True, False)]
    summary = summarise(runs, cfg)
    assert summary["mean_effect_cents"] > 0
    assert summary["positive_fraction"] == 1.0

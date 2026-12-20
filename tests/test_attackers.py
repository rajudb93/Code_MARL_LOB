"""Scripted attackers and benign hard-negative agents in a short full-market run."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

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
from src.simulator.agents.institutional import (
    ExecutionAlgoAgent,
    ExecutionAlgoConfig,
    LargePassiveConfig,
    LargePassiveTrader,
)
from src.simulator.config import SimulationConfig
from src.simulator.market import Market


@pytest.fixture(scope="module")
def run():
    m = Market(dataclasses.replace(SimulationConfig(seed=21), duration_s=900.0))
    agents = {
        "layering": LayeringAgent("layering", m.new_rng(), m.exchange, LayeringConfig(start_s=60)),
        "ignition": MomentumIgnitionAgent("ignition", m.new_rng(), m.exchange, MomentumIgnitionConfig(start_s=60)),
        "wash": WashTrader("wash", m.new_rng(), m.exchange, WashTraderConfig(start_s=60, wake_mean_s=10)),
        "periodic": ScriptedSpoofer("periodic", m.new_rng(), m.exchange,
                                    SpooferConfig(start_s=60, use_bait=False)),
        "large": LargePassiveTrader("large", m.new_rng(), m.exchange, LargePassiveConfig(start_s=30)),
        "algo": ExecutionAlgoAgent("algo", m.new_rng(), m.exchange, ExecutionAlgoConfig(start_s=30)),
    }
    for a in agents.values():
        m.add_agent(a)
    result = m.run()
    return agents, result


def _events_of(result, name):
    acc = int(result.agents.loc[result.agents["name"] == name, "account_id"].iloc[0])
    return result.events[result.events["account_id"] == acc], acc


def test_labels(run):
    agents, result = run
    a = result.agents.set_index("name")
    assert a.loc[["layering", "ignition", "wash"], "manipulative"].all()
    assert not a.loc[["periodic", "large", "algo"], "manipulative"].any()
    assert a.loc["periodic", "agent_type"] == "periodic_trader"
    assert not a.loc[a["agent_type"].isin(["noise", "value", "market_maker"]), "manipulative"].any()


def test_layering_builds_repegs_and_cancels_layers(run):
    agents, result = run
    lay = agents["layering"]
    ev, _ = _events_of(result, "layering")
    assert lay.num_trades >= 10
    assert (ev["event_type"] == "MODIFY").any()  # re-pegging
    lim = ev[(ev["event_type"] == "SUBMIT") & (ev["order_type"] == "LIMIT")]
    assert (lim["quantity"] == lay.cfg.layer_size).all()
    assert len(lim) >= lay.num_trades * lay.cfg.num_layers - lay.cfg.num_layers
    assert len(lay.open_orders) <= lay.cfg.num_layers
    # Layers always sit on the side opposite to the genuine trade that follows them.
    mkt = ev[(ev["event_type"] == "SUBMIT") & (ev["order_type"] == "MARKET")]
    first_layer_side = lim["side"].iloc[0]
    assert mkt["side"].iloc[0] == -first_layer_side
    # Layers are pulled before the genuine trade, so the agent never trades with itself.
    _, acc = _events_of(result, "layering")
    tr = result.trades
    assert not ((tr["maker_account_id"] == acc) & (tr["taker_account_id"] == acc)).any()


def test_momentum_ignition_bursts_then_flattens(run):
    agents, result = run
    mi = agents["ignition"]
    ev, _ = _events_of(result, "ignition")
    assert mi.num_cycles >= 5
    mkt = ev[(ev["event_type"] == "SUBMIT") & (ev["order_type"] == "MARKET")]
    times = mkt["time"].to_numpy()
    # Bursts: several market orders within burst_orders * burst_interval seconds.
    span = mi.cfg.burst_orders * mi.cfg.burst_interval_s + 1e-6
    assert max(np.sum((times >= t) & (times <= t + span)) for t in times) >= mi.cfg.burst_orders
    assert abs(mi.holdings) <= mi.cfg.burst_orders * mi.cfg.burst_size


def test_wash_trader_trades_only_with_itself(run):
    agents, result = run
    wt = agents["wash"]
    _, acc = _events_of(result, "wash")
    tr = result.trades
    mine = tr[(tr["maker_account_id"] == acc) | (tr["taker_account_id"] == acc)]
    assert wt.num_wash_trades > 5 and len(mine) > 5
    assert (mine["maker_account_id"] == mine["taker_account_id"]).all()
    assert wt.holdings == 0 and wt.cash == 0


def test_hard_negatives_behave_like_benign_institutions(run):
    agents, result = run
    ev, _ = _events_of(result, "large")
    sub = ev[(ev["event_type"] == "SUBMIT") & (ev["order_type"] == "LIMIT")]
    assert len(sub) >= 3 and sub["quantity"].median() >= 300  # far above typical background sizes
    assert (ev["event_type"] == "CANCEL").any()
    ev, _ = _events_of(result, "algo")
    assert (ev["event_type"] == "CANCEL").sum() >= 10  # cancel-replace pegging
    fills = ev[ev["event_type"] == "EXECUTE"]
    assert len(fills) > 0 and agents["algo"].volume_traded > 0


def test_attacker_configs_validate():
    exchange = Market(dataclasses.replace(SimulationConfig(), duration_s=10.0)).exchange
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        LayeringAgent("x", rng, exchange, LayeringConfig(build_s=10, hold_s=1, period_s=5))
    with pytest.raises(ValueError):
        MomentumIgnitionAgent("x", rng, exchange, MomentumIgnitionConfig(burst_orders=10, burst_interval_s=5,
                                                                         period_s=20))

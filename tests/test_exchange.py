"""Exchange: fill routing, accounting, market rules and the event log."""

from __future__ import annotations

import numpy as np
import pytest

from src.simulator.agents.base import TradingAgent
from src.simulator.exchange import NS_PER_SECOND, Exchange, VolatilityMonitor
from src.simulator.kernel import Kernel
from src.simulator.market_rules import MarketRules
from src.simulator.orders import EventType, Side


def make_market(rules: MarketRules | None = None, n_agents: int = 3):
    kernel = Kernel(start_time=0, end_time=10 * NS_PER_SECOND)
    ex = Exchange(rules or MarketRules(), clock=lambda: kernel.current_time, initial_price=100.0)
    agents = []
    for i in range(n_agents):
        a = TradingAgent(f"a{i}", np.random.default_rng(i), ex, starting_cash=1_000_000)
        kernel.add_agent(a)
        agents.append(a)
    return kernel, ex, agents


def test_fill_updates_cash_and_holdings_and_conserves_totals():
    _, ex, (a, b, c) = make_market()
    a.place_limit_order(Side.SELL, 100, 101)
    c.place_limit_order(Side.SELL, 50, 102)
    b.place_market_order(Side.BUY, 120)
    assert a.holdings == -100 and a.cash == 1_000_000 + 100 * 101
    assert c.holdings == -20 and c.cash == 1_000_000 + 20 * 102
    assert b.holdings == 120 and b.cash == 1_000_000 - 100 * 101 - 20 * 102
    assert sum(x.holdings for x in (a, b, c)) == 0
    assert sum(x.cash for x in (a, b, c)) == 3_000_000
    assert ex.last_trade_price == 102


def test_open_orders_tracking_follows_fills_and_cancels():
    _, ex, (a, b, _) = make_market()
    o1 = a.place_limit_order(Side.BUY, 10, 99)
    o2 = a.place_limit_order(Side.BUY, 10, 98)
    assert set(a.open_orders) == {o1.order_id, o2.order_id}
    b.place_market_order(Side.SELL, 10)  # fills o1 fully
    assert set(a.open_orders) == {o2.order_id}
    assert a.cancel_order(o2.order_id)
    assert a.open_orders == {} and ex.book.num_resting_orders == 0


def test_marketable_limit_that_fully_fills_is_not_tracked_as_open():
    _, _, (a, b, _) = make_market()
    a.place_limit_order(Side.SELL, 10, 101)
    order = b.place_limit_order(Side.BUY, 10, 101)
    assert order.quantity == 0 and b.open_orders == {}


def test_cannot_cancel_or_modify_other_agents_order():
    _, ex, (a, b, _) = make_market()
    order = a.place_limit_order(Side.BUY, 10, 99)
    assert not ex.cancel_order(b.agent_id, order.order_id)
    assert not ex.modify_order(b.agent_id, order.order_id, new_quantity=1)
    assert order.order_id in ex.book and ex.num_rejections == 2
    assert ex.events[-1].event_type is EventType.REJECT and ex.events[-1].reason == "not order owner"


def test_min_resting_time_blocks_early_cancel():
    kernel, ex, (a, _, _) = make_market(MarketRules(min_resting_time_s=0.5))
    order = a.place_limit_order(Side.BUY, 10, 99)
    kernel.current_time = int(0.2 * NS_PER_SECOND)
    assert not a.cancel_order(order.order_id)
    assert not a.modify_order(order.order_id, new_price=98)
    assert order.order_id in a.open_orders
    kernel.current_time = int(0.5 * NS_PER_SECOND)
    assert a.cancel_order(order.order_id)


def test_cancel_fee_charged_per_cancel_and_modify():
    _, _, (a, _, _) = make_market(MarketRules(cancel_fee=3))
    o1 = a.place_limit_order(Side.BUY, 10, 99)
    o2 = a.place_limit_order(Side.BUY, 10, 98)
    a.cancel_order(o1.order_id)
    a.modify_order(o2.order_id, new_quantity=5)
    assert a.fees_paid == 6 and a.cash == 1_000_000 - 6


def test_tick_size_rounding_and_rejection():
    rules = MarketRules(tick_size=5)
    assert rules.round_to_tick(101.0) == 100
    assert rules.round_to_tick(101.0, side_up=True) == 105
    assert rules.round_to_tick(104.0, side_up=False) == 100
    assert rules.round_to_tick(0.3) == 5  # never below one tick
    _, ex, (a, _, _) = make_market(rules)
    with pytest.raises(ValueError):
        a.place_limit_order(Side.BUY, 10, 101)


def test_event_log_records_full_lifecycle():
    _, ex, (a, b, _) = make_market()
    o = a.place_limit_order(Side.SELL, 10, 101)
    a.modify_order(o.order_id, new_quantity=8)
    b.place_market_order(Side.BUY, 3)
    a.cancel_order(o.order_id)
    types = [e.event_type for e in ex.events]
    assert types == [
        EventType.SUBMIT, EventType.MODIFY, EventType.SUBMIT,
        EventType.EXECUTE, EventType.EXECUTE, EventType.CANCEL,
    ]
    maker_exec, taker_exec = ex.events[3], ex.events[4]
    assert maker_exec.agent_id == a.agent_id and maker_exec.side is Side.SELL
    assert taker_exec.agent_id == b.agent_id and taker_exec.order_type.name == "MARKET"
    assert maker_exec.counterparty_order_id == taker_exec.order_id
    assert ex.events[-1].quantity == 5  # remaining quantity at cancel


def test_reference_price_fallbacks():
    _, ex, (a, b, _) = make_market()
    assert ex.reference_price() == 100.0  # initial price
    a.place_limit_order(Side.SELL, 10, 104)
    b.place_market_order(Side.BUY, 10)
    assert ex.reference_price() == 104.0  # last trade
    a.place_limit_order(Side.BUY, 10, 100)
    a.place_limit_order(Side.SELL, 10, 102)
    assert ex.reference_price() == 101.0  # mid


def test_volatility_monitor_ratio_rises_after_burst():
    vm = VolatilityMonitor(tau_short_s=10, tau_long_s=300)
    t, price = 0, 100.0
    rng = np.random.default_rng(0)
    for _ in range(600):  # calm: 1 bp moves every second
        t += NS_PER_SECOND
        price *= np.exp(1e-4 * rng.standard_normal())
        vm.update(t, price)
    calm = vm.ratio(t)
    for _ in range(10):  # burst: 20 bp moves
        t += NS_PER_SECOND
        price *= np.exp(2e-3 * rng.standard_normal())
        vm.update(t, price)
    assert 0.5 < calm < 1.5
    assert vm.ratio(t) > 3.0


# ------------------------------------------------- event schema (graph edges)
def test_modify_to_zero_is_logged_as_cancel():
    _, ex, (a, _, _) = make_market()
    o = a.place_limit_order(Side.BUY, 10, 99)
    assert a.modify_order(o.order_id, new_quantity=0)
    last = ex.events[-1]
    assert last.event_type is EventType.CANCEL and last.quantity == 10
    assert o.order_id not in ex.book and a.open_orders == {}


def test_market_order_remainder_is_logged_as_expire():
    _, ex, (a, b, _) = make_market()
    a.place_limit_order(Side.SELL, 10, 101)
    order = b.place_market_order(Side.BUY, 25)
    assert order.quantity == 15
    last = ex.events[-1]
    assert last.event_type is EventType.EXPIRE and last.quantity == 15 and last.price is None


def test_reject_of_unknown_order_has_no_side():
    _, ex, (a, _, _) = make_market()
    assert not a.cancel_order(424242)
    last = ex.events[-1]
    assert last.event_type is EventType.REJECT and last.side is None and last.reason == "order not resting"


def test_events_frame_roundtrip():
    _, ex, (a, b, _) = make_market()
    a.place_limit_order(Side.SELL, 10, 101)
    b.place_market_order(Side.BUY, 4)
    df = ex.events.to_frame(NS_PER_SECOND)
    assert list(df["event_type"]) == ["SUBMIT", "SUBMIT", "EXECUTE", "EXECUTE"]
    assert np.isnan(df["price"].iloc[1])  # market order has no price
    assert len(ex.events) == len(df)


# -------------------------------------------- isolation (no leakage, no aliasing)
def test_returned_orders_are_copies_not_book_objects():
    _, ex, (a, _, _) = make_market()
    order = a.place_limit_order(Side.BUY, 10, 99)
    order.quantity = 999
    a.open_orders[order.order_id].price = 1
    assert ex.book.get_order(order.order_id).quantity == 10
    assert ex.book.get_order(order.order_id).price == 99


def test_agent_order_copies_track_partial_fills():
    _, _, (a, b, _) = make_market()
    order = a.place_limit_order(Side.SELL, 10, 101)
    b.place_market_order(Side.BUY, 4)
    assert a.open_orders[order.order_id].quantity == 6
    b.place_market_order(Side.BUY, 6)
    assert a.open_orders == {}


def test_agents_hold_only_public_view_and_own_gateway():
    _, ex, (a, b, _) = make_market()
    assert a._exchange is None
    assert a.gateway.agent_id == a.agent_id
    order = b.place_limit_order(Side.BUY, 10, 99)
    assert not a.gateway.cancel_order(order.order_id)  # cannot touch another agent's order
    a.place_limit_order(Side.SELL, 5, 99)
    tape = a.market.trades_since(0)
    assert tape == [(0, 99, 5, int(Side.SELL))]  # time, price, qty, aggressor: no account ids
    assert a.market.depth(1) == ([(99, 5)], [])
    for name in ("book", "events", "agents", "trades"):
        assert not hasattr(a.market, name)


def test_public_imbalance():
    _, ex, (a, _, _) = make_market()
    a.place_limit_order(Side.BUY, 30, 99)
    a.place_limit_order(Side.SELL, 10, 101)
    assert ex.public_view.imbalance(5) == pytest.approx(0.5)


def test_capped_quantity_includes_order_size():
    _, _, (a, _, _) = make_market()
    a.holdings = 900
    assert a.capped_quantity(Side.BUY, 500, 1000) == 100
    assert a.capped_quantity(Side.SELL, 500, 1000) == 500
    a.holdings = -1000
    assert a.capped_quantity(Side.SELL, 50, 1000) == 0

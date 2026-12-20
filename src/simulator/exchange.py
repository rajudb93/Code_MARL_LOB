"""Exchange: wraps the order book, enforces market rules, routes fills, logs events.

Trading agents never hold the exchange itself. They get a read-only
``PublicMarketView`` for market data and an ``OrderGateway`` (bound to their own
agent id) for ``place_limit_order``, ``place_market_order``, ``cancel_order`` and
``modify_order`` (the ABIDES TradingAgent vocabulary). Messages are delivered
with zero latency: every request is processed immediately at the kernel's
current time, and fill notifications are delivered to both counterparties
before the request returns.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING

from src.simulator.event_log import EventLog, TradeLog
from src.simulator.market_rules import MarketRules
from src.simulator.market_view import OrderGateway, PublicMarketView
from src.simulator.order_book import OrderBook
from src.simulator.orders import EventType, Order, OrderType, Side, Trade

if TYPE_CHECKING:
    from src.simulator.agents.base import TradingAgent

NS_PER_SECOND = 1_000_000_000


class VolatilityMonitor:
    """Short- and long-horizon exponentially weighted realised variance of the mid price.

    Each update adds a squared log mid-price change. Weights decay with elapsed
    time, so ``rate = S / tau`` estimates variance per second. ``ratio()`` is the
    short/long volatility ratio (1.0 in a calm, stationary market).
    """

    def __init__(self, tau_short_s: float = 30.0, tau_long_s: float = 900.0) -> None:
        if not 0 < tau_short_s < tau_long_s:
            raise ValueError("need 0 < tau_short_s < tau_long_s")
        self.tau_short = tau_short_s
        self.tau_long = tau_long_s
        self._s_short = 0.0
        self._s_long = 0.0
        self._last_time: int | None = None
        self._last_mid: float | None = None
        self._start_time: int | None = None

    def update(self, time: int, mid: float | None) -> None:
        if mid is None or mid <= 0:
            return
        if self._last_time is None:
            self._last_time, self._last_mid, self._start_time = time, mid, time
            return
        dt = (time - self._last_time) / NS_PER_SECOND
        if dt > 0:
            self._s_short *= math.exp(-dt / self.tau_short)
            self._s_long *= math.exp(-dt / self.tau_long)
        r = math.log(mid / self._last_mid)
        self._s_short += r * r
        self._s_long += r * r
        self._last_time, self._last_mid = time, mid

    def ratio(self, now: int) -> float:
        if self._last_time is None or self._s_long <= 0.0:
            return 1.0
        elapsed = (now - self._start_time) / NS_PER_SECOND
        if elapsed < self.tau_short:
            return 1.0
        dt = max(0.0, (now - self._last_time) / NS_PER_SECOND)
        short = self._s_short * math.exp(-dt / self.tau_short) / self.tau_short
        # Before a full long window has elapsed, normalise by the elapsed time.
        long_norm = min(self.tau_long, elapsed)
        long = self._s_long * math.exp(-dt / self.tau_long) / long_norm
        if long <= 0.0:
            return 1.0
        return math.sqrt(short / long)


class Exchange:
    """Single-instrument exchange with price-time priority matching.

    Order-entry methods return *copies* of the book's orders, so callers can
    never mutate book state.
    """

    def __init__(
        self,
        rules: MarketRules | None = None,
        clock: Callable[[], int] | None = None,
        record_events: bool = True,
        vol_tau_short_s: float = 30.0,
        vol_tau_long_s: float = 900.0,
        initial_price: float | None = None,
    ) -> None:
        self.rules = rules or MarketRules()
        self.initial_price = initial_price
        self.book = OrderBook(self.rules.tick_size)
        self._clock = clock or (lambda: 0)
        self.record_events = record_events
        self.agents: dict[int, TradingAgent] = {}
        self.trades = TradeLog()
        self.events = EventLog()
        self.last_trade_price: int | None = None
        self.volatility = VolatilityMonitor(vol_tau_short_s, vol_tau_long_s)
        self.num_rejections = 0
        self._cancel_window_ns = int(round(self.rules.cancel_limit_window_s * NS_PER_SECOND))
        self._cancel_times: dict[int, deque[int]] = {}  # accepted cancel-type messages per agent
        self._min_rest_ns = int(round(self.rules.min_resting_time_s * NS_PER_SECOND))
        self.public_view = PublicMarketView(self)

    # ------------------------------------------------------------- registration
    def set_clock(self, clock: Callable[[], int]) -> None:
        self._clock = clock

    @property
    def now(self) -> int:
        return self._clock()

    def register_agent(self, agent: TradingAgent) -> OrderGateway:
        """Register an agent and return its order gateway."""
        if agent.agent_id in self.agents:
            raise ValueError(f"agent id {agent.agent_id} already registered")
        self.agents[agent.agent_id] = agent
        return OrderGateway(self, agent.agent_id)

    # ------------------------------------------------------------- market data
    def reference_price(self) -> float | None:
        """Mid price if both sides exist, else the last trade price, else the initial price."""
        mid = self.book.mid_price()
        if mid is not None:
            return mid
        if self.last_trade_price is not None:
            return float(self.last_trade_price)
        return self.initial_price

    # ---------------------------------------------------------------- order API
    def place_limit_order(self, agent_id: int, side: Side, quantity: int, price: int) -> Order:
        self._require_agent(agent_id)
        now = self.now
        order, trades = self.book.submit_limit(agent_id, side, quantity, price, now)
        self._log(now, EventType.SUBMIT, order, order.price, order.original_quantity)
        self._process_trades(trades, OrderType.LIMIT)
        return order.copy()

    def place_market_order(self, agent_id: int, side: Side, quantity: int) -> Order:
        self._require_agent(agent_id)
        now = self.now
        order, trades = self.book.submit_market(agent_id, side, quantity, now)
        self._log(now, EventType.SUBMIT, order, None, order.original_quantity)
        self._process_trades(trades, OrderType.MARKET)
        if order.quantity > 0:
            self._log(now, EventType.EXPIRE, order, None, order.quantity)
        return order.copy()

    def cancel_order(self, agent_id: int, order_id: int) -> bool:
        now = self.now
        order = self.book.get_order(order_id)
        if not self._check_cancel_allowed(agent_id, order, now, order_id):
            return False
        self.book.cancel(order_id)
        self._log(now, EventType.CANCEL, order, order.price, order.quantity)
        self._account_cancel(agent_id, now)
        return True

    def modify_order(
        self,
        agent_id: int,
        order_id: int,
        new_quantity: int | None = None,
        new_price: int | None = None,
    ) -> Order | None:
        """Modify a resting order. Returns a snapshot of it afterwards, or ``None`` if rejected.

        Modifying to quantity 0 is a cancel and is logged as CANCEL. Every modify is a cancel-type
        message, except a pure size reduction when ``rules.size_reduction_counts`` is False.
        """
        now = self.now
        order = self.book.get_order(order_id)
        exempt = (
            not self.rules.size_reduction_counts and order is not None and new_quantity is not None
            and 0 < new_quantity < order.quantity and new_price in (None, order.price)
        )
        if not self._check_cancel_allowed(agent_id, order, now, order_id, exempt):
            return None
        if new_quantity == 0:
            removed = order.quantity
            self.book.cancel(order_id)
            order.quantity = 0
            self._log(now, EventType.CANCEL, order, order.price, removed)
        else:
            order, trades = self.book.modify(order_id, now, new_quantity, new_price)
            self._log(now, EventType.MODIFY, order, order.price, order.quantity)
            self._process_trades(trades, OrderType.LIMIT)
        if not exempt:
            self._account_cancel(agent_id, now)
        return order.copy()

    # ---------------------------------------------------------------- internals
    def _require_agent(self, agent_id: int) -> None:
        if agent_id not in self.agents:
            raise KeyError(f"agent {agent_id} is not registered with the exchange")

    def _check_cancel_allowed(
        self, agent_id: int, order: Order | None, now: int, order_id: int, exempt: bool = False
    ) -> bool:
        if order is None:
            self._reject(now, order_id, agent_id, "order not resting")
            return False
        if order.agent_id != agent_id:
            self._reject(now, order_id, agent_id, "not order owner", order)
            return False
        if exempt:
            return True
        if self._min_rest_ns and now - order.entry_time < self._min_rest_ns:
            self._reject(now, order_id, agent_id, "minimum resting time not met", order)
            return False
        if self._cancel_capped(agent_id):
            times = self._cancel_times.setdefault(agent_id, deque())
            while times and now - times[0] >= self._cancel_window_ns:
                times.popleft()
            if len(times) >= self.rules.cancel_limit:
                self._reject(now, order_id, agent_id, "cancel limit reached", order)
                return False
        return True

    def _cancel_capped(self, agent_id: int) -> bool:
        return bool(self.rules.cancel_limit) and not (
            self.rules.exempt_market_makers and self.agents[agent_id].registered_market_maker)

    def _account_cancel(self, agent_id: int, now: int) -> None:
        """Book one accepted cancel-type message against the cap and charge the fee."""
        if self._cancel_capped(agent_id):
            self._cancel_times.setdefault(agent_id, deque()).append(now)
        if self.rules.cancel_fee:
            self.agents[agent_id].charge_fee(self.rules.cancel_fee)

    def _reject(
        self, now: int, order_id: int, agent_id: int, reason: str, order: Order | None = None
    ) -> None:
        self.num_rejections += 1
        if self.record_events:
            self.events.append(
                now, EventType.REJECT, order_id, agent_id,
                order.side if order else None,
                order.price if order else None,
                order.quantity if order else 0,
                order.order_type if order else OrderType.LIMIT,
                reason=reason,
            )

    def _log(
        self, now: int, event_type: EventType, order: Order, price: int | None, quantity: int
    ) -> None:
        if self.record_events:
            self.events.append(
                now, event_type, order.order_id, order.agent_id, order.side, price, quantity,
                order.order_type,
            )

    def _process_trades(self, trades: list[Trade], taker_type: OrderType) -> None:
        if not trades:
            return
        agents = self.agents
        for trade in trades:
            self.trades.append(trade)
            maker_side = trade.aggressor.opposite
            if self.record_events:
                self.events.append(
                    trade.time, EventType.EXECUTE, trade.maker_order_id, trade.maker_agent_id,
                    maker_side, trade.price, trade.quantity, OrderType.LIMIT, trade.taker_order_id,
                )
                self.events.append(
                    trade.time, EventType.EXECUTE, trade.taker_order_id, trade.taker_agent_id,
                    trade.aggressor, trade.price, trade.quantity, taker_type, trade.maker_order_id,
                )
            agents[trade.maker_agent_id].on_fill(
                trade.maker_order_id, maker_side, trade.price, trade.quantity, trade.time
            )
            agents[trade.taker_agent_id].on_fill(
                trade.taker_order_id, trade.aggressor, trade.price, trade.quantity, trade.time
            )
        self.last_trade_price = trades[-1].price
        self.volatility.update(trades[-1].time, self.book.mid_price() or float(self.last_trade_price))

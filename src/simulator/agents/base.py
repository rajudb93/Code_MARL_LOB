"""Agent base classes with the ABIDES lifecycle and TradingAgent order API.

A ``TradingAgent`` sees the market only through ``self.market`` (a read-only
``PublicMarketView``) and acts only through ``self.gateway`` (an
``OrderGateway`` bound to its own id). It keeps its own *copies* of its open
orders and updates them from fill notifications, so it shares no mutable state
with the book.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.simulator.exchange import NS_PER_SECOND, Exchange
from src.simulator.market_view import OrderGateway, PublicMarketView
from src.simulator.orders import Order, Side

if TYPE_CHECKING:
    from src.simulator.kernel import Kernel


def lognormal_size(rng: np.random.Generator, median: float, sigma: float, max_size: int) -> int:
    """Heavy-ish tailed positive integer order size with the given median."""
    size = int(round(median * np.exp(sigma * rng.standard_normal())))
    return min(max(size, 1), max_size)


class Agent:
    """Minimal kernel participant: has an id, an rng and a wakeup schedule."""

    agent_type = "agent"

    def __init__(self, name: str, rng: np.random.Generator) -> None:
        self.name = name
        self.rng = rng
        self.kernel: Kernel | None = None
        self.agent_id = -1

    def attach(self, kernel: Kernel, agent_id: int) -> None:
        self.kernel = kernel
        self.agent_id = agent_id

    @property
    def current_time(self) -> int:
        return self.kernel.current_time

    def set_wakeup(self, time: int) -> None:
        self.kernel.schedule_wakeup(self.agent_id, time)

    # lifecycle hooks
    def kernel_starting(self, start_time: int) -> None:
        """Called once before the first event; schedule the first wakeup here."""

    def wakeup(self, current_time: int) -> None:
        """Called at every scheduled wakeup."""

    def kernel_stopping(self) -> None:
        """Called once after the last event."""


class TradingAgent(Agent):
    """Agent with cash, inventory, open-order tracking and market access.

    Cash is in cents. ``holdings`` is signed share inventory. ``open_orders`` maps
    order id -> the agent's own copy of that order (remaining quantity kept
    current from fills).
    """

    agent_type = "trading"
    # Ground-truth label for the detector (evaluation and training targets only).
    # It is exported in ``SimulationResult.agents`` and never in events or trades.
    manipulative = False
    # Set by the venue's registration, not by behaviour (``MarketRules.exempt_market_makers``).
    registered_market_maker = False

    def __init__(
        self,
        name: str,
        rng: np.random.Generator,
        exchange: Exchange,
        starting_cash: int = 0,
        wake_mean_s: float = 10.0,
        attention_beta: float = 0.0,
        attention_cap: float = 4.0,
    ) -> None:
        super().__init__(name, rng)
        self._exchange: Exchange | None = exchange  # used once, at attach()
        self.market: PublicMarketView = exchange.public_view
        self.gateway: OrderGateway | None = None
        self.starting_cash = starting_cash
        self.cash = starting_cash
        self.holdings = 0
        self.open_orders: dict[int, Order] = {}
        self.wake_mean_s = wake_mean_s
        self.attention_beta = attention_beta
        self.attention_cap = attention_cap
        self.fees_paid = 0
        self.num_orders = 0
        self.num_cancels = 0
        self.num_modifies = 0
        self.num_refused = 0  # cancel or modify requests on own live orders that the exchange refused
        self.num_fills = 0
        self.volume_traded = 0

    def attach(self, kernel: Kernel, agent_id: int) -> None:
        super().attach(kernel, agent_id)
        self.gateway = self._exchange.register_agent(self)
        self._exchange = None  # agents keep no reference to the exchange internals

    # ------------------------------------------------------------- scheduling
    def activity_multiplier(self) -> float:
        """Arrival-rate multiplier: agents trade more when recent volatility is high."""
        if self.attention_beta <= 0:
            return 1.0
        excess = self.market.volatility_ratio() - 1.0
        excess = min(max(excess, 0.0), self.attention_cap)
        return 1.0 + self.attention_beta * excess

    def next_wakeup_delay(self) -> int:
        mean = self.wake_mean_s / self.activity_multiplier()
        return max(1, int(self.rng.exponential(mean) * NS_PER_SECOND))

    def schedule_next_wakeup(self) -> None:
        self.set_wakeup(self.current_time + self.next_wakeup_delay())

    def kernel_starting(self, start_time: int) -> None:
        # Desynchronise first arrivals uniformly over one mean interval.
        self.set_wakeup(start_time + int(self.rng.uniform(0, self.wake_mean_s) * NS_PER_SECOND))

    # -------------------------------------------------------------- order API
    def place_limit_order(self, side: Side, quantity: int, price: int) -> Order:
        order = self.gateway.place_limit_order(side, quantity, price)
        self.num_orders += 1
        if order.quantity > 0:
            self.open_orders[order.order_id] = order
        return order

    def place_market_order(self, side: Side, quantity: int) -> Order:
        self.num_orders += 1
        return self.gateway.place_market_order(side, quantity)

    def cancel_order(self, order_id: int) -> bool:
        ok = self.gateway.cancel_order(order_id)
        if ok:
            self.num_cancels += 1
            self.open_orders.pop(order_id, None)
        elif order_id in self.open_orders:
            self.num_refused += 1
        return ok

    def cancel_all_orders(self) -> int:
        return sum(self.cancel_order(oid) for oid in list(self.open_orders))

    def modify_order(
        self, order_id: int, new_quantity: int | None = None, new_price: int | None = None
    ) -> bool:
        order = self.gateway.modify_order(order_id, new_quantity, new_price)
        if order is None:
            self.num_refused += order_id in self.open_orders
            return False
        self.num_modifies += 1
        if order.quantity > 0:
            self.open_orders[order_id] = order
        else:
            self.open_orders.pop(order_id, None)
        return True

    def capped_quantity(self, side: Side, quantity: int, max_inventory: int) -> int:
        """Largest quantity <= ``quantity`` that keeps |holdings| within ``max_inventory``."""
        room = max_inventory - int(side) * self.holdings
        return max(0, min(quantity, room))

    # ---------------------------------------------------------- notifications
    def on_fill(self, order_id: int, side: Side, price: int, quantity: int, time: int) -> None:
        """Called by the exchange for every execution involving one of our orders."""
        self.holdings += int(side) * quantity
        self.cash -= int(side) * price * quantity
        self.num_fills += 1
        self.volume_traded += quantity
        order = self.open_orders.get(order_id)
        if order is not None:
            order.quantity -= quantity
            if order.quantity <= 0:
                del self.open_orders[order_id]

    def charge_fee(self, amount: int) -> None:
        self.cash -= amount
        self.fees_paid += amount

    # ------------------------------------------------------------- accounting
    def mark_to_market(self, price: float) -> float:
        return self.cash + self.holdings * price

    def pnl(self, price: float) -> float:
        return self.mark_to_market(price) - self.starting_cash

    def tick_round(self, price: float, side_up: bool | None = None) -> int:
        return self.market.rules.round_to_tick(price, side_up)

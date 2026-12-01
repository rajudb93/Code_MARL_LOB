"""Read-only public market data, and per-agent order-entry gateways.

These are the only interfaces trading agents (including RL attackers) get:

- ``PublicMarketView``: what any market participant can see at the current
  time. That is the anonymous aggregated book (L1 and depth), the anonymous
  trade tape (time, price, size, aggressor side), market rules and the
  current time. It never returns account ids, internal ``Order`` objects, the
  event log or the fundamental value.
- ``OrderGateway``: order entry bound to one agent id, so an agent can only
  act on its own orders. It returns *copies* of orders, so agent code cannot
  mutate the book.

Everything returned reflects only events processed at or before ``now``. The
kernel is strictly time-ordered, so nothing can leak from the future.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.simulator.market_rules import MarketRules
from src.simulator.orders import Order, Side

if TYPE_CHECKING:
    from src.simulator.exchange import Exchange


class PublicMarketView:
    __slots__ = ("_ex",)

    def __init__(self, exchange: Exchange) -> None:
        self._ex = exchange

    @property
    def now(self) -> int:
        return self._ex.now

    @property
    def rules(self) -> MarketRules:
        return self._ex.rules  # frozen dataclass

    @property
    def tick_size(self) -> int:
        return self._ex.rules.tick_size

    def best_bid(self) -> int | None:
        return self._ex.book.best_bid()

    def best_ask(self) -> int | None:
        return self._ex.book.best_ask()

    def mid_price(self) -> float | None:
        return self._ex.book.mid_price()

    def spread(self) -> int | None:
        return self._ex.book.spread()

    def depth(self, levels: int = 5) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """Aggregated (price, volume) per level, best first; freshly built lists."""
        return self._ex.book.depth(levels)

    def imbalance(self, levels: int = 5) -> float:
        return self._ex.book.imbalance(levels)

    def reference_price(self) -> float | None:
        return self._ex.reference_price()

    def last_trade_price(self) -> int | None:
        return self._ex.last_trade_price

    def volatility_ratio(self) -> float:
        """Short/long realised volatility ratio, computed from public mid prices."""
        return self._ex.volatility.ratio(self._ex.now)

    @property
    def num_trades(self) -> int:
        return len(self._ex.trades)

    @property
    def cumulative_volume(self) -> int:
        return self._ex.trades.total_volume

    def trades_since(self, index: int) -> list[tuple[int, int, int, int]]:
        """Anonymous tape rows ``(time, price, quantity, aggressor)`` from row ``index`` on."""
        t = self._ex.trades
        return list(zip(t.time[index:], t.price[index:], t.quantity[index:], t.aggressor[index:]))


class OrderGateway:
    """Order entry for a single agent. Returned orders are snapshots (copies)."""

    __slots__ = ("_ex", "agent_id")

    def __init__(self, exchange: Exchange, agent_id: int) -> None:
        self._ex = exchange
        self.agent_id = agent_id

    def place_limit_order(self, side: Side, quantity: int, price: int) -> Order:
        return self._ex.place_limit_order(self.agent_id, side, quantity, price)

    def place_market_order(self, side: Side, quantity: int) -> Order:
        return self._ex.place_market_order(self.agent_id, side, quantity)

    def cancel_order(self, order_id: int) -> bool:
        return self._ex.cancel_order(self.agent_id, order_id)

    def modify_order(
        self, order_id: int, new_quantity: int | None = None, new_price: int | None = None
    ) -> Order | None:
        return self._ex.modify_order(self.agent_id, order_id, new_quantity, new_price)

"""Core order, trade and event records for the limit order book.

Conventions (shared with ABIDES):
- Prices are integers in the smallest currency unit (cents).
- Quantities are positive integer share counts.
- Timestamps are integer nanoseconds since the simulation epoch.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Side(IntEnum):
    """Order side. The integer value is the signed direction (+1 buy, -1 sell)."""

    BUY = 1
    SELL = -1

    @property
    def opposite(self) -> Side:
        return Side.SELL if self is Side.BUY else Side.BUY


class EventType(IntEnum):
    """Order lifecycle events recorded by the exchange (used later as graph edges)."""

    SUBMIT = 0
    CANCEL = 1
    MODIFY = 2
    EXECUTE = 3
    REJECT = 4
    EXPIRE = 5  # unfilled remainder of a market order, discarded by the book


class OrderType(IntEnum):
    LIMIT = 0
    MARKET = 1


@dataclass(slots=True)
class Order:
    """A live order. ``quantity`` is the remaining (unfilled) quantity.

    ``price`` is ``None`` for market orders. ``entry_time`` is the time the order
    took its current place in the queue; it is reset when a modification makes the
    order lose time priority.
    """

    order_id: int
    agent_id: int
    side: Side
    price: int | None
    quantity: int
    original_quantity: int
    submit_time: int
    entry_time: int
    order_type: OrderType = OrderType.LIMIT

    def copy(self) -> Order:
        """Independent snapshot (much faster than ``dataclasses.replace``)."""
        return Order(
            self.order_id, self.agent_id, self.side, self.price, self.quantity,
            self.original_quantity, self.submit_time, self.entry_time, self.order_type,
        )


@dataclass(frozen=True, slots=True)
class Trade:
    """One execution between a resting (maker) order and an incoming (taker) order.

    The trade always happens at the maker's resting price.
    """

    time: int
    price: int
    quantity: int
    maker_order_id: int
    taker_order_id: int
    maker_agent_id: int
    taker_agent_id: int
    aggressor: Side  # side of the taker

    @property
    def buyer_agent_id(self) -> int:
        return self.taker_agent_id if self.aggressor is Side.BUY else self.maker_agent_id

    @property
    def seller_agent_id(self) -> int:
        return self.maker_agent_id if self.aggressor is Side.BUY else self.taker_agent_id


@dataclass(frozen=True, slots=True)
class OrderEvent:
    """A single row of the exchange event log.

    For EXECUTE events ``price``/``quantity`` are the fill price/size and
    ``counterparty_order_id`` is the other order in the match. For CANCEL and
    EXPIRE events ``quantity`` is the quantity removed. For REJECT events
    ``reason`` explains why, and ``side`` is ``None`` if the order is unknown.
    """

    time: int
    event_type: EventType
    order_id: int
    agent_id: int
    side: Side | None
    price: int | None
    quantity: int
    order_type: OrderType = OrderType.LIMIT
    counterparty_order_id: int = -1
    reason: str = ""


class InvalidOrderError(ValueError):
    """Raised by the order book for structurally invalid requests."""

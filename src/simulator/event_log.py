"""Columnar, append-only logs of order events and trades.

Each column is a typed ``array`` (8 bytes per integer value), about 3x more
compact than one Python object per row. Rows can still be read back as
``OrderEvent`` objects, and whole logs convert to pandas without copying
through Python objects.

Sentinels: ``price = -1`` means no price (market orders, unknown orders);
``side = 0`` means unknown side; ``counterparty = -1`` means none.
"""

from __future__ import annotations

from array import array

import numpy as np
import pandas as pd

from src.simulator.orders import EventType, OrderEvent, OrderType, Side, Trade


class EventLog:
    def __init__(self) -> None:
        self.time = array("q")
        self.event_type = array("b")
        self.order_id = array("q")
        self.agent_id = array("q")
        self.side = array("b")
        self.price = array("q")
        self.quantity = array("q")
        self.order_type = array("b")
        self.counterparty = array("q")
        self.reasons: dict[int, str] = {}  # sparse: row index -> reason (REJECT only)

    def append(
        self,
        time: int,
        event_type: EventType,
        order_id: int,
        agent_id: int,
        side: Side | None,
        price: int | None,
        quantity: int,
        order_type: OrderType,
        counterparty: int = -1,
        reason: str = "",
    ) -> None:
        if reason:
            self.reasons[len(self.time)] = reason
        self.time.append(time)
        self.event_type.append(event_type)
        self.order_id.append(order_id)
        self.agent_id.append(agent_id)
        self.side.append(0 if side is None else side)
        self.price.append(-1 if price is None else price)
        self.quantity.append(quantity)
        self.order_type.append(order_type)
        self.counterparty.append(counterparty)

    def __len__(self) -> int:
        return len(self.time)

    def __getitem__(self, i: int) -> OrderEvent:
        i = range(len(self))[i]  # supports negative indices, raises IndexError
        side = self.side[i]
        price = self.price[i]
        return OrderEvent(
            time=self.time[i],
            event_type=EventType(self.event_type[i]),
            order_id=self.order_id[i],
            agent_id=self.agent_id[i],
            side=None if side == 0 else Side(side),
            price=None if price < 0 else price,
            quantity=self.quantity[i],
            order_type=OrderType(self.order_type[i]),
            counterparty_order_id=self.counterparty[i],
            reason=self.reasons.get(i, ""),
        )

    def to_frame(self, ns_per_second: int) -> pd.DataFrame:
        n = len(self)
        reason = np.full(n, "", dtype=object)
        for i, r in self.reasons.items():
            reason[i] = r
        price = np.frombuffer(self.price, dtype=np.int64).astype(float) if n else np.empty(0)
        price[price < 0] = np.nan
        return pd.DataFrame({
            "time": _np(self.time, np.int64) / ns_per_second,
            "event_type": pd.Categorical.from_codes(
                _np(self.event_type, np.int8), [e.name for e in EventType]
            ),
            "order_id": _np(self.order_id, np.int64),
            "agent_id": _np(self.agent_id, np.int64),
            "side": _np(self.side, np.int8),
            "price": price,
            "quantity": _np(self.quantity, np.int64),
            "order_type": pd.Categorical.from_codes(
                _np(self.order_type, np.int8), [t.name for t in OrderType]
            ),
            "counterparty_order_id": _np(self.counterparty, np.int64),
            "reason": reason,
        })


class TradeLog:
    def __init__(self) -> None:
        self.time = array("q")
        self.price = array("q")
        self.quantity = array("q")
        self.aggressor = array("b")
        self.maker_order_id = array("q")
        self.taker_order_id = array("q")
        self.maker_agent_id = array("q")
        self.taker_agent_id = array("q")
        self.total_volume = 0

    def append(self, trade: Trade) -> None:
        self.time.append(trade.time)
        self.price.append(trade.price)
        self.quantity.append(trade.quantity)
        self.aggressor.append(trade.aggressor)
        self.maker_order_id.append(trade.maker_order_id)
        self.taker_order_id.append(trade.taker_order_id)
        self.maker_agent_id.append(trade.maker_agent_id)
        self.taker_agent_id.append(trade.taker_agent_id)
        self.total_volume += trade.quantity

    def __len__(self) -> int:
        return len(self.time)

    def to_frame(self, ns_per_second: int) -> pd.DataFrame:
        return pd.DataFrame({
            "time": _np(self.time, np.int64) / ns_per_second,
            "price": _np(self.price, np.int64),
            "quantity": _np(self.quantity, np.int64),
            "aggressor": _np(self.aggressor, np.int8),
            "maker_order_id": _np(self.maker_order_id, np.int64),
            "taker_order_id": _np(self.taker_order_id, np.int64),
            "maker_agent_id": _np(self.maker_agent_id, np.int64),
            "taker_agent_id": _np(self.taker_agent_id, np.int64),
        })


def _np(column: array, dtype: type) -> np.ndarray:
    if len(column) == 0:
        return np.empty(0, dtype=dtype)
    return np.frombuffer(column, dtype=dtype).copy()

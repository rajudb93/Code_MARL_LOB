"""Order book: matching, price-time priority, cancel/modify semantics."""

from __future__ import annotations

import numpy as np
import pytest

from src.simulator.order_book import OrderBook
from src.simulator.orders import InvalidOrderError, Side

BUY, SELL = Side.BUY, Side.SELL


@pytest.fixture
def book() -> OrderBook:
    return OrderBook(tick_size=1)


# ----------------------------------------------------------------- basics
def test_empty_book_has_no_prices(book):
    assert book.best_bid() is None and book.best_ask() is None
    assert book.mid_price() is None and book.spread() is None


def test_non_crossing_limits_rest(book):
    _, t1 = book.submit_limit(1, BUY, 100, 99, time=0)
    _, t2 = book.submit_limit(2, SELL, 50, 101, time=1)
    assert t1 == [] and t2 == []
    assert book.best_bid() == 99 and book.best_ask() == 101
    assert book.mid_price() == 100.0 and book.spread() == 2
    assert book.depth(5) == ([(99, 100)], [(101, 50)])


def test_depth_aggregates_levels_best_first(book):
    book.submit_limit(1, BUY, 10, 99, 0)
    book.submit_limit(2, BUY, 20, 99, 1)
    book.submit_limit(3, BUY, 5, 98, 2)
    book.submit_limit(4, SELL, 7, 102, 3)
    book.submit_limit(5, SELL, 8, 101, 4)
    bids, asks = book.depth(5)
    assert bids == [(99, 30), (98, 5)]
    assert asks == [(101, 8), (102, 7)]
    assert book.depth(1) == ([(99, 30)], [(101, 8)])


# --------------------------------------------------------------- matching
def test_crossing_limit_trades_at_resting_price(book):
    maker, _ = book.submit_limit(1, SELL, 100, 101, 0)
    taker, trades = book.submit_limit(2, BUY, 100, 105, 1)
    assert len(trades) == 1
    tr = trades[0]
    assert tr.price == 101  # maker's price, not the taker's limit
    assert tr.quantity == 100
    assert tr.maker_order_id == maker.order_id and tr.taker_order_id == taker.order_id
    assert tr.aggressor is BUY and tr.buyer_agent_id == 2 and tr.seller_agent_id == 1
    assert taker.quantity == 0 and book.num_resting_orders == 0


def test_partial_fill_remainder_rests(book):
    book.submit_limit(1, SELL, 30, 101, 0)
    taker, trades = book.submit_limit(2, BUY, 100, 101, 1)
    assert [t.quantity for t in trades] == [30]
    assert taker.quantity == 70
    assert book.best_bid() == 101 and book.best_ask() is None
    assert book.volume_at(BUY, 101) == 70


def test_partial_fill_of_maker_keeps_it_at_head(book):
    maker, _ = book.submit_limit(1, SELL, 100, 101, 0)
    book.submit_limit(3, SELL, 100, 101, 1)
    book.submit_market(2, BUY, 40, 2)
    assert maker.quantity == 60
    assert book.queue(SELL, 101)[0] is maker
    assert book.volume_at(SELL, 101) == 160


def test_price_priority_better_price_fills_first(book):
    book.submit_limit(1, SELL, 10, 103, 0)
    book.submit_limit(2, SELL, 10, 101, 1)  # better price, later time
    book.submit_limit(3, SELL, 10, 102, 2)
    _, trades = book.submit_market(9, BUY, 30, 3)
    assert [t.price for t in trades] == [101, 102, 103]
    assert [t.maker_agent_id for t in trades] == [2, 3, 1]


def test_time_priority_fifo_within_level(book):
    ids = [book.submit_limit(agent, BUY, 10, 99, t)[0].order_id for t, agent in enumerate([1, 2, 3])]
    _, trades = book.submit_limit(9, SELL, 25, 99, 10)
    assert [t.maker_order_id for t in trades] == ids
    assert [t.quantity for t in trades] == [10, 10, 5]
    assert book.queue(BUY, 99)[0].order_id == ids[2]
    assert book.volume_at(BUY, 99) == 5


def test_buy_limit_stops_at_limit_price(book):
    book.submit_limit(1, SELL, 10, 101, 0)
    book.submit_limit(2, SELL, 10, 102, 1)
    book.submit_limit(3, SELL, 10, 104, 2)
    taker, trades = book.submit_limit(9, BUY, 50, 102, 3)
    assert [t.price for t in trades] == [101, 102]
    assert taker.quantity == 30
    assert book.best_bid() == 102 and book.best_ask() == 104


def test_sell_limit_sweeps_bids_downwards(book):
    book.submit_limit(1, BUY, 10, 99, 0)
    book.submit_limit(2, BUY, 10, 98, 1)
    book.submit_limit(3, BUY, 10, 97, 2)
    _, trades = book.submit_limit(9, SELL, 25, 98, 3)
    assert [(t.price, t.quantity) for t in trades] == [(99, 10), (98, 10)]
    assert book.best_ask() == 98 and book.volume_at(SELL, 98) == 5
    assert book.best_bid() == 97


def test_market_order_sweeps_and_discards_remainder(book):
    book.submit_limit(1, BUY, 10, 99, 0)
    book.submit_limit(2, BUY, 10, 98, 1)
    order, trades = book.submit_market(9, SELL, 50, 2)
    assert [(t.price, t.quantity) for t in trades] == [(99, 10), (98, 10)]
    assert order.quantity == 30  # unfilled remainder, not resting
    assert order.order_id not in book
    assert book.best_bid() is None and book.best_ask() is None


def test_market_order_on_empty_book(book):
    order, trades = book.submit_market(1, BUY, 10, 0)
    assert trades == [] and order.quantity == 10 and book.num_resting_orders == 0


def test_self_trade_is_allowed_and_recorded(book):
    book.submit_limit(1, SELL, 10, 100, 0)
    _, trades = book.submit_limit(1, BUY, 10, 100, 1)
    assert len(trades) == 1 and trades[0].maker_agent_id == trades[0].taker_agent_id == 1


# ----------------------------------------------------------------- cancel
def test_cancel_removes_order_and_empty_level(book):
    order, _ = book.submit_limit(1, BUY, 10, 99, 0)
    assert book.cancel(order.order_id) is order
    assert book.best_bid() is None and order.order_id not in book
    assert book.cancel(order.order_id) is None  # second cancel is a no-op


def test_cancel_middle_of_queue_preserves_others_order(book):
    a, _ = book.submit_limit(1, BUY, 10, 99, 0)
    b, _ = book.submit_limit(2, BUY, 10, 99, 1)
    c, _ = book.submit_limit(3, BUY, 10, 99, 2)
    book.cancel(b.order_id)
    assert [o.order_id for o in book.queue(BUY, 99)] == [a.order_id, c.order_id]
    assert book.volume_at(BUY, 99) == 20


def test_cancel_unknown_or_filled_order(book):
    assert book.cancel(12345) is None
    maker, _ = book.submit_limit(1, SELL, 10, 101, 0)
    book.submit_market(2, BUY, 10, 1)
    assert book.cancel(maker.order_id) is None


# ----------------------------------------------------------------- modify
def test_modify_reduce_quantity_keeps_priority(book):
    a, _ = book.submit_limit(1, BUY, 10, 99, 0)
    b, _ = book.submit_limit(2, BUY, 10, 99, 1)
    order, trades = book.modify(a.order_id, time=5, new_quantity=4)
    assert trades == [] and order is a and a.quantity == 4 and a.entry_time == 0
    assert book.queue(BUY, 99)[0] is a
    assert book.volume_at(BUY, 99) == 14
    _, trades = book.submit_market(9, SELL, 4, 6)
    assert trades[0].maker_order_id == a.order_id
    assert book.queue(BUY, 99) == [b]


def test_modify_increase_quantity_loses_priority(book):
    a, _ = book.submit_limit(1, BUY, 10, 99, 0)
    b, _ = book.submit_limit(2, BUY, 10, 99, 1)
    book.modify(a.order_id, time=5, new_quantity=15)
    assert [o.order_id for o in book.queue(BUY, 99)] == [b.order_id, a.order_id]
    assert a.entry_time == 5 and book.volume_at(BUY, 99) == 25


def test_modify_price_moves_order_and_loses_priority(book):
    a, _ = book.submit_limit(1, BUY, 10, 99, 0)
    b, _ = book.submit_limit(2, BUY, 10, 98, 1)
    book.modify(a.order_id, time=5, new_price=98)
    assert book.best_bid() == 98
    assert [o.order_id for o in book.queue(BUY, 98)] == [b.order_id, a.order_id]
    assert book.volume_at(BUY, 99) == 0


def test_modify_into_crossing_price_executes(book):
    book.submit_limit(1, SELL, 10, 101, 0)
    a, _ = book.submit_limit(2, BUY, 15, 99, 1)
    order, trades = book.modify(a.order_id, time=2, new_price=101)
    assert [(t.price, t.quantity, t.taker_order_id) for t in trades] == [(101, 10, a.order_id)]
    assert order.quantity == 5 and book.best_bid() == 101 and book.best_ask() is None


def test_modify_to_zero_cancels(book):
    a, _ = book.submit_limit(1, BUY, 10, 99, 0)
    order, _ = book.modify(a.order_id, time=1, new_quantity=0)
    assert order.quantity == 0 and a.order_id not in book and book.best_bid() is None


def test_modify_unknown_order_returns_none(book):
    assert book.modify(999, time=0, new_quantity=5) == (None, [])


# ------------------------------------------------------------- validation
@pytest.mark.parametrize("qty", [0, -5, 1.5, True])
def test_invalid_quantity_rejected(book, qty):
    with pytest.raises(InvalidOrderError):
        book.submit_limit(1, BUY, qty, 100, 0)


def test_price_must_be_on_tick():
    book = OrderBook(tick_size=5)
    book.submit_limit(1, BUY, 10, 100, 0)
    with pytest.raises(InvalidOrderError):
        book.submit_limit(1, BUY, 10, 101, 0)
    with pytest.raises(InvalidOrderError):
        book.submit_limit(1, BUY, 10, 0, 0)


# --------------------------------------------- randomised reference check
class ReferenceBook:
    """Brute-force price-time priority matcher used as an oracle in the fuzz test."""

    def __init__(self) -> None:
        self.orders: dict[int, list] = {}  # id -> [side, price, qty, seq]
        self.seq = 0

    def _next_seq(self) -> int:
        self.seq += 1
        return self.seq

    def match(self, oid: int, side: Side, qty: int, limit: int | None):
        trades = []
        while qty > 0:
            contra = [
                (i, o) for i, o in self.orders.items()
                if o[0] is side.opposite and (
                    limit is None or (o[1] <= limit if side is BUY else o[1] >= limit)
                )
            ]
            if not contra:
                break
            key = (lambda x: (x[1][1], x[1][3])) if side is BUY else (lambda x: (-x[1][1], x[1][3]))
            mid, mo = min(contra, key=key)
            q = min(qty, mo[2])
            trades.append((mid, oid, mo[1], q))
            mo[2] -= q
            qty -= q
            if mo[2] == 0:
                del self.orders[mid]
        return trades, qty

    def limit(self, oid, side, qty, price):
        trades, rem = self.match(oid, side, qty, price)
        if rem > 0:
            self.orders[oid] = [side, price, rem, self._next_seq()]
        return trades

    def market(self, oid, side, qty):
        return self.match(oid, side, qty, None)[0]

    def cancel(self, oid):
        return self.orders.pop(oid, None) is not None

    def modify(self, oid, new_qty, new_price):
        o = self.orders.get(oid)
        if o is None:
            return []
        if new_qty == 0:
            del self.orders[oid]
            return []
        if new_price == o[1] and new_qty <= o[2]:
            o[2] = new_qty
            return []
        side = o[0]
        del self.orders[oid]
        return self.limit(oid, side, new_qty, new_price)

    def depth(self, side):
        agg: dict[int, int] = {}
        for o in self.orders.values():
            if o[0] is side:
                agg[o[1]] = agg.get(o[1], 0) + o[2]
        return sorted(agg.items(), reverse=(side is BUY))


@pytest.mark.parametrize("seed", range(5))
def test_matches_bruteforce_reference(seed):
    rng = np.random.default_rng(seed)
    book, ref = OrderBook(tick_size=1), ReferenceBook()
    live: list[int] = []
    for t in range(1500):
        u = rng.random()
        if u < 0.55 or not live:
            side = BUY if rng.random() < 0.5 else SELL
            qty, price = int(rng.integers(1, 50)), int(rng.integers(90, 111))
            order, trades = book.submit_limit(int(rng.integers(0, 5)), side, qty, price, t)
            expected = ref.limit(order.order_id, side, qty, price)
            if order.quantity > 0:
                live.append(order.order_id)
        elif u < 0.7:
            side = BUY if rng.random() < 0.5 else SELL
            qty = int(rng.integers(1, 80))
            order, trades = book.submit_market(0, side, qty, t)
            expected = ref.market(order.order_id, side, qty)
        elif u < 0.85:
            oid = live.pop(int(rng.integers(0, len(live))))
            assert (book.cancel(oid) is not None) == ref.cancel(oid)
            trades, expected = [], []
        else:
            oid = live[int(rng.integers(0, len(live)))]
            new_qty = int(rng.integers(0, 50))
            new_price = int(rng.integers(90, 111)) if rng.random() < 0.5 else None
            ref_price = new_price
            if ref_price is None and oid in ref.orders:
                ref_price = ref.orders[oid][1]
            _, trades = book.modify(oid, t, new_quantity=new_qty, new_price=new_price)
            expected = ref.modify(oid, new_qty, ref_price)
        got = [(tr.maker_order_id, tr.taker_order_id, tr.price, tr.quantity) for tr in trades]
        assert got == expected, f"step {t}"
        live = [oid for oid in live if oid in book]
        bids, asks = book.depth(1000)
        assert bids == ref.depth(BUY) and asks == ref.depth(SELL)
        if bids and asks:
            assert bids[0][0] < asks[0][0], "book must never be crossed"

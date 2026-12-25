"""Benign institutional traders that look superficially like manipulators.

They are *hard negatives* for the Milestone 3 detector. They are not part of the
calibrated background market (``SimulationConfig`` does not create them); the
defender episode generator adds them so a detector cannot score accounts from
shortcuts such as "posts large orders" or "cancels a lot":

- ``LargePassiveTrader`` rests large orders (often 10-100x a typical order)
  away from the touch, re-prices them when the market drifts, and cancels them
  after a random lifetime (sometimes only seconds). It never trades on the
  other side to exploit them.
- ``ExecutionAlgoAgent`` works a large parent order with small child limit
  orders pegged to the same-side touch. It cancels and replaces every few
  seconds (very high order-to-trade and cancel ratios) and catches up with
  market orders when behind schedule. All its trades are on one side per parent.

Both can re-peg with ``modify`` instead of cancel-and-replace (``repeg_with_modify``),
and ``ModifyingMarketMaker`` amends its ladder in place. Real execution algorithms
and market makers routinely amend orders; without such benign amenders the scripted
layering agent was the only account that ever modified an order, so the modify count
alone identified it (Milestone 5 shortcut finding). The defender episodes switch the
option on for a random share of these agents.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.simulator.agents.base import TradingAgent, lognormal_size
from src.simulator.agents.market_maker import MarketMakerAgent
from src.simulator.exchange import NS_PER_SECOND, Exchange
from src.simulator.orders import Side


@dataclass
class LargePassiveConfig:
    start_s: float = 0.0
    wake_mean_s: float = 15.0
    size_median: float = 1_500.0
    size_sigma: float = 0.6
    max_size: int = 8_000
    min_offset_ticks: int = 1
    max_offset_ticks: int = 6
    lifetime_median_s: float = 90.0
    lifetime_sigma: float = 1.0
    reprice_ticks: int = 8
    side_flip_prob: float = 0.2
    take_prob: float = 0.1
    take_size_median: float = 100.0
    max_inventory: int = 30_000
    repeg_with_modify: bool = False  # True: re-price a drifted order with modify (expiry still cancels)


class LargePassiveTrader(TradingAgent):
    """Rests one large limit order at a time on its current side of interest."""

    agent_type = "large_passive"

    def __init__(self, name: str, rng: np.random.Generator, exchange: Exchange, cfg: LargePassiveConfig) -> None:
        super().__init__(name, rng, exchange, wake_mean_s=cfg.wake_mean_s)
        self.cfg = cfg
        self.side = Side.BUY if rng.random() < 0.5 else Side.SELL
        self._expiry: dict[int, int] = {}

    def kernel_starting(self, start_time: int) -> None:
        self.set_wakeup(start_time + int(self.cfg.start_s * NS_PER_SECOND) + 1)

    def wakeup(self, current_time: int) -> None:
        cfg, tick = self.cfg, self.market.tick_size
        touch = self.market.best_bid() if self.side is Side.BUY else self.market.best_ask()
        for order_id, order in list(self.open_orders.items()):
            drift = abs(order.price - touch) // tick if touch is not None else 0
            expired = current_time >= self._expiry.get(order_id, 0)
            if not expired and drift > cfg.reprice_ticks and cfg.repeg_with_modify and order.side is self.side:
                offset = int(self.rng.integers(cfg.min_offset_ticks, cfg.max_offset_ticks + 1)) * tick
                price = touch - offset if self.side is Side.BUY else touch + offset
                if price > 0 and self.modify_order(order_id, new_price=price):
                    continue
            if expired or drift > cfg.reprice_ticks:
                self.cancel_order(order_id)
                self._expiry.pop(order_id, None)
        if not self.open_orders and touch is not None:
            if self.rng.random() < cfg.side_flip_prob:
                self.side = self.side.opposite
                touch = self.market.best_bid() if self.side is Side.BUY else self.market.best_ask()
            if touch is not None:
                offset = int(self.rng.integers(cfg.min_offset_ticks, cfg.max_offset_ticks + 1)) * tick
                price = touch - offset if self.side is Side.BUY else touch + offset
                size = self.capped_quantity(
                    self.side, lognormal_size(self.rng, cfg.size_median, cfg.size_sigma, cfg.max_size),
                    cfg.max_inventory,
                )
                if size > 0 and price > 0:
                    order = self.place_limit_order(self.side, size, price)
                    if order.quantity > 0:
                        life = cfg.lifetime_median_s * np.exp(cfg.lifetime_sigma * self.rng.standard_normal())
                        self._expiry[order.order_id] = current_time + int(life * NS_PER_SECOND)
        if self.rng.random() < cfg.take_prob:
            size = self.capped_quantity(
                self.side, lognormal_size(self.rng, cfg.take_size_median, 0.5, cfg.max_size), cfg.max_inventory
            )
            if size > 0:
                self.place_market_order(self.side, size)
        self.schedule_next_wakeup()


@dataclass
class ExecutionAlgoConfig:
    start_s: float = 0.0
    parent_size_median: float = 8_000.0
    parent_size_sigma: float = 0.5
    horizon_s: float = 900.0
    child_interval_s: float = 4.0
    child_size_median: float = 100.0
    child_size_sigma: float = 0.5
    catchup_fraction: float = 0.1
    pause_s: float = 60.0
    max_size: int = 5_000
    repeg_with_modify: bool = False  # True: amend the resting child (price and size) instead of cancel-replace


class ExecutionAlgoAgent(TradingAgent):
    """Schedule-driven (TWAP-like) execution of successive parent orders."""

    agent_type = "execution_algo"

    def __init__(self, name: str, rng: np.random.Generator, exchange: Exchange, cfg: ExecutionAlgoConfig) -> None:
        super().__init__(name, rng, exchange, wake_mean_s=cfg.child_interval_s)
        self.cfg = cfg
        self.side = Side.BUY
        self.parent = 0
        self.done = 0
        self._parent_start = 0
        self._paused_until = 0
        self.parents_completed = 0

    def kernel_starting(self, start_time: int) -> None:
        self._paused_until = start_time + int(self.cfg.start_s * NS_PER_SECOND) + 1
        self.set_wakeup(self._paused_until)

    def on_fill(self, order_id: int, side: Side, price: int, quantity: int, time: int) -> None:
        super().on_fill(order_id, side, price, quantity, time)
        if side is self.side:
            self.done += quantity

    def _new_parent(self, now: int) -> None:
        cfg = self.cfg
        self.side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
        self.parent = max(1, int(round(cfg.parent_size_median * np.exp(cfg.parent_size_sigma * self.rng.standard_normal()))))
        self.done = 0
        self._parent_start = now

    def wakeup(self, current_time: int) -> None:
        cfg = self.cfg
        if not cfg.repeg_with_modify:
            self.cancel_all_orders()
        if current_time < self._paused_until:
            self.cancel_all_orders()
            self.set_wakeup(self._paused_until)
            return
        if self.parent == 0:
            self._new_parent(current_time)
        elapsed = (current_time - self._parent_start) / NS_PER_SECOND
        remaining = self.parent - self.done
        if remaining <= 0 or elapsed >= cfg.horizon_s:
            self.cancel_all_orders()
            self.parents_completed += remaining <= 0
            self.parent = 0
            self._paused_until = current_time + int(cfg.pause_s * NS_PER_SECOND)
            self.set_wakeup(self._paused_until)
            return
        child = min(remaining, lognormal_size(self.rng, cfg.child_size_median, cfg.child_size_sigma, cfg.max_size))
        behind = self.parent * min(1.0, elapsed / cfg.horizon_s) - self.done
        if behind > cfg.catchup_fraction * self.parent:
            self.cancel_all_orders()
            self.place_market_order(self.side, min(remaining, 2 * child))
        else:
            touch = self.market.best_bid() if self.side is Side.BUY else self.market.best_ask()
            if touch is not None:
                self._work_child(child, touch)
        self.schedule_next_wakeup()

    def _work_child(self, child: int, price: int) -> None:
        """Rest ``child`` at ``price``: amend the resting child if re-pegging with modify, else place a new one."""
        resting = [oid for oid, o in self.open_orders.items() if o.side is self.side]
        for oid in [oid for oid, o in self.open_orders.items() if o.side is not self.side] + resting[1:]:
            self.cancel_order(oid)
        if resting:
            order = self.open_orders[resting[0]]
            if order.price == price and order.quantity == child:
                return
            if self.modify_order(resting[0], new_quantity=child, new_price=price):
                return
            self.cancel_order(resting[0])
        self.place_limit_order(self.side, child, price)


class ModifyingMarketMaker(MarketMakerAgent):
    """``MarketMakerAgent`` that amends its ladder in place instead of cancelling and re-quoting.

    Each wakeup it computes the same target ladder (``quote_prices``), then moves its resting
    quotes there with ``modify`` (price and size), cancels surplus levels and adds missing ones.
    Unlike the base agent it does not pull its quotes first, so the book it reads includes them;
    the quote never crosses the best opposite price either way. A benign hard negative (not in
    the calibrated market), so ``agent_type`` stays ``market_maker``.
    """

    def wakeup(self, current_time: int) -> None:
        bids, asks = self.quote_prices()
        size = self.level_size()
        cap = self.cfg.max_inventory
        targets = {Side.BUY: bids if self.holdings < cap else [], Side.SELL: asks if self.holdings > -cap else []}
        for side, want in targets.items():
            mine = sorted((o for o in self.open_orders.values() if o.side is side),
                          key=lambda o: -o.price if side is Side.BUY else o.price)
            for i, order in enumerate(mine):
                if i >= len(want):
                    self.cancel_order(order.order_id)
                elif order.price != want[i] or order.quantity != size:
                    if not self.modify_order(order.order_id, new_quantity=size, new_price=want[i]):
                        self.cancel_order(order.order_id)
            for price in want[len(mine):]:
                self.place_limit_order(side, size, price)
        self.schedule_next_wakeup()

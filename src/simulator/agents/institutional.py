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
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.simulator.agents.base import TradingAgent, lognormal_size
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
            if current_time >= self._expiry.get(order_id, 0) or drift > cfg.reprice_ticks:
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
        self.cancel_all_orders()
        if current_time < self._paused_until:
            self.set_wakeup(self._paused_until)
            return
        if self.parent == 0:
            self._new_parent(current_time)
        elapsed = (current_time - self._parent_start) / NS_PER_SECOND
        remaining = self.parent - self.done
        if remaining <= 0 or elapsed >= cfg.horizon_s:
            self.parents_completed += remaining <= 0
            self.parent = 0
            self._paused_until = current_time + int(cfg.pause_s * NS_PER_SECOND)
            self.set_wakeup(self._paused_until)
            return
        child = min(remaining, lognormal_size(self.rng, cfg.child_size_median, cfg.child_size_sigma, cfg.max_size))
        behind = self.parent * min(1.0, elapsed / cfg.horizon_s) - self.done
        if behind > cfg.catchup_fraction * self.parent:
            self.place_market_order(self.side, min(remaining, 2 * child))
        else:
            touch = self.market.best_bid() if self.side is Side.BUY else self.market.best_ask()
            if touch is not None:
                self.place_limit_order(self.side, child, touch)
        self.schedule_next_wakeup()

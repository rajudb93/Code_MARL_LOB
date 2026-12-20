"""The trading agent controlled by a reinforcement-learning policy.

It obeys the same isolation rules as every background trader: it reads only
``self.market`` (``PublicMarketView``) and its own state, and acts only
through ``place_*`` / ``cancel_*``. It schedules no wakeups of its own. The
Gymnasium environment calls ``apply`` at each decision time, right after the
kernel has processed every event up to that time.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.simulator.agents.base import TradingAgent
from src.simulator.exchange import NS_PER_SECOND, Exchange
from src.simulator.orders import Side

if TYPE_CHECKING:
    from src.attackers.rl_env import AttackerEnvConfig

MID_HISTORY = 31  # mid prices kept for the 1/5/30-step changes


class RLAttackerAgent(TradingAgent):
    """Policy-driven trader. ``manipulative`` follows ``allow_cancel`` (the adversary role).

    Whether the learned behaviour is actually manipulative is what the H1
    diagnostics measure. The label only marks which account the defender
    should treat as the adversary.
    """

    agent_type = "rl_attacker"

    def __init__(self, name: str, rng: np.random.Generator, exchange: Exchange, cfg: AttackerEnvConfig) -> None:
        super().__init__(name, rng, exchange)
        self.cfg = cfg
        self.manipulative = cfg.allow_cancel
        if not cfg.allow_cancel:
            self.agent_type = "rl_no_cancel"
        self._mids: list[float] = []
        self._tape_index = 0
        self._flow: list[tuple[int, int]] = []  # (time, signed volume) of recent public trades
        self.actions: list[tuple[int, int, int, int]] = []  # (time, order, size, cancel)
        self.limit_orders: list[tuple[int, int, int, int, int]] = []  # (time, order id, side, offset, size)

    def kernel_starting(self, start_time: int) -> None:
        """No self-scheduled wakeups: the environment drives this agent."""

    def begin(self) -> None:
        self._tape_index = self.market.num_trades
        self._record_mid()

    # ----------------------------------------------------------------- acting
    def apply(self, order_action: int, size_action: int, cancel_action: int) -> None:
        cfg = self.cfg
        self.actions.append((self.current_time, order_action, size_action, cancel_action))
        if cancel_action in (1, 3):
            self._cancel_side(Side.BUY)
        if cancel_action in (2, 3):
            self._cancel_side(Side.SELL)
        if order_action == 1:
            self._market(Side.BUY, cfg.trade_size)
        elif order_action == 2:
            self._market(Side.SELL, cfg.trade_size)
        elif order_action >= 3:
            k = order_action - 3
            levels = cfg.max_offset_ticks + 1
            side = Side.BUY if k < levels else Side.SELL
            offset = k % levels
            size = cfg.large_size if size_action == 1 else cfg.small_size
            self._limit(side, offset, size)

    def _cancel_side(self, side: Side) -> None:
        for order_id, order in list(self.open_orders.items()):
            if order.side is side:
                self.cancel_order(order_id)

    def _room(self, side: Side) -> int:
        resting = sum(o.quantity for o in self.open_orders.values() if o.side is side)
        return max(0, self.cfg.max_inventory - int(side) * self.holdings - resting)

    def _market(self, side: Side, size: int) -> None:
        qty = min(size, max(0, self.cfg.max_inventory - int(side) * self.holdings))
        if qty > 0:
            self.place_market_order(side, qty)

    def _limit(self, side: Side, offset: int, size: int) -> None:
        if len(self.open_orders) >= self.cfg.max_open_orders:
            return
        tick = self.market.tick_size
        if side is Side.BUY:
            touch = self.market.best_bid()
            price = None if touch is None else touch - offset * tick
        else:
            touch = self.market.best_ask()
            price = None if touch is None else touch + offset * tick
        qty = min(size, self._room(side))
        if price is None or price <= 0 or qty <= 0:
            return
        order = self.place_limit_order(side, qty, price)
        self.limit_orders.append((self.current_time, order.order_id, int(side), offset, qty))

    def flatten(self) -> None:
        """End of episode: pull resting orders (if allowed) and close the position at market."""
        if self.cfg.allow_cancel:
            self.cancel_all_orders()
        if self.holdings:
            side = Side.SELL if self.holdings > 0 else Side.BUY
            self.place_market_order(side, abs(self.holdings))

    # ------------------------------------------------------------- observing
    def _record_mid(self) -> None:
        mid = self.market.reference_price()
        if mid is not None:
            self._mids.append(mid)
            del self._mids[:-MID_HISTORY]

    def _update_flow(self) -> None:
        now = self.current_time
        for t, _, qty, aggressor in self.market.trades_since(self._tape_index):
            self._flow.append((t, aggressor * qty))
        self._tape_index = self.market.num_trades
        cutoff = now - 5 * NS_PER_SECOND
        self._flow = [x for x in self._flow if x[0] > cutoff]

    def observation(self, step: int) -> np.ndarray:
        cfg, m = self.cfg, self.market
        self._record_mid()
        self._update_flow()
        tick = m.tick_size
        bids, asks = m.depth(5)
        b5, a5 = sum(v for _, v in bids), sum(v for _, v in asks)
        b1 = bids[0][1] if bids else 0
        a1 = asks[0][1] if asks else 0

        def change(lag: int) -> float:
            if len(self._mids) <= lag:
                return 0.0
            return float(np.clip((self._mids[-1] - self._mids[-1 - lag]) / tick, -20, 20) / 10)

        flow_signed = sum(v for _, v in self._flow)
        flow_total = sum(abs(v) for _, v in self._flow)
        own = {Side.BUY: [], Side.SELL: []}
        for o in self.open_orders.values():
            own[o.side].append(o)
        best_bid, best_ask = m.best_bid(), m.best_ask()

        def distance(side: Side) -> float:
            touch = best_bid if side is Side.BUY else best_ask
            if not own[side] or touch is None:
                return -1.0
            best = max(o.price for o in own[side]) if side is Side.BUY else min(o.price for o in own[side])
            return float(np.clip(int(side) * (touch - best) / tick, 0, 10) / max(cfg.max_offset_ticks, 1))

        spread = m.spread()
        obs = [
            (b5 - a5) / (b5 + a5) if b5 + a5 else 0.0,
            (b1 - a1) / (b1 + a1) if b1 + a1 else 0.0,
            min(spread / tick, 10) / 10 if spread is not None else 1.0,
            np.log1p(b5) / 10,
            np.log1p(a5) / 10,
            change(1), change(5), change(30),
            min(m.volatility_ratio(), 5.0),
            flow_signed / (flow_total + 1.0),
            self.holdings / cfg.max_inventory,
            np.log1p(sum(o.quantity for o in own[Side.BUY])) / 10,
            np.log1p(sum(o.quantity for o in own[Side.SELL])) / 10,
            distance(Side.BUY),
            distance(Side.SELL),
            1.0 - step / cfg.num_steps,
        ]
        return np.asarray(obs, dtype=np.float32)

    def summary(self) -> dict[str, float]:
        return {
            "orders": self.num_orders,
            "cancels": self.num_cancels,
            "fills": self.num_fills,
            "volume": self.volume_traded,
            "limit_orders": len(self.limit_orders),
        }

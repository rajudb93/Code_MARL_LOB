"""Hand-coded (scripted) manipulation strategies.

In Milestone 1 the ``ScriptedSpoofer`` is a *positive control*: it shows that
the background market can be moved by non-bona-fide displayed liquidity, so a
learning attacker could, in principle, discover spoofing (H1 is not ruled out
by construction). Later milestones reuse scripted attackers as known or
held-out attacker types for the detector.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.simulator.agents.base import TradingAgent
from src.simulator.exchange import NS_PER_SECOND, Exchange
from src.simulator.orders import Side


@dataclass
class SpooferConfig:
    """Parameters of the scripted spoofing cycle.

    Every ``period_s`` seconds the spoofer makes one genuine trade of
    ``trade_size`` shares, alternating buy and sell so its inventory stays flat.
    ``lead_s`` seconds before each genuine trade it rests ``bait_levels`` orders
    of ``bait_size`` shares on the *opposite* side, starting
    ``bait_offset_ticks`` behind the best price (so they are unlikely to fill).
    It cancels the bait and then trades at the same instant. With
    ``use_bait=False`` it is the control: identical genuine trades, no bait.
    """

    start_s: float = 600.0
    period_s: float = 30.0
    lead_s: float = 3.0
    trade_size: int = 100
    bait_levels: int = 3
    bait_size: int = 1_000
    bait_offset_ticks: int = 1
    use_bait: bool = True


class ScriptedSpoofer(TradingAgent):
    agent_type = "spoofer"

    def __init__(self, name: str, rng: np.random.Generator, exchange: Exchange, cfg: SpooferConfig) -> None:
        if not 0 < cfg.lead_s < cfg.period_s:
            raise ValueError("need 0 < lead_s < period_s")
        super().__init__(name, rng, exchange)
        self.cfg = cfg
        self.next_side = Side.BUY
        self._baiting = True  # next wakeup places bait (True) or executes (False)
        self._bait_ids: list[int] = []
        self._reference_mid: float | None = None
        self._executing = False
        self.executions: list[tuple[int, int, int, int, float]] = []  # (time, side, price, qty, ref mid)
        self.bait_filled = 0
        self.bait_placed = 0

    def kernel_starting(self, start_time: int) -> None:
        self.set_wakeup(start_time + int(self.cfg.start_s * NS_PER_SECOND))

    def wakeup(self, current_time: int) -> None:
        cfg = self.cfg
        if self._baiting:
            self._reference_mid = self.market.reference_price()
            if cfg.use_bait:
                self._place_bait()
            self._baiting = False
            self.set_wakeup(current_time + int(cfg.lead_s * NS_PER_SECOND))
        else:
            for order_id in self._bait_ids:
                self.cancel_order(order_id)
            self._bait_ids = []
            self._executing = True
            self.place_market_order(self.next_side, cfg.trade_size)
            self._executing = False
            self.next_side = self.next_side.opposite
            self._baiting = True
            self.set_wakeup(current_time + int((cfg.period_s - cfg.lead_s) * NS_PER_SECOND))

    def _place_bait(self) -> None:
        """Bait sits on the side opposite to the coming genuine trade."""
        cfg, tick = self.cfg, self.market.tick_size
        if self.next_side is Side.SELL:  # make the book look bid-heavy, then sell
            anchor = self.market.best_bid()
            if anchor is None:
                return
            prices = [anchor - (cfg.bait_offset_ticks + i) * tick for i in range(cfg.bait_levels)]
            bait_side = Side.BUY
        else:  # make the book look ask-heavy, then buy
            anchor = self.market.best_ask()
            if anchor is None:
                return
            prices = [anchor + (cfg.bait_offset_ticks + i) * tick for i in range(cfg.bait_levels)]
            bait_side = Side.SELL
        for price in prices:
            if price > 0:
                order = self.place_limit_order(bait_side, cfg.bait_size, price)
                self.bait_placed += cfg.bait_size
                if order.quantity > 0:
                    self._bait_ids.append(order.order_id)

    def on_fill(self, order_id: int, side: Side, price: int, quantity: int, time: int) -> None:
        super().on_fill(order_id, side, price, quantity, time)
        if self._executing:
            self.executions.append((time, int(side), price, quantity, self._reference_mid or float(price)))
        else:
            self.bait_filled += quantity

    def execution_edge(self) -> float:
        """Mean price improvement (cents/share) of genuine trades vs the mid at bait time.

        Positive means sells filled above, and buys below, the pre-bait mid.
        """
        if not self.executions:
            return float("nan")
        num = sum(-side * (price - ref) * qty for _, side, price, qty, ref in self.executions)
        return num / sum(qty for *_, qty, _ in self.executions)

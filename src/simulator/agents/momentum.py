"""Trend-following momentum trader."""

from __future__ import annotations

from collections import deque

import numpy as np

from src.simulator.agents.base import TradingAgent, lognormal_size
from src.simulator.config import MomentumAgentConfig
from src.simulator.exchange import Exchange
from src.simulator.orders import Side


class MomentumAgent(TradingAgent):
    """Compares short and long moving averages of the mid prices it has observed.

    When the relative gap ``(short - long) / long`` exceeds ``threshold`` it buys
    (sells when below ``-threshold``), using a market order with probability
    ``market_order_prob`` or else a marketable limit order at the best opposite
    price. Order size grows with signal strength up to ``max_signal_multiple``.
    """

    agent_type = "momentum"

    def __init__(
        self, name: str, rng: np.random.Generator, exchange: Exchange, cfg: MomentumAgentConfig
    ) -> None:
        if not 0 < cfg.short_window < cfg.long_window:
            raise ValueError("need 0 < short_window < long_window")
        super().__init__(
            name, rng, exchange, wake_mean_s=cfg.wake_mean_s, attention_beta=cfg.attention_beta
        )
        self.cfg = cfg
        self.history: deque[float] = deque(maxlen=cfg.long_window)

    def signal(self) -> float | None:
        cfg = self.cfg
        if len(self.history) < cfg.long_window:
            return None
        values = list(self.history)
        long_ma = sum(values) / len(values)
        short_ma = sum(values[-cfg.short_window:]) / cfg.short_window
        return (short_ma - long_ma) / long_ma

    def wakeup(self, current_time: int) -> None:
        self.cancel_all_orders()
        mid = self.market.reference_price()
        if mid is not None:
            self.history.append(mid)
            self._trade()
        self.schedule_next_wakeup()

    def _trade(self) -> None:
        cfg = self.cfg
        sig = self.signal()
        if sig is None or abs(sig) < cfg.threshold:
            return
        side = Side.BUY if sig > 0 else Side.SELL
        strength = min(abs(sig) / cfg.threshold, cfg.max_signal_multiple)
        size = self.capped_quantity(
            side,
            lognormal_size(self.rng, cfg.size_median * strength, cfg.size_sigma, cfg.max_size),
            cfg.max_inventory,
        )
        if size == 0:
            return
        if self.rng.random() < cfg.market_order_prob:
            self.place_market_order(side, size)
            return
        price = self.market.best_ask() if side is Side.BUY else self.market.best_bid()
        if price is not None:
            self.place_limit_order(side, size, price)

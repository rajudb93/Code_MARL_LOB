"""Zero-intelligence noise trader."""

from __future__ import annotations

import numpy as np

from src.simulator.agents.base import TradingAgent, lognormal_size
from src.simulator.config import NoiseAgentConfig
from src.simulator.exchange import NS_PER_SECOND, Exchange
from src.simulator.orders import Side


class NoiseAgent(TradingAgent):
    """Trades in a random direction with no information.

    At each wakeup it cancels its stale orders, then either sends a market order
    (probability ``market_order_prob``) or posts a limit order. Limit orders sit
    a geometrically distributed number of ticks behind the same-side best price,
    or occasionally improve the price inside the spread. Arrival intensity rises
    with recent volatility (``attention_beta``).
    """

    agent_type = "noise"

    def __init__(self, name: str, rng: np.random.Generator, exchange: Exchange, cfg: NoiseAgentConfig) -> None:
        super().__init__(
            name, rng, exchange, wake_mean_s=cfg.wake_mean_s, attention_beta=cfg.attention_beta
        )
        self.cfg = cfg
        self._lifetime_ns = int(cfg.order_lifetime_s * NS_PER_SECOND)
        self._geom_p = 1.0 / (1.0 + cfg.limit_offset_mean_ticks)

    def wakeup(self, current_time: int) -> None:
        self._cancel_stale(current_time)
        cfg = self.cfg
        side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
        size = lognormal_size(self.rng, cfg.size_median, cfg.size_sigma, cfg.max_size)
        if self.rng.random() < cfg.market_order_prob:
            self.place_market_order(side, size)
        else:
            price = self._limit_price(side)
            if price is not None:
                self.place_limit_order(side, size, price)
        self.schedule_next_wakeup()

    def _cancel_stale(self, now: int) -> None:
        for order_id, order in list(self.open_orders.items()):
            if now - order.entry_time >= self._lifetime_ns:
                self.cancel_order(order_id)

    def _limit_price(self, side: Side) -> int | None:
        ex = self.market
        tick = ex.tick_size
        bid, ask = ex.best_bid(), ex.best_ask()
        ref = ex.reference_price()
        if ref is None:
            return None
        offset = int(self.rng.geometric(self._geom_p)) - 1  # 0, 1, 2, ... ticks
        if side is Side.BUY:
            anchor = bid if bid is not None else self.tick_round(ref - tick, side_up=False)
            if ask is not None and ask - (bid or ask) > tick and self.rng.random() < self.cfg.inside_spread_prob:
                price = anchor + tick * int(self.rng.integers(1, (ask - anchor) // tick))
            else:
                price = anchor - offset * tick
            if ask is not None:
                price = min(price, ask - tick)
        else:
            anchor = ask if ask is not None else self.tick_round(ref + tick, side_up=True)
            if bid is not None and (ask or bid) - bid > tick and self.rng.random() < self.cfg.inside_spread_prob:
                price = anchor - tick * int(self.rng.integers(1, (anchor - bid) // tick))
            else:
                price = anchor + offset * tick
            if bid is not None:
                price = max(price, bid + tick)
        return price if price > 0 else None

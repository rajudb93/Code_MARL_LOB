"""Inventory-aware, volatility-aware ladder market maker."""

from __future__ import annotations

import math

import numpy as np

from src.simulator.agents.base import TradingAgent
from src.simulator.config import MarketMakerConfig
from src.simulator.exchange import Exchange
from src.simulator.orders import Side


class MarketMakerAgent(TradingAgent):
    """Quotes a ladder of ``num_levels`` bids and asks around the mid price.

    At each wakeup it cancels its quotes and reads the book without them. The
    quote centre is the remaining mid price (or the last trade or initial price),
    shifted towards the side with more resting depth by up to
    ``imbalance_skew_ticks`` (top-``imbalance_levels`` depth imbalance, which
    predicts short-term price moves; this is what makes the market spoofable),
    and against inventory by up to ``inventory_skew_ticks``. The half-spread
    widens, and level sizes shrink, when the short/long volatility ratio is
    above 1. It stops quoting the side that would push inventory past
    ``max_inventory``, and never crosses other traders' best prices.
    """

    agent_type = "market_maker"
    registered_market_maker = True

    def __init__(self, name: str, rng: np.random.Generator, exchange: Exchange, cfg: MarketMakerConfig) -> None:
        super().__init__(name, rng, exchange, wake_mean_s=cfg.wake_mean_s)
        self.cfg = cfg

    def kernel_starting(self, start_time: int) -> None:
        # Quote immediately so the book has liquidity from the first event.
        self.set_wakeup(start_time)

    def wakeup(self, current_time: int) -> None:
        self.cancel_all_orders()
        self._quote()
        self.schedule_next_wakeup()

    def quote_prices(self) -> tuple[list[int], list[int]]:
        """Bid and ask ladder prices (best first) for the current market state."""
        cfg, ex = self.cfg, self.market
        tick = ex.tick_size
        ref = ex.reference_price()
        if ref is None:
            return [], []
        vol_excess = max(0.0, ex.volatility_ratio() - 1.0)
        spread_mult = min(1.0 + cfg.vol_spread_sensitivity * vol_excess, cfg.max_spread_multiple)
        half_spread = max(cfg.base_half_spread_ticks * spread_mult, 0.5) * tick
        inv_frac = max(-1.0, min(1.0, self.holdings / cfg.max_inventory))
        imbalance = ex.imbalance(cfg.imbalance_levels) if cfg.imbalance_skew_ticks else 0.0
        centre = ref + (imbalance * cfg.imbalance_skew_ticks - inv_frac * cfg.inventory_skew_ticks) * tick
        best_bid = self.tick_round(centre - half_spread, side_up=False)
        best_ask = self.tick_round(centre + half_spread, side_up=True)
        if best_ask <= best_bid:
            best_ask = best_bid + tick
        other_bid, other_ask = ex.best_bid(), ex.best_ask()
        if other_ask is not None:
            best_bid = min(best_bid, other_ask - tick)
        if other_bid is not None:
            best_ask = max(best_ask, other_bid + tick)
        step = cfg.level_spacing_ticks * tick
        bids = [best_bid - i * step for i in range(cfg.num_levels) if best_bid - i * step > 0]
        asks = [best_ask + i * step for i in range(cfg.num_levels)]
        return bids, asks

    def level_size(self) -> int:
        vol_excess = max(0.0, self.market.volatility_ratio() - 1.0)
        return max(1, int(math.floor(self.cfg.level_size / (1.0 + self.cfg.vol_size_sensitivity * vol_excess))))

    def _quote(self) -> None:
        bids, asks = self.quote_prices()
        size = self.level_size()
        cap = self.cfg.max_inventory
        # Quotes the exchange refused to cancel (resting time, cancel cap) still count as levels, so the
        # ladder never grows past ``num_levels`` a side. Without such rules nothing is left over here.
        left = {s: sum(o.side is s for o in self.open_orders.values()) for s in (Side.BUY, Side.SELL)}
        if self.holdings < cap:
            for price in bids[: max(0, len(bids) - left[Side.BUY])]:
                self.place_limit_order(Side.BUY, size, price)
        if self.holdings > -cap:
            for price in asks[: max(0, len(asks) - left[Side.SELL])]:
                self.place_limit_order(Side.SELL, size, price)

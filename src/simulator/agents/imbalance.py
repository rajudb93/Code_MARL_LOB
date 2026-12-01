"""Order-book-imbalance trader: the market's "spoofable" population."""

from __future__ import annotations

import numpy as np

from src.simulator.agents.base import TradingAgent, lognormal_size
from src.simulator.config import ImbalanceAgentConfig
from src.simulator.exchange import Exchange
from src.simulator.orders import Side


class ImbalanceAgent(TradingAgent):
    """Trades in the direction of the visible depth imbalance.

    Resting-depth imbalance over the top ``levels`` levels,
    ``(bid - ask) / (bid + ask)``, is a well-documented short-term price
    predictor (e.g. Cont, Kukanov and Stoikov 2014). At each wakeup the agent
    withdraws its orders. If ``|imbalance|`` exceeds ``threshold`` it buys
    (sells) when the bid (ask) side is heavier, with a market order (probability
    ``market_order_prob``) or a marketable limit at the best opposite price.
    Order size grows with signal strength up to ``max_signal_multiple``.

    These traders read depth beyond the touch, so displayed but non-bona-fide
    liquidity (spoofing, layering) can move them. Without such a population a
    learning attacker could not profit from spoofing (cf. Gu et al. 2024).
    """

    agent_type = "imbalance"

    def __init__(
        self, name: str, rng: np.random.Generator, exchange: Exchange, cfg: ImbalanceAgentConfig
    ) -> None:
        if not 0 < cfg.threshold < 1:
            raise ValueError("threshold must be in (0, 1)")
        super().__init__(
            name, rng, exchange, wake_mean_s=cfg.wake_mean_s, attention_beta=cfg.attention_beta
        )
        self.cfg = cfg

    def wakeup(self, current_time: int) -> None:
        self.cancel_all_orders()
        self._trade()
        self.schedule_next_wakeup()

    def _trade(self) -> None:
        cfg = self.cfg
        imbalance = self.market.imbalance(cfg.levels)
        if abs(imbalance) < cfg.threshold:
            return
        side = Side.BUY if imbalance > 0 else Side.SELL
        strength = min(abs(imbalance) / cfg.threshold, cfg.max_signal_multiple)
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

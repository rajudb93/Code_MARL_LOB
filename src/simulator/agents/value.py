"""Fundamental value trader."""

from __future__ import annotations

import numpy as np

from src.simulator.agents.base import TradingAgent, lognormal_size
from src.simulator.config import ValueAgentConfig
from src.simulator.exchange import Exchange
from src.simulator.oracle import MeanRevertingOracle
from src.simulator.orders import Side


class ValueAgent(TradingAgent):
    """Trades towards a noisy private estimate of the fundamental value.

    At each wakeup it withdraws its previous orders and observes the fundamental
    with Gaussian noise. If the estimate exceeds the mid price by at least
    ``margin_ticks`` it buys (sells if below) with a limit order priced at its
    estimate minus (plus) an edge. With probability ``aggression_prob`` the edge
    is just ``margin_ticks``; otherwise up to ``max_edge_ticks`` more. The order
    sweeps any resting liquidity that is mispriced relative to that limit and
    rests the remainder, which is what pulls the price towards the fundamental.
    Inventory is capped at ``max_inventory``. Arrival intensity can rise with
    recent volatility (``attention_beta``).
    """

    agent_type = "value"

    def __init__(
        self,
        name: str,
        rng: np.random.Generator,
        exchange: Exchange,
        oracle: MeanRevertingOracle,
        cfg: ValueAgentConfig,
    ) -> None:
        super().__init__(
            name, rng, exchange, wake_mean_s=cfg.wake_mean_s, attention_beta=cfg.attention_beta
        )
        self.oracle = oracle
        self.cfg = cfg

    def wakeup(self, current_time: int) -> None:
        self.cancel_all_orders()
        self._trade(current_time)
        self.schedule_next_wakeup()

    def _trade(self, now: int) -> None:
        cfg, ex = self.cfg, self.market
        tick = ex.tick_size
        mid = ex.reference_price()
        if mid is None:
            return
        estimate = self.oracle.observe(now, cfg.obs_noise_sigma, self.rng)
        if abs(estimate - mid) < cfg.margin_ticks * tick:
            return
        side = Side.BUY if estimate > mid else Side.SELL
        size = self.capped_quantity(
            side, lognormal_size(self.rng, cfg.size_median, cfg.size_sigma, cfg.max_size),
            cfg.max_inventory,
        )
        if size == 0:
            return
        if self.rng.random() < cfg.aggression_prob:
            # Willing to trade at any price up to (down to) valuation minus margin:
            # the order sweeps every mispriced level and rests the remainder.
            edge = cfg.margin_ticks * tick
        else:
            edge = tick * (cfg.margin_ticks + int(self.rng.integers(0, cfg.max_edge_ticks + 1)))
        if side is Side.BUY:
            price = self.tick_round(estimate - edge, side_up=False)
        else:
            price = self.tick_round(estimate + edge, side_up=True)
        self.place_limit_order(side, size, price)

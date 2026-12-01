"""Non-trading agent that samples top-of-book state on a fixed clock."""

from __future__ import annotations

import numpy as np

from src.simulator.agents.base import Agent
from src.simulator.exchange import NS_PER_SECOND
from src.simulator.market_view import PublicMarketView
from src.simulator.oracle import MeanRevertingOracle


class MarketDataRecorder(Agent):
    """Records L1 snapshots every ``interval_s`` seconds.

    Each row: time, best bid, best ask, mid, spread, top-5 depth per side, last
    trade price, cumulative traded volume, and the fundamental value. The
    fundamental is for evaluation only and must not be fed to trading agents.
    """

    agent_type = "recorder"

    COLUMNS = (
        "time", "best_bid", "best_ask", "mid", "spread",
        "bid_depth5", "ask_depth5", "last_trade", "cum_volume", "fundamental",
    )

    def __init__(
        self,
        name: str,
        rng: np.random.Generator,
        market: PublicMarketView,
        oracle: MeanRevertingOracle | None,
        interval_s: float,
    ) -> None:
        super().__init__(name, rng)
        self.market = market
        self.oracle = oracle
        self.interval = int(interval_s * NS_PER_SECOND)
        if self.interval <= 0:
            raise ValueError("interval_s must be positive")
        self.rows: list[tuple] = []

    def kernel_starting(self, start_time: int) -> None:
        self.set_wakeup(start_time + self.interval)

    def wakeup(self, current_time: int) -> None:
        self.snapshot(current_time)
        self.set_wakeup(current_time + self.interval)

    def snapshot(self, now: int) -> None:
        m = self.market
        bids, asks = m.depth(5)
        bid, ask = m.best_bid(), m.best_ask()
        mid = m.reference_price()
        last = m.last_trade_price()
        self.rows.append((
            now,
            np.nan if bid is None else bid,
            np.nan if ask is None else ask,
            np.nan if mid is None else mid,
            np.nan if bid is None or ask is None else ask - bid,
            sum(v for _, v in bids),
            sum(v for _, v in asks),
            np.nan if last is None else last,
            m.cumulative_volume,
            np.nan if self.oracle is None else self.oracle.value_at(now),
        ))

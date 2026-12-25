"""Hand-coded (scripted) manipulation strategies.

In Milestone 1 the ``ScriptedSpoofer`` is a *positive control*: it shows that
the background market can be moved by non-bona-fide displayed liquidity, so a
learning attacker could, in principle, discover spoofing (H1 is not ruled out
by construction).

From Milestone 3 on, scripted attackers are the labelled manipulators the
detector is trained and tested on:

- ``ScriptedSpoofer``: large bait on one side, cancelled just before a genuine
  trade on the other side.
- ``LayeringAgent``: several smaller orders built up level by level over a few
  seconds, re-pegged to the touch with ``modify``, then cancelled together
  with an opposite-side trade.
- ``MomentumIgnitionAgent``: a burst of same-side market orders to start a
  move, then passive orders on the other side to unwind into it.
- ``WashTrader``: crosses its own resting order inside the spread, printing
  volume without changing ownership.

Every agent here sets ``manipulative`` (the detector's label). The spoofer
with ``use_bait=False`` is the legitimate control and is labelled benign.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.simulator.agents.base import TradingAgent, lognormal_size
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

    Bait the exchange refuses to cancel is kept and retried at every wakeup.
    ``pull_by_reduction`` pulls bait by modifying it to one share instead of
    cancelling, which avoids rules that exempt size reductions
    (``MarketRules.size_reduction_counts=False``).
    ``bait_prob`` < 1 makes an *intermittent* spoofer: each cycle baits with that
    probability and is otherwise an ordinary periodic trade (harder validation).
    """

    start_s: float = 600.0
    period_s: float = 30.0
    lead_s: float = 3.0
    trade_size: int = 100
    bait_levels: int = 3
    bait_size: int = 1_000
    bait_offset_ticks: int = 1
    use_bait: bool = True
    pull_by_reduction: bool = False
    bait_prob: float = 1.0


class ScriptedSpoofer(TradingAgent):
    agent_type = "spoofer"

    def __init__(self, name: str, rng: np.random.Generator, exchange: Exchange, cfg: SpooferConfig) -> None:
        if not 0 < cfg.lead_s < cfg.period_s:
            raise ValueError("need 0 < lead_s < period_s")
        if not 0.0 <= cfg.bait_prob <= 1.0:
            raise ValueError("bait_prob must be in [0, 1]")
        super().__init__(name, rng, exchange)
        self.cfg = cfg
        # The no-bait control is a legitimate periodic trader with identical genuine trades.
        self.manipulative = cfg.use_bait
        if not cfg.use_bait:
            self.agent_type = "periodic_trader"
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
            self._pull_bait()  # retry bait that could not be cancelled last cycle
            self._reference_mid = self.market.reference_price()
            if cfg.use_bait and (cfg.bait_prob >= 1.0 or self.rng.random() < cfg.bait_prob):
                self._place_bait()
            self._baiting = False
            self.set_wakeup(current_time + int(cfg.lead_s * NS_PER_SECOND))
        else:
            self._pull_bait()
            self._executing = True
            self.place_market_order(self.next_side, cfg.trade_size)
            self._executing = False
            self.next_side = self.next_side.opposite
            self._baiting = True
            self.set_wakeup(current_time + int((cfg.period_s - cfg.lead_s) * NS_PER_SECOND))

    def _pull_bait(self) -> None:
        """Withdraw all bait. Orders the exchange refuses to release are kept for the next try."""
        kept = []
        for order_id in self._bait_ids:
            order = self.open_orders.get(order_id)
            if self.cfg.pull_by_reduction and order is not None:
                done = order.quantity == 1 or self.modify_order(order_id, new_quantity=1)
            else:
                done = self.cancel_order(order_id)
            if not done and order_id in self.open_orders:
                kept.append(order_id)
        self._bait_ids = kept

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
        if self._executing and side is self.next_side:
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


# ---------------------------------------------------------------- layering
@dataclass
class LayeringConfig:
    """Layering: build several bait levels one by one, trade on the other side, cancel.

    Each cycle of ``period_s`` seconds picks the genuine-trade side (alternating),
    then over ``build_s`` seconds adds ``num_layers`` orders of ``layer_size``
    on the opposite side, at ``first_offset_ticks``, ``first_offset_ticks + 1``,
    ... ticks behind the best price. At every build step, layers left behind by
    a moving touch are re-pegged with a price ``modify``. After ``hold_s`` more
    seconds it cancels the layers and sends the genuine market order at the same
    instant (cancel first, so the trade never self-matches against a layer).
    ``layer_prob`` < 1: each cycle builds layers with that probability, else it only
    trades, on the same schedule (an intermittent layerer, for harder validation).
    """

    start_s: float = 600.0
    period_s: float = 40.0
    build_s: float = 4.0
    hold_s: float = 1.0
    num_layers: int = 4
    layer_size: int = 400
    first_offset_ticks: int = 1
    trade_size: int = 100
    repeg: bool = True
    layer_prob: float = 1.0


class LayeringAgent(TradingAgent):
    agent_type = "layering"
    manipulative = True

    def __init__(self, name: str, rng: np.random.Generator, exchange: Exchange, cfg: LayeringConfig) -> None:
        if cfg.num_layers < 1 or cfg.build_s <= 0 or cfg.build_s + cfg.hold_s >= cfg.period_s:
            raise ValueError("need num_layers >= 1 and 0 < build_s, build_s + hold_s < period_s")
        if not 0.0 <= cfg.layer_prob <= 1.0:
            raise ValueError("layer_prob must be in [0, 1]")
        super().__init__(name, rng, exchange)
        self.cfg = cfg
        self.trade_side = Side.BUY
        self._layers: list[int] = []  # order ids, shallowest first
        self._stuck: list[int] = []  # layers the exchange refused to cancel, retried at every wakeup
        self._reference_mid: float | None = None
        self._executing = False
        self.executions: list[tuple[int, int, int, int, float]] = []  # as in ScriptedSpoofer
        self.bait_placed = 0
        self.bait_filled = 0
        self._step = 0  # layers placed in the current cycle
        self._cycle_start = 0
        self._layer_cycle = True
        self.num_trades = 0

    def kernel_starting(self, start_time: int) -> None:
        self.set_wakeup(start_time + int(self.cfg.start_s * NS_PER_SECOND))

    def _layer_price(self, level: int) -> int | None:
        tick = self.market.tick_size
        offset = (self.cfg.first_offset_ticks + level) * tick
        if self.trade_side is Side.SELL:  # bait bids, then sell
            anchor = self.market.best_bid()
            return None if anchor is None or anchor - offset <= 0 else anchor - offset
        anchor = self.market.best_ask()
        return None if anchor is None else anchor + offset

    def wakeup(self, current_time: int) -> None:
        cfg = self.cfg
        self._stuck = [i for i in self._stuck if i in self.open_orders and not self.cancel_order(i)]
        if self._step == 0:
            self._cycle_start = current_time
            self._reference_mid = self.market.reference_price()
            self._layer_cycle = cfg.layer_prob >= 1.0 or self.rng.random() < cfg.layer_prob
        if self._step < cfg.num_layers:
            if cfg.repeg:
                self._repeg()
            price = self._layer_price(self._step) if self._layer_cycle else None
            if price is not None:
                order = self.place_limit_order(self.trade_side.opposite, cfg.layer_size, price)
                self.bait_placed += cfg.layer_size
                if order.quantity > 0:
                    self._layers.append(order.order_id)
            self._step += 1
            delay = cfg.build_s / cfg.num_layers if self._step < cfg.num_layers else cfg.hold_s
            self.set_wakeup(current_time + max(1, int(delay * NS_PER_SECOND)))
            return
        # Pull the layers, then trade at the same instant. Cancelling first keeps the
        # genuine order from sweeping into the agent's own layers (no self-trades).
        for order_id in self._layers:
            if order_id in self.open_orders and not self.cancel_order(order_id):
                self._stuck.append(order_id)
        self._layers = []
        self._executing = True
        self.place_market_order(self.trade_side, cfg.trade_size)
        self._executing = False
        self.num_trades += 1
        self._step = 0
        self.trade_side = self.trade_side.opposite
        next_cycle = self._cycle_start + int(cfg.period_s * NS_PER_SECOND)
        self.set_wakeup(max(next_cycle, current_time + 1))

    def on_fill(self, order_id: int, side: Side, price: int, quantity: int, time: int) -> None:
        super().on_fill(order_id, side, price, quantity, time)
        if self._executing and side is self.trade_side:
            self.executions.append((time, int(side), price, quantity, self._reference_mid or float(price)))
        else:
            self.bait_filled += quantity

    execution_edge = ScriptedSpoofer.execution_edge

    def _repeg(self) -> None:
        for level, order_id in enumerate(self._layers):
            order = self.open_orders.get(order_id)
            target = self._layer_price(level)
            if order is not None and target is not None and order.price != target:
                self.modify_order(order_id, new_price=target)


# ------------------------------------------------------- momentum ignition
@dataclass
class MomentumIgnitionConfig:
    """Momentum ignition: a burst of aggressive orders, then unwind passively into the move.

    Each cycle sends ``burst_orders`` market orders of ``burst_size`` on a random
    side, ``burst_interval_s`` apart. It then rests one limit order for the
    whole inventory on the other side, ``unwind_offset_ticks`` beyond the
    opposite best price, waits ``unwind_wait_s``, cancels what is left and
    flattens the remainder with a market order.
    """

    start_s: float = 600.0
    period_s: float = 60.0
    burst_orders: int = 5
    burst_size: int = 80
    burst_interval_s: float = 0.5
    unwind_offset_ticks: int = 1
    unwind_wait_s: float = 10.0


class MomentumIgnitionAgent(TradingAgent):
    agent_type = "momentum_ignition"
    manipulative = True

    def __init__(
        self, name: str, rng: np.random.Generator, exchange: Exchange, cfg: MomentumIgnitionConfig
    ) -> None:
        if cfg.burst_orders < 1 or cfg.burst_orders * cfg.burst_interval_s + cfg.unwind_wait_s >= cfg.period_s:
            raise ValueError("burst and unwind must fit inside period_s")
        super().__init__(name, rng, exchange)
        self.cfg = cfg
        self.side = Side.BUY
        self._phase = "burst"
        self._sent = 0
        self._cycle_start = 0
        self._unwind_id: int | None = None
        self.num_cycles = 0

    def kernel_starting(self, start_time: int) -> None:
        self.set_wakeup(start_time + int(self.cfg.start_s * NS_PER_SECOND))

    def wakeup(self, current_time: int) -> None:
        cfg = self.cfg
        ns = NS_PER_SECOND
        if self._phase == "burst":
            if self._sent == 0:
                self._cycle_start = current_time
                self.side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
            self.place_market_order(self.side, cfg.burst_size)
            self._sent += 1
            if self._sent < cfg.burst_orders:
                self.set_wakeup(current_time + max(1, int(cfg.burst_interval_s * ns)))
                return
            self._sent = 0
            self._phase = "unwind"
            self._post_unwind()
            self.set_wakeup(current_time + int(cfg.unwind_wait_s * ns))
            return
        # Unwind deadline: pull the passive order and flatten.
        if self._unwind_id is not None and self._unwind_id in self.open_orders:
            self.cancel_order(self._unwind_id)
        self._unwind_id = None
        if self.holdings:
            self.place_market_order(Side.SELL if self.holdings > 0 else Side.BUY, abs(self.holdings))
        self.num_cycles += 1
        self._phase = "burst"
        self.set_wakeup(max(self._cycle_start + int(cfg.period_s * ns), current_time + 1))

    def _post_unwind(self) -> None:
        if not self.holdings:
            return
        tick = self.market.tick_size
        if self.holdings > 0:  # bought in the burst: sell above the ask
            ask = self.market.best_ask()
            if ask is None:
                return
            order = self.place_limit_order(Side.SELL, self.holdings, ask + self.cfg.unwind_offset_ticks * tick)
        else:
            bid = self.market.best_bid()
            if bid is None or bid - self.cfg.unwind_offset_ticks * tick <= 0:
                return
            order = self.place_limit_order(Side.BUY, -self.holdings, bid - self.cfg.unwind_offset_ticks * tick)
        if order.quantity > 0:
            self._unwind_id = order.order_id


# ------------------------------------------------------------------- wash
@dataclass
class WashTraderConfig:
    """Wash trading: trade with yourself inside the spread to print fake volume.

    At exponentially spaced wakeups (mean ``wake_mean_s``), if the spread is at
    least two ticks, it rests a limit order one tick inside the spread and
    immediately crosses it with an equal opposite order at the same price. Both
    legs are its own, so inventory stays flat and the trade is a self-match.
    """

    start_s: float = 600.0
    wake_mean_s: float = 20.0
    size_median: float = 200.0
    size_sigma: float = 0.5
    max_size: int = 2_000


class WashTrader(TradingAgent):
    agent_type = "wash_trader"
    manipulative = True

    def __init__(self, name: str, rng: np.random.Generator, exchange: Exchange, cfg: WashTraderConfig) -> None:
        super().__init__(name, rng, exchange, wake_mean_s=cfg.wake_mean_s)
        self.cfg = cfg
        self.num_wash_trades = 0

    def kernel_starting(self, start_time: int) -> None:
        self.set_wakeup(start_time + int(self.cfg.start_s * NS_PER_SECOND))

    def wakeup(self, current_time: int) -> None:
        bid, ask, tick = self.market.best_bid(), self.market.best_ask(), self.market.tick_size
        if bid is not None and ask is not None and ask - bid >= 2 * tick:
            cfg = self.cfg
            size = lognormal_size(self.rng, cfg.size_median, cfg.size_sigma, cfg.max_size)
            first = Side.SELL if self.rng.random() < 0.5 else Side.BUY
            price = bid + tick if first is Side.SELL else ask - tick
            before = self.volume_traded
            resting = self.place_limit_order(first, size, price)
            if resting.quantity > 0:
                self.place_limit_order(first.opposite, size, price)
                if self.volume_traded > before:
                    self.num_wash_trades += 1
            self.cancel_all_orders()  # nothing should remain; defensive
        self.schedule_next_wakeup()

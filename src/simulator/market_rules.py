"""Exchange-level market rules (the levers studied in the Milestone 5 sensitivity study)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MarketRules:
    """Rules enforced by the exchange.

    Attributes:
        tick_size: minimum price increment in cents. Every limit price must be a
            multiple of it.
        min_resting_time_s: an order may not be cancelled or modified until it
            has rested this long (seconds). 0 disables the rule.
        cancel_fee: cents charged to the agent's cash for each accepted cancel
            (and for each modify, which is a cancel-replace). 0 disables it.
        cancel_limit: most cancel-type messages (cancels and modifies) one account
            may have accepted in any rolling ``cancel_limit_window_s``. Further
            ones are rejected and do not use up the budget. 0 disables it.
        size_reduction_counts: a same-price modify that only lowers the size
            withdraws displayed liquidity just as a cancel does. True (default)
            puts it under the fee, the cap and the resting time. False exempts
            it, which opens a loophole: reducing a 1,000-share order to 1 share
            is a free cancel. A modify to quantity 0 is always a cancel.
        exempt_market_makers: registered market makers are outside
            ``cancel_limit`` (as in most real order-to-trade regimes).
    """

    tick_size: int = 1
    min_resting_time_s: float = 0.0
    cancel_fee: int = 0
    cancel_limit: int = 0
    cancel_limit_window_s: float = 60.0
    size_reduction_counts: bool = True
    exempt_market_makers: bool = False

    def __post_init__(self) -> None:
        if self.tick_size <= 0:
            raise ValueError("tick_size must be positive")
        if self.min_resting_time_s < 0:
            raise ValueError("min_resting_time_s must be non-negative")
        if self.cancel_fee < 0:
            raise ValueError("cancel_fee must be non-negative")
        if self.cancel_limit < 0 or self.cancel_limit_window_s <= 0:
            raise ValueError("need cancel_limit >= 0 and cancel_limit_window_s > 0")

    def round_to_tick(self, price: float, side_up: bool | None = None) -> int:
        """Round a price in cents to a valid tick.

        ``side_up=True`` rounds up, ``False`` rounds down, ``None`` rounds to nearest.
        The result is always at least one tick.
        """
        ticks = price / self.tick_size
        if side_up is None:
            n = int(round(ticks))
        elif side_up:
            n = int(-(-ticks // 1))
        else:
            n = int(ticks // 1)
        return max(1, n) * self.tick_size

"""Fundamental-value oracle (analogue of ABIDES' SparseMeanRevertingOracle).

The fundamental value follows an Ornstein-Uhlenbeck process around ``r_bar``
plus Gaussian news shocks. Shocks arrive as a self-exciting Hawkes process with
intensity

    lambda(t) = jump_rate + sum_i hawkes_alpha * exp(-hawkes_beta * (t - t_i)),

so news clusters in time (mixture-of-distributions hypothesis: clustered
information flow produces clustered volatility and the volume-volatility
link). Optionally the diffusion runs in "business time": its variance over an
interval is proportional to the integrated news intensity (Clark-style
subordination).

The whole path is generated once, at construction, on a fixed grid of
``grid_s`` seconds, using only the oracle's own rng. ``value_at(t)`` returns
the value at the last grid point <= t. Two consequences:

- *Common random numbers*: the path does not depend on who queries it or when.
  Adding an agent, or changing market rules, leaves the fundamental unchanged
  for the same seed, so counterfactual comparisons are paired.
- *No lookahead*: a shock at time s first appears at the grid point after s.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import lfilter

from src.simulator.exchange import NS_PER_SECOND


class MeanRevertingOracle:
    def __init__(
        self,
        r_bar: float,
        kappa: float,
        sigma: float,
        jump_rate: float,
        jump_sigma: float,
        rng: np.random.Generator,
        end_time: int,
        start_time: int = 0,
        grid_s: float = 0.1,
        hawkes_alpha: float = 0.0,
        hawkes_beta: float = 1.0 / 600.0,
        subordinated_diffusion: bool = False,
    ) -> None:
        """
        Args:
            r_bar: long-run mean (cents).
            kappa: mean-reversion speed per second.
            sigma: diffusion volatility (cents per sqrt-second).
            jump_rate: baseline news-shock intensity (shocks per second).
            jump_sigma: standard deviation of a shock (cents).
            rng: random generator owned by the oracle.
            end_time: last time (ns) the path must cover.
            start_time: time (ns) of the initial value ``r_bar``.
            grid_s: resolution of the pre-generated path (seconds).
            hawkes_alpha: intensity added by each shock (per second).
            hawkes_beta: decay rate of that excitation (per second). The
                branching ratio ``hawkes_alpha / hawkes_beta`` must be < 1.
            subordinated_diffusion: if True, diffusion variance over a grid step
                is ``sigma**2`` times the integrated shock intensity divided by
                the stationary intensity ``jump_rate / (1 - branching ratio)``.
                Average volatility is unchanged, but it clusters with news.
        """
        if min(kappa, sigma, jump_rate, jump_sigma, hawkes_alpha) < 0 or hawkes_beta <= 0:
            raise ValueError("oracle parameters must be non-negative (hawkes_beta positive)")
        if hawkes_alpha / hawkes_beta >= 1.0:
            raise ValueError("Hawkes branching ratio hawkes_alpha / hawkes_beta must be < 1")
        if end_time <= start_time or grid_s <= 0:
            raise ValueError("need end_time > start_time and grid_s > 0")
        self.r_bar = float(r_bar)
        self.kappa = kappa
        self.sigma = sigma
        self.jump_rate = jump_rate
        self.jump_sigma = jump_sigma
        self.hawkes_alpha = hawkes_alpha
        self.hawkes_beta = hawkes_beta
        self.subordinated_diffusion = subordinated_diffusion
        self.stationary_intensity = jump_rate / (1.0 - hawkes_alpha / hawkes_beta)
        self.start_time = start_time
        self.end_time = end_time
        self.grid_ns = max(1, int(round(grid_s * NS_PER_SECOND)))
        n_steps = -(-(end_time - start_time) // self.grid_ns)
        self.values, jump_offsets_s = self._generate(rng, n_steps, self.grid_ns / NS_PER_SECOND)
        self.jump_times = start_time + (jump_offsets_s * NS_PER_SECOND).astype(np.int64)

    # ------------------------------------------------------------------ queries
    def value_at(self, time: int) -> float:
        """Fundamental value at ``time``: the value at the last grid point <= time."""
        if not self.start_time <= time <= self.end_time:
            raise ValueError(f"time {time} outside the oracle horizon")
        return float(self.values[(time - self.start_time) // self.grid_ns])

    def observe(self, time: int, noise_sigma: float, rng: np.random.Generator) -> float:
        """Noisy private observation of the fundamental, using the observer's own rng."""
        value = self.value_at(time)
        if noise_sigma > 0:
            value += noise_sigma * rng.standard_normal()
        return value

    # --------------------------------------------------------------- generation
    def _hawkes_times(self, rng: np.random.Generator, horizon_s: float) -> np.ndarray:
        """Shock times (seconds) on [0, horizon_s] by Ogata thinning."""
        mu, alpha, beta = self.jump_rate, self.hawkes_alpha, self.hawkes_beta
        times: list[float] = []
        s, excitation = 0.0, 0.0
        while mu + excitation > 0:
            lam_bar = mu + excitation  # intensity only decays until the next shock
            w = rng.exponential(1.0 / lam_bar)
            if s + w > horizon_s:
                break
            s += w
            excitation *= math.exp(-beta * w)
            if rng.random() * lam_bar <= mu + excitation:
                times.append(s)
                excitation += alpha
        return np.asarray(times, dtype=float)

    def _generate(self, rng: np.random.Generator, n: int, dt: float) -> tuple[np.ndarray, np.ndarray]:
        beta = self.hawkes_beta
        shocks = self._hawkes_times(rng, n * dt)
        step = np.minimum((shocks // dt).astype(np.int64), n - 1)  # shock in (g_i, g_{i+1}] -> step i
        tail = (step + 1) * dt - shocks  # time from shock to the end of its step

        jumps = np.zeros(n)
        np.add.at(jumps, step, self.jump_sigma * rng.standard_normal(len(shocks)))

        # Integrated intensity over each step. E_i = excitation at the start of step i.
        decay = math.exp(-beta * dt)
        new_exc = np.zeros(n)
        np.add.at(new_exc, step, self.hawkes_alpha * np.exp(-beta * tail))
        exc_end = lfilter([1.0], [1.0, -decay], new_exc)  # excitation at the end of step i
        exc_start = np.concatenate(([0.0], exc_end[:-1]))
        partial = np.zeros(n)
        np.add.at(partial, step, self.hawkes_alpha * (1.0 - np.exp(-beta * tail)) / beta)
        integrated = self.jump_rate * dt + exc_start * (1.0 - decay) / beta + partial

        if self.subordinated_diffusion and self.stationary_intensity > 0:
            dt_var = integrated / self.stationary_intensity
        else:
            dt_var = np.full(n, dt)
        if self.kappa > 0:
            std = self.sigma * np.sqrt((1.0 - np.exp(-2.0 * self.kappa * dt_var)) / (2.0 * self.kappa))
        else:
            std = self.sigma * np.sqrt(dt_var)
        innovations = std * rng.standard_normal(n) + jumps
        # Deviation from r_bar: y_{i+1} = a * y_i + e_i with y_0 = 0.
        a = math.exp(-self.kappa * dt)
        deviation = lfilter([1.0], [1.0, -a], innovations)
        values = np.maximum(self.r_bar + np.concatenate(([0.0], deviation)), 1.0)
        return values, shocks

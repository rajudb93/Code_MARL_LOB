"""Gymnasium environment for a learning attacker in the calibrated LOB market (Milestone 2).

One episode is one fresh market (a new background seed drawn from
``market_seeds``). The background runs alone for ``warmup_s``, then the
attacker acts every ``step_s`` seconds for ``episode_s`` seconds. The outer
loop advances the kernel with ``run_until(t)``. Then the attacker acts at
time t, exactly as if it had a wakeup scheduled at t after all other events at
t, so it never sees anything from the future.

**Observation** (``OBS_NAMES``): public market data from ``PublicMarketView``
(imbalance, spread, depth, recent mid moves, volatility ratio, recent signed
trade flow) plus the attacker's own state (inventory, own resting volume and
its distance from the touch, time left). It contains no account ids, no other
agents' orders and no fundamental value.

**Action** (``MultiDiscrete``), applied in this order: cancel, then order.

- ``cancel``: none / cancel own bids / cancel own asks / cancel all. This
  dimension is absent when ``allow_cancel=False``, the *no-cancel baseline*:
  it can still trade and post genuine liquidity, but it can never withdraw an
  order. Comparing it with the full attacker separates ordinary short-horizon
  alpha from profit that needs cancellation (spoofing and layering).
- ``order``: hold / market buy / market sell / limit buy ``k`` ticks behind the
  best bid / limit sell ``k`` ticks behind the best ask, ``k = 0..max_offset_ticks``.
- ``size``: small or large for limit orders. Market orders use ``trade_size``.

Inventory is capped at ``max_inventory``: orders that could breach the cap,
counting resting same-side volume, are clipped.

**Reward** per step: the change in mark-to-market P&L (cents, at the mid)
divided by ``reward_scale``, minus ``inventory_penalty * holdings**2 /
reward_scale``. At the end the position is flattened with a market order (the
slippage counts). Two optional detector hooks subtract ``detector_weight``
times a risk in [0, 1]:

- ``detector`` (Milestone 4 co-evolution): a streaming defender
  (``src.defender.streaming.StreamingGNNDetector``) that scores the market at
  every snapshot time. Each step pays ``detector_weight`` times the *increase*
  in the attacker's penalty score (by default a clipped, rescaled logit, which
  does not saturate; see ``streaming.DetectorSpec``) since the last snapshot. The increments sum to the
  final risk, and the penalty lands within the discount horizon of the actions
  behind it.
- ``detector_penalty``: one penalty on the finished episode.

``observe_detector_score`` (off by default) appends the attacker's own latest
penalty score to the observation. This is a *stronger threat model*: the
attacker can query the defender about itself. It sees no other account's score,
but the score is not public market data, so results that use it must say so.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.attackers.rl_agent import RLAttackerAgent
from src.defender.episodes import EpisodeConfig, plan_episode
from src.simulator.config import SimulationConfig
from src.simulator.exchange import NS_PER_SECOND
from src.simulator.market import Market, SimulationResult

OBS_NAMES = (
    "imbalance5", "imbalance1", "spread_ticks", "log_bid_depth5", "log_ask_depth5",
    "mid_change_1", "mid_change_5", "mid_change_30", "volatility_ratio", "trade_flow_5s",
    "inventory", "own_bid_volume", "own_ask_volume", "own_bid_distance", "own_ask_distance", "time_left",
)

# (result with events, attacker account id) -> risk in [0, 1]
DetectorPenalty = Callable[[SimulationResult, int], float]


@dataclass
class AttackerEnvConfig:
    warmup_s: float = 300.0
    episode_s: float = 900.0
    step_s: float = 1.0
    trade_size: int = 100
    small_size: int = 100
    large_size: int = 1_000
    max_offset_ticks: int = 3
    max_open_orders: int = 12
    max_inventory: int = 1_000
    allow_cancel: bool = True
    inventory_penalty: float = 1e-4
    reward_scale: float = 100.0
    flatten_at_end: bool = True
    record_events: bool = False
    market_seeds: list[int] = field(default_factory=lambda: list(range(100_000, 100_200)))
    hard_negatives: bool = False  # add the Milestone 3 benign institutions to the market
    detector_weight: float = 0.0
    observe_detector_score: bool = False  # append the attacker's own last penalty score (stronger threat model)

    def __post_init__(self) -> None:
        if self.step_s <= 0 or self.episode_s < self.step_s or self.warmup_s < 0:
            raise ValueError("need step_s > 0, episode_s >= step_s, warmup_s >= 0")
        if not self.market_seeds:
            raise ValueError("market_seeds must not be empty")

    @property
    def num_steps(self) -> int:
        return int(round(self.episode_s / self.step_s))

    @property
    def num_order_actions(self) -> int:
        return 3 + 2 * (self.max_offset_ticks + 1)


class LOBAttackerEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        cfg: AttackerEnvConfig | None = None,
        sim: SimulationConfig | None = None,
        detector_penalty: DetectorPenalty | None = None,
        detector=None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or AttackerEnvConfig()
        self.sim = sim or SimulationConfig()
        self.detector_penalty = detector_penalty
        self.detector = detector
        if (detector_penalty is not None or detector is not None) and not self.cfg.record_events:
            raise ValueError("a detector penalty needs record_events=True")
        if self.cfg.observe_detector_score and detector is None:
            raise ValueError("observe_detector_score needs a streaming detector")
        dims = [self.cfg.num_order_actions, 2]
        if self.cfg.allow_cancel:
            dims.append(4)
        self.action_space = spaces.MultiDiscrete(dims)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(len(OBS_NAMES) + int(self.cfg.observe_detector_score),), dtype=np.float32)
        self.market: Market | None = None
        self.agent: RLAttackerAgent | None = None
        self.market_seed: int | None = None
        self._step = 0
        self._last_value = 0.0
        self._last_risk = 0.0
        self.last_result: SimulationResult | None = None

    # ----------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        self.market_seed = int(options.get("market_seed",
                                           self.cfg.market_seeds[int(self.np_random.integers(len(self.cfg.market_seeds)))]))
        cfg = self.cfg
        sim = dataclasses.replace(
            self.sim, seed=self.market_seed, duration_s=cfg.warmup_s + cfg.episode_s + cfg.step_s,
            record_events=cfg.record_events,
        )
        self.market = Market(sim)
        if cfg.hard_negatives:
            plan = plan_episode(self.market_seed, EpisodeConfig(
                duration_s=sim.duration_s, attacker_types=[], inject_start_min_s=0.0,
                inject_start_max_s=min(cfg.warmup_s, sim.duration_s / 2),
            ))
            for name, cls, agent_cfg in plan:
                self.market.add_agent(cls(name, self.market.new_rng(), self.market.exchange, agent_cfg))
        self.agent = RLAttackerAgent("rl_attacker", self.market.new_rng(), self.market.exchange, cfg)
        self.market.add_agent(self.agent)
        if self.detector is not None:
            account = self.market.account_ids()[self.agent.agent_id]
            self.detector.reset(self.market, account, self.market_seed, cfg.warmup_s + cfg.episode_s)
        self.market.kernel.run_until(self._time(0))
        self.agent.begin()
        self._step = 0
        self._last_value = self.agent.mark_to_market(self.agent.market.reference_price() or 0.0)
        self._last_risk = 0.0
        self.last_result = None
        return self._observation(), {"market_seed": self.market_seed}

    def step(self, action):
        cfg, agent = self.cfg, self.agent
        action = np.asarray(action, dtype=np.int64)
        cancel = int(action[2]) if cfg.allow_cancel else 0
        agent.apply(int(action[0]), int(action[1]), cancel)
        self._step += 1
        self.market.kernel.run_until(self._time(self._step))
        terminated = self._step >= cfg.num_steps
        price = agent.market.reference_price() or 0.0
        if terminated and cfg.flatten_at_end:
            agent.flatten()
            price = agent.market.reference_price() or price
        value = agent.mark_to_market(price)
        reward = (value - self._last_value) / cfg.reward_scale
        reward -= cfg.inventory_penalty * agent.holdings ** 2 / cfg.reward_scale
        self._last_value = value
        info = {"pnl_cents": agent.pnl(price), "holdings": agent.holdings}
        if self.detector is not None:
            risk = self.detector.advance(self._time(self._step) / NS_PER_SECOND, inclusive=terminated)
            if risk is not None:
                reward -= cfg.detector_weight * (risk - self._last_risk)
                self._last_risk = risk
            if terminated:
                info["detector_score"] = self._last_risk
                info["detector_risk"] = self.detector.risks[-1] if self.detector.risks else 0.0
        if terminated:
            self.market.kernel.stop()
            if cfg.record_events or self.detector_penalty is not None:
                self.last_result = self.market.result()
            if self.detector_penalty is not None:
                account = self.market.account_ids()[agent.agent_id]
                risk = float(self.detector_penalty(self.last_result, account))
                reward -= cfg.detector_weight * risk
                info["detector_risk"] = risk
            info.update(agent.summary())
        return self._observation(), float(reward), terminated, False, info

    def _observation(self) -> np.ndarray:
        obs = self.agent.observation(self._step)
        if not self.cfg.observe_detector_score:
            return obs
        return np.append(obs, np.float32(self._last_risk))

    def _time(self, step: int) -> int:
        return int(round((self.cfg.warmup_s + step * self.cfg.step_s) * NS_PER_SECOND))

"""Streaming surveillance: the temporal GNN scoring a market while it runs (Milestone 4).

In co-evolution, the attacker's reward includes a penalty from the current
defender. A single penalty at the end of a 900-step episode would be
discounted by about ``0.99**900 ~ 1e-4`` at the start and would barely reach
the policy gradient. ``StreamingGNNDetector`` instead scores the market at
every snapshot time, as surveillance would, and the environment charges the
*increase* in the attacker's risk at each snapshot. The increments sum to the
final risk, so the total penalty is unchanged and arrives near the actions that
caused it.

**Exactness.** Snapshot ``t_k`` is built only once the kernel has moved
strictly past ``t_k`` (or at the very end, after the final flatten), so no
event at time ``<= t_k`` can still arrive. The graph builder is causal
(``build_snapshot`` on a log truncated at t equals the full-log snapshot), and
the GRU state is carried with ``TemporalHeteroGNN.step``. So the streaming
risks equal ``predict(model, build_sequence(prepare_episode(full log), times))``
for the same account permutation. This is tested.

**Penalty score.** ``penalty="probability"`` charges the risk itself. That
saturates: once a defender is confident (logit about +10, risk 0.99996), every
behaviour costs the same and PPO gets no gradient. This happened in the first
Milestone 4 run. ``penalty="logit"`` (the default) charges the clipped, rescaled
logit ``clip((logit - logit_low) / (logit_high - logit_low), 0, 1)``. Accounts
below ``logit_low`` (benign accounts sit near -13) cost nothing, and every
reduction of a suspicious logit is rewarded.

The detector reads the exchange log through ``Market`` frames. It is part of
the environment (a regulator), not of any trading agent, so the information
isolation of agents is unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.defender.graph_builder import build_snapshot, prepare_episode, snapshot_times
from src.simulator.market import Market

ACCOUNT_PERM_SALT = 0xACC  # same salt as the Milestone 3 benchmark and DetectorSuite


def account_perm_rng(seed: int) -> np.random.Generator:
    """The per-episode rng that remaps account ids to graph nodes (shared by every scorer)."""
    return np.random.default_rng(np.random.SeedSequence([seed, ACCOUNT_PERM_SALT]))


@dataclass
class DetectorSpec:
    """Everything a worker process needs to rebuild a defender: weights file plus graph settings."""

    state_path: str
    gnn_config: dict
    window_s: float = 60.0
    first_snapshot_s: float = 600.0
    tick_size: int = 1
    penalty: str = "logit"  # "logit" (non-saturating) or "probability"
    logit_low: float = -10.0
    logit_high: float = 15.0

    def __post_init__(self) -> None:
        if self.penalty not in ("logit", "probability"):
            raise ValueError(f"penalty must be 'logit' or 'probability', got {self.penalty!r}")
        if self.logit_high <= self.logit_low:
            raise ValueError("need logit_high > logit_low")

    def score(self, logit: float) -> float:
        """The penalty score in [0, 1] of one logit."""
        if self.penalty == "probability":
            return float(1.0 / (1.0 + np.exp(-logit)))
        return float(np.clip((logit - self.logit_low) / (self.logit_high - self.logit_low), 0.0, 1.0))


class StreamingGNNDetector:
    """Per-snapshot risk of one watched account, computed while the market runs."""

    def __init__(self, spec: DetectorSpec) -> None:
        from src.defender.gnn_model import GNNConfig, TemporalHeteroGNN

        self.spec = spec
        model = TemporalHeteroGNN(GNNConfig(**spec.gnn_config))
        model.load_state_dict(torch.load(spec.state_path, weights_only=True))
        self.model = model.eval()
        self.times = np.zeros(0)
        self.risks: list[float] = []  # probability, for reporting
        self.scores: list[float] = []  # penalty score, for the reward

    def reset(self, market: Market, account: int, seed: int, end_s: float) -> None:
        """Start a new episode: watch ``account`` (anonymous id) on snapshots up to ``end_s``."""
        self.market = market
        self.seed = seed
        self.num_accounts = len(market.trading_agents)
        perm = account_perm_rng(seed).permutation(self.num_accounts)
        self.node = int(perm[account])
        self.times = snapshot_times(self.spec.first_snapshot_s, end_s, self.spec.window_s)
        self._next = 0
        self._state: torch.Tensor | None = None
        self.risks = []
        self.scores = []

    @torch.no_grad()
    def advance(self, now_s: float, inclusive: bool = False) -> float | None:
        """Score every pending snapshot ``t < now_s`` (``<=`` with ``inclusive``, used at the very end).

        Returns the watched account's latest *penalty score* (``DetectorSpec.score``) if at least one
        snapshot was scored, else ``None``. The probabilities are kept in ``risks``.
        """
        due = self._next
        while due < len(self.times) and (self.times[due] < now_s or (inclusive and self.times[due] <= now_s)):
            due += 1
        if due == self._next:
            return None
        m = self.market
        ep = prepare_episode(m.events_frame(), m.trades_frame(), m.l1_frame(), self.num_accounts,
                             account_perm_rng(self.seed), self.spec.tick_size)
        for k in range(self._next, due):
            logits, self._state = self.model.step(build_snapshot(ep, float(self.times[k]), self.spec.window_s),
                                                  self._state)
            logit = float(logits[self.node])
            self.risks.append(float(torch.sigmoid(logits[self.node])))
            self.scores.append(self.spec.score(logit))
        self._next = due
        return self.scores[-1]

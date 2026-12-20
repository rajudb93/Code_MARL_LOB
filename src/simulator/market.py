"""Builds a full simulated market from a ``SimulationConfig`` and runs it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.simulator.agents.base import TradingAgent
from src.simulator.agents.imbalance import ImbalanceAgent
from src.simulator.agents.market_maker import MarketMakerAgent
from src.simulator.agents.momentum import MomentumAgent
from src.simulator.agents.noise import NoiseAgent
from src.simulator.agents.value import ValueAgent
from src.simulator.config import SimulationConfig
from src.simulator.exchange import NS_PER_SECOND, Exchange
from src.simulator.kernel import Kernel
from src.simulator.oracle import MeanRevertingOracle
from src.simulator.recorder import MarketDataRecorder


@dataclass
class SimulationResult:
    """Outputs of one simulation run. Times are in seconds from the start.

    ``trades`` and ``events`` identify participants only by anonymous
    ``account_id`` (a seeded random permutation, unrelated to agent type or
    creation order). ``agents`` is the label table that maps ``account_id`` to
    the internal ``agent_id``, ``name`` and ``agent_type``; use it for labels
    and evaluation only, never as model input. ``l1`` contains the fundamental
    value, which is likewise evaluation-only.
    """

    config: SimulationConfig
    l1: pd.DataFrame
    trades: pd.DataFrame
    events: pd.DataFrame
    agents: pd.DataFrame
    num_wakeups: int


class Market:
    """Owns the kernel, exchange, oracle, background agents and recorder.

    Extra agents (e.g. RL attackers in later milestones) can be added with
    ``add_agent`` before the market starts; give them ``new_rng()`` so the
    background agents' random streams are unchanged.
    """

    def __init__(self, cfg: SimulationConfig) -> None:
        self.cfg = cfg
        self._seed_seq = np.random.SeedSequence(cfg.seed)
        end = int(cfg.duration_s * NS_PER_SECOND)
        self.kernel = Kernel(start_time=0, end_time=end)
        self.exchange = Exchange(
            rules=cfg.rules,
            clock=lambda: self.kernel.current_time,
            record_events=cfg.record_events,
            vol_tau_short_s=cfg.vol_tau_short_s,
            vol_tau_long_s=cfg.vol_tau_long_s,
            initial_price=cfg.oracle.r_bar,
        )
        o = cfg.oracle
        self.oracle = MeanRevertingOracle(
            o.r_bar, o.kappa, o.sigma, o.jump_rate, o.jump_sigma, self._rng(), end_time=end,
            grid_s=o.grid_s, hawkes_alpha=o.hawkes_alpha, hawkes_beta=o.hawkes_beta,
            subordinated_diffusion=o.subordinated_diffusion,
        )
        self._account_seed = self._seed_seq.spawn(1)[0]
        self.trading_agents: list[TradingAgent] = []
        for i in range(cfg.market_maker.count):
            self.add_agent(MarketMakerAgent(f"mm_{i}", self._rng(), self.exchange, cfg.market_maker))
        for i in range(cfg.value.count):
            self.add_agent(ValueAgent(f"value_{i}", self._rng(), self.exchange, self.oracle, cfg.value))
        for i in range(cfg.momentum.count):
            self.add_agent(MomentumAgent(f"momentum_{i}", self._rng(), self.exchange, cfg.momentum))
        for i in range(cfg.imbalance.count):
            self.add_agent(ImbalanceAgent(f"imbalance_{i}", self._rng(), self.exchange, cfg.imbalance))
        for i in range(cfg.noise.count):
            self.add_agent(NoiseAgent(f"noise_{i}", self._rng(), self.exchange, cfg.noise))
        self.recorder = MarketDataRecorder(
            "recorder", self._rng(), self.exchange.public_view, self.oracle, cfg.sample_interval_s
        )
        self.kernel.add_agent(self.recorder)

    def _rng(self) -> np.random.Generator:
        return np.random.default_rng(self._seed_seq.spawn(1)[0])

    def new_rng(self) -> np.random.Generator:
        """Independent, reproducible rng for agents added after construction."""
        return self._rng()

    def add_agent(self, agent: TradingAgent) -> int:
        agent_id = self.kernel.add_agent(agent)
        self.trading_agents.append(agent)
        return agent_id

    def run(self) -> SimulationResult:
        self.kernel.run()
        return self.result()

    def result(self) -> SimulationResult:
        return SimulationResult(
            config=self.cfg,
            l1=self.l1_frame(),
            trades=self.trades_frame(),
            events=self.events_frame(),
            agents=self.agents_frame(),
            num_wakeups=self.kernel.num_wakeups,
        )

    # --------------------------------------------------------------- accounts
    def account_ids(self) -> dict[int, int]:
        """Seeded random map agent_id -> account_id (a permutation of 0..n-1)."""
        perm = np.random.default_rng(self._account_seed).permutation(len(self.trading_agents))
        return {a.agent_id: int(p) for a, p in zip(self.trading_agents, perm)}

    def _to_accounts(self, agent_ids: np.ndarray) -> np.ndarray:
        mapping = self.account_ids()
        lookup = np.full(len(self.kernel.agents), -1, dtype=np.int64)
        for agent_id, account in mapping.items():
            lookup[agent_id] = account
        return lookup[agent_ids]

    # --------------------------------------------------------------- frames
    def l1_frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.recorder.rows, columns=list(MarketDataRecorder.COLUMNS))
        df["time"] = df["time"] / NS_PER_SECOND
        return df

    def trades_frame(self) -> pd.DataFrame:
        df = self.exchange.trades.to_frame(NS_PER_SECOND)
        df["maker_account_id"] = self._to_accounts(df.pop("maker_agent_id").to_numpy())
        df["taker_account_id"] = self._to_accounts(df.pop("taker_agent_id").to_numpy())
        return df

    def events_frame(self) -> pd.DataFrame:
        df = self.exchange.events.to_frame(NS_PER_SECOND)
        df.insert(3, "account_id", self._to_accounts(df.pop("agent_id").to_numpy()))
        return df

    def agents_frame(self) -> pd.DataFrame:
        price = self.exchange.reference_price() or self.cfg.oracle.r_bar
        accounts = self.account_ids()
        return pd.DataFrame([
            {
                "account_id": accounts[a.agent_id],
                "agent_id": a.agent_id,
                "name": a.name,
                "agent_type": a.agent_type,
                "manipulative": bool(a.manipulative),
                "cash": a.cash,
                "holdings": a.holdings,
                "pnl": a.pnl(price),
                "fees_paid": a.fees_paid,
                "num_orders": a.num_orders,
                "num_cancels": a.num_cancels,
                "num_modifies": a.num_modifies,
                "num_fills": a.num_fills,
                "volume_traded": a.volume_traded,
            }
            for a in self.trading_agents
        ])


def run_simulation(cfg: SimulationConfig) -> SimulationResult:
    return Market(cfg).run()

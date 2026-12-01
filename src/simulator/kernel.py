"""Discrete-event simulation kernel (ABIDES-style).

The kernel owns simulated time (integer nanoseconds) and a priority queue of
agent wakeups. Ties are broken by scheduling order, so runs are deterministic.
Agents follow the ABIDES lifecycle: ``kernel_starting(start_time)`` ->
repeated ``wakeup(current_time)`` -> ``kernel_stopping()``.

``run_until`` lets an outer loop (e.g. a Gym-style RL environment in Milestone 2)
advance the market step by step.
"""

from __future__ import annotations

import heapq
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.simulator.agents.base import Agent


class Kernel:
    def __init__(self, start_time: int = 0, end_time: int | None = None) -> None:
        self.start_time = start_time
        self.end_time = end_time
        self.current_time = start_time
        self.agents: list[Agent] = []
        self._queue: list[tuple[int, int, int]] = []  # (time, seq, agent_id)
        self._seq = 0
        self._started = False
        self._stopped = False
        self.num_wakeups = 0

    def add_agent(self, agent: Agent) -> int:
        """Register an agent and assign its id (its index in ``self.agents``)."""
        if self._started:
            raise RuntimeError("cannot add agents after the kernel has started")
        agent_id = len(self.agents)
        self.agents.append(agent)
        agent.attach(self, agent_id)
        return agent_id

    def schedule_wakeup(self, agent_id: int, time: int) -> None:
        if time < self.current_time:
            raise ValueError(
                f"agent {agent_id} requested wakeup at {time} before current time {self.current_time}"
            )
        heapq.heappush(self._queue, (time, self._seq, agent_id))
        self._seq += 1

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        for agent in self.agents:
            agent.kernel_starting(self.start_time)

    def run_until(self, time: int) -> None:
        """Process every wakeup scheduled at or before ``time`` (capped at ``end_time``)."""
        self.start()
        limit = time if self.end_time is None else min(time, self.end_time)
        queue = self._queue
        agents = self.agents
        while queue and queue[0][0] <= limit:
            t, _, agent_id = heapq.heappop(queue)
            self.current_time = t
            self.num_wakeups += 1
            agents[agent_id].wakeup(t)
        self.current_time = max(self.current_time, limit)

    def run(self) -> None:
        """Run from start to ``end_time`` and then stop all agents."""
        if self.end_time is None:
            raise RuntimeError("run() needs an end_time; use run_until() for open-ended runs")
        self.run_until(self.end_time)
        self.stop()

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        for agent in self.agents:
            agent.kernel_stopping()

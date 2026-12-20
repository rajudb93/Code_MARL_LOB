"""Graph builder: causal non-leakage, account remapping, graph shapes, episode generation."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from src.defender.episodes import ATTACKER_TYPES, EpisodeConfig, plan_episode, run_episode
from src.defender.graph_builder import (
    ACCOUNT_FEATURES,
    EDGE_TYPES,
    ORDER_FEATURES,
    TRADE_FEATURES,
    build_sequence,
    build_snapshot,
    prepare_episode,
    snapshot_times,
)

EP_CFG = EpisodeConfig(
    duration_s=900.0, attacker_types=list(ATTACKER_TYPES), max_attackers=4, zero_attacker_prob=0.0,
    inject_start_min_s=60.0, inject_start_max_s=240.0,
)


@pytest.fixture(scope="module")
def episode():
    return run_episode(3, EP_CFG)


def _prep(result, seed=0, cut: float | None = None):
    ev, tr, l1 = result.events, result.trades, result.l1
    if cut is not None:
        ev, tr, l1 = ev[ev["time"] <= cut], tr[tr["time"] <= cut], l1[l1["time"] <= cut]
    return prepare_episode(ev, tr, l1, len(result.agents), np.random.default_rng(seed))


def _assert_same_graph(a, b):
    for nt in ("account", "order", "trade"):
        assert torch.equal(a[nt].x, b[nt].x), nt
    for et in EDGE_TYPES:
        assert torch.equal(a[et].edge_index, b[et].edge_index), et


# ------------------------------------------------------------- leakage
@pytest.mark.parametrize("t", [300.0, 541.7, 900.0])
def test_snapshot_uses_only_past_events(episode, t):
    """The graph at t is identical whether or not the future exists in the log."""
    full = _prep(episode)
    truncated = _prep(episode, cut=t)
    _assert_same_graph(build_snapshot(full, t, 60.0), build_snapshot(truncated, t, 60.0))


def test_future_perturbation_does_not_change_past_snapshot(episode):
    """Rewriting everything after t (cancel all, huge sizes) leaves the snapshot at t unchanged."""
    t = 400.0
    ev = episode.events.copy()
    late = ev["time"] > t
    ev.loc[late, "quantity"] = 99_999
    ev.loc[late & (ev["event_type"] == "EXECUTE"), "event_type"] = "CANCEL"
    perturbed = prepare_episode(ev, episode.trades, episode.l1, len(episode.agents), np.random.default_rng(0))
    _assert_same_graph(build_snapshot(_prep(episode), t, 60.0), build_snapshot(perturbed, t, 60.0))


def test_order_lifecycle_flags_respect_time(episode):
    ep = _prep(episode)
    o = ep.orders
    cancelled = o[np.isfinite(o["cancel_time"]) & ~o["is_market"]]
    row = cancelled.iloc[len(cancelled) // 2]
    before = build_snapshot(ep, float(row["cancel_time"]) - 1e-6, 60.0)
    after = build_snapshot(ep, float(row["cancel_time"]), 60.0)

    def node_of(g, t):
        sel = np.flatnonzero((o["submit_time"].to_numpy() <= t) & (o["end_time"].to_numpy() > t - 60.0))
        return int(np.searchsorted(sel, row.name))

    c = ORDER_FEATURES.index("is_cancelled")
    assert before["order"].x[node_of(before, row["cancel_time"] - 1e-6), c] == 0
    assert after["order"].x[node_of(after, row["cancel_time"]), c] == 1


def test_inputs_contain_no_labels_or_fundamental(episode):
    ep = _prep(episode)
    assert "fundamental" not in ep.l1.columns
    for table in (ep.orders, ep.executions, ep.trades, ep.l1):
        assert not {"agent_type", "manipulative", "name", "agent_id"} & set(table.columns)


# ------------------------------------------------------------ remapping
def test_account_ids_are_randomly_remapped_per_episode(episode):
    a, b = _prep(episode, seed=0), _prep(episode, seed=1)
    n = len(episode.agents)
    assert sorted(a.account_perm) == list(range(n))
    assert not np.array_equal(a.account_perm, b.account_perm)
    assert not np.array_equal(a.account_perm, np.arange(n))
    # Same underlying account -> same features, just at a different node position.
    ga, gb = build_snapshot(a, 600.0, 60.0), build_snapshot(b, 600.0, 60.0)
    orig = np.arange(n)
    assert torch.equal(ga["account"].x[a.account_perm[orig]], gb["account"].x[b.account_perm[orig]])
    assert torch.equal(ga["order"].x, gb["order"].x)  # order features never depend on the id


# --------------------------------------------------------------- shapes
def test_graph_shapes_and_edge_validity(episode):
    ep = _prep(episode)
    g = build_snapshot(ep, 600.0, 60.0)
    n_acc, n_ord, n_tr = g["account"].num_nodes, g["order"].num_nodes, g["trade"].num_nodes
    assert n_acc == len(episode.agents)
    assert g["account"].x.shape == (n_acc, len(ACCOUNT_FEATURES))
    assert g["order"].x.shape == (n_ord, len(ORDER_FEATURES)) and n_ord > 100
    assert g["trade"].x.shape == (n_tr, len(TRADE_FEATURES)) and n_tr > 10
    sizes = {"account": n_acc, "order": n_ord, "trade": n_tr}
    for src, rel, dst in EDGE_TYPES:
        ei = g[src, rel, dst].edge_index
        assert ei.dtype == torch.long and ei.shape[0] == 2
        if ei.numel():
            assert ei[0].max() < sizes[src] and ei[1].max() < sizes[dst] and ei.min() >= 0
    assert g["account", "submits", "order"].edge_index.shape[1] == n_ord  # one owner per order
    assert g["order", "matches", "trade"].edge_index.shape[1] == 2 * n_tr  # maker + taker
    assert g["trade", "next", "trade"].edge_index.shape[1] == max(n_tr - 1, 0)
    for nt in ("account", "order", "trade"):
        assert torch.isfinite(g[nt].x).all()


def test_order_next_edges_link_same_account_in_time_order(episode):
    ep = _prep(episode)
    t = 600.0
    g = build_snapshot(ep, t, 60.0)
    o = ep.orders
    sel = np.flatnonzero((o["submit_time"].to_numpy() <= t) & (o["end_time"].to_numpy() > t - 60.0))
    acc = o["account"].to_numpy()[sel]
    sub = o["submit_time"].to_numpy()[sel]
    src, dst = g["order", "next", "order"].edge_index.numpy()
    assert len(src) > 0
    assert (acc[src] == acc[dst]).all()
    assert (sub[src] <= sub[dst]).all()
    assert len(src) == len(sel) - len(np.unique(acc))  # a chain per account


def test_snapshot_sequence_and_times(episode):
    times = snapshot_times(300.0, 900.0, 60.0)
    assert np.allclose(times, np.arange(360.0, 901.0, 60.0))
    seq = build_sequence(_prep(episode), times, 60.0)
    assert len(seq) == len(times) and all(g.t == t for g, t in zip(seq, times))
    assert len({g["account"].num_nodes for g in seq}) == 1  # fixed account set for the GRU


# -------------------------------------------------------------- episodes
def test_episode_injects_labelled_attackers_and_hard_negatives(episode):
    a = episode.agents
    types = set(a["agent_type"])
    assert {"large_passive", "execution_algo"} <= types
    assert (a["agent_type"] == "market_maker").sum() >= 2
    manip = a[a["manipulative"]]
    assert len(manip) >= 1 and set(manip["agent_type"]) <= set(ATTACKER_TYPES)
    assert not a.loc[a["agent_type"].isin(["large_passive", "execution_algo", "periodic_trader"]), "manipulative"].any()
    assert (a.loc[a["manipulative"], "num_orders"] > 0).all()
    # Large benign orders overlap the attackers' order sizes: size alone is not a label.
    big = episode.events[(episode.events["event_type"] == "SUBMIT") & (episode.events["quantity"] >= 1_000)]
    owners = a.set_index("account_id").loc[big["account_id"].unique(), "manipulative"]
    assert (~owners).any()


def test_episode_plan_is_deterministic_and_respects_types():
    cfg = dataclasses.replace(EP_CFG, attacker_types=["wash_trader"], max_attackers=3)
    p1, p2 = plan_episode(7, cfg), plan_episode(7, cfg)
    assert [(n, c) for n, c, _ in p1] == [(n, c) for n, c, _ in p2]
    attackers = [n for n, _, _ in p1 if not n.startswith(("mm_extra", "large_passive", "exec_algo", "periodic"))]
    assert all(n.startswith("wash_trader") for n in attackers)
    with pytest.raises(ValueError):
        EpisodeConfig(attacker_types=["insider"])


def test_background_market_is_unchanged_by_injected_agents():
    """Common random numbers: injected agents use new rngs, background streams are untouched."""
    from src.defender.episodes import build_episode_market
    from src.simulator.market import Market
    from src.simulator.config import SimulationConfig

    base = Market(dataclasses.replace(SimulationConfig(seed=5), duration_s=60.0))
    inj = build_episode_market(5, dataclasses.replace(EP_CFG, duration_s=60.0, inject_start_min_s=10,
                                                     inject_start_max_s=20))
    assert [a.name for a in base.trading_agents] == [a.name for a in inj.trading_agents[: len(base.trading_agents)]]
    s1 = [a.rng.random() for a in base.trading_agents]
    s2 = [a.rng.random() for a in inj.trading_agents[: len(base.trading_agents)]]
    assert s1 == s2

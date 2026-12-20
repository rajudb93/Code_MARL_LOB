"""Milestone 5 explanations: complete, causal, label-free, and faithful on a model with a known rule."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
import torch

from src.attackers.scripted import ScriptedSpoofer, SpooferConfig
from src.defender.explainability import (
    ExplainConfig,
    account_logit,
    converged,
    edge_contributions,
    event_sequence,
    explain_alert,
    feature_contributions,
    first_alert,
    observable_patterns,
    remove_orders,
    snapshot_orders,
)
from src.defender.gnn_model import GNNConfig, TemporalHeteroGNN
from src.defender.graph_builder import ACCOUNT_FEATURES, ORDER_FEATURES, build_sequence, prepare_episode
from src.evaluation.milestone5_plots import plot_alert
from src.experiments.explain_alerts import ExplainRunConfig, _figure_data, aggregate, load_config
from src.simulator.config import SimulationConfig
from src.simulator.market import Market
from src.utils.io import load_yaml, save_json

TIMES = [60.0, 120.0, 180.0, 240.0]
WINDOW = 60.0
FAST = ExplainConfig(ig_steps=8, max_ig_steps=8, deletion_draws=3, deletion_orders=2)


@pytest.fixture(scope="module")
def episode():
    """A short market with one scripted spoofer: (episode tables, graphs, spoofer node)."""
    market = Market(SimulationConfig(seed=4, duration_s=240.0))
    agent = ScriptedSpoofer("s", market.new_rng(), market.exchange, SpooferConfig(start_s=30.0))
    market.add_agent(agent)
    res = market.run()
    ep = prepare_episode(res.events, res.trades, res.l1, len(res.agents), np.random.default_rng(0))
    return ep, build_sequence(ep, TIMES, WINDOW), int(ep.account_perm[market.account_ids()[agent.agent_id]])


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(1)
    return TemporalHeteroGNN(GNNConfig(hidden=16, num_layers=2, dropout=0.1)).eval()


class ReadsOneFeature(TemporalHeteroGNN):
    """A 'detector' whose only rule is known: logit = 3 x log_cancels of the account."""

    def step(self, data, state=None):
        return 3.0 * data["account"].x[:, ACCOUNT_FEATURES.index("log_cancels")], None


# ------------------------------------------------------------------ attribution
def test_contributions_add_up_to_the_score_change(model, episode):
    _, graphs, node = episode
    f = feature_contributions(model, graphs, node, 48)
    e = edge_contributions(model, graphs, node, 48)
    real = float(account_logit(model, graphs, node).detach())
    assert f["logit"] == pytest.approx(real, abs=1e-5) and e["logit"] == pytest.approx(real, abs=1e-5)
    assert f["gap"] < 0.05 * max(1.0, abs(f["logit"] - f["reference_logit"]))
    assert e["gap"] < 0.05 * max(1.0, abs(e["logit"] - e["no_edges_logit"]))
    assert sum(f["by_snapshot"]) == pytest.approx(sum(r["contribution"] for r in f["rows"]), abs=1e-4)


def test_steps_are_doubled_until_the_error_is_small():
    calls = []

    def fake(n: int) -> dict:
        calls.append(n)
        return {"logit": 10.0, "base": 0.0, "gap": 40.0 / n}

    out = converged(fake, "base", ExplainConfig(ig_steps=10, max_ig_steps=200, ig_tolerance=0.05))
    assert calls == [10, 20, 40, 80] and out["converged"] and out["steps"] == 80
    assert not converged(fake, "base", ExplainConfig(ig_steps=10, max_ig_steps=40))["converged"]


def test_known_rule_is_recovered_exactly(episode):
    _, graphs, node = episode
    f = feature_contributions(ReadsOneFeature(GNNConfig(hidden=8)), graphs, node, 4)
    top, rest = f["rows"][0], f["rows"][1:]
    assert top["feature"] == "account.log_cancels" and top["contribution"] == pytest.approx(3 * (top["value"] - top["typical"]), rel=1e-4)
    assert all(r["contribution"] == 0 for r in rest)


def test_no_edge_mask_equals_removing_the_accounts_orders(model, episode):
    _, graphs, node = episode
    g = graphs[0]
    own = g["account", "submits", "order"].edge_index
    own = own[1][own[0] == node].numpy()
    cut = remove_orders(g, own)
    assert not np.isin(cut["account", "cancels", "order"].edge_index[1].numpy(), own).any()
    masked = edge_contributions(model, [g], node, 1)["no_edges_logit"]
    # The account receives no message either way, so its own score is the same.
    one_layer = TemporalHeteroGNN(GNNConfig(hidden=16, num_layers=1)).eval()
    assert edge_contributions(one_layer, [g], node, 1)["no_edges_logit"] == pytest.approx(
        float(account_logit(one_layer, [cut], node).detach()), abs=1e-5)
    assert np.isfinite(masked)


def test_explaining_leaves_the_model_unchanged(model, episode):
    _, graphs, node = episode
    with torch.no_grad():
        before = model(graphs)
        state = {k: v.clone() for k, v in model.state_dict().items()}
    edge_contributions(model, graphs, node, 2)
    with torch.no_grad():
        assert torch.equal(before, model(graphs))
    assert all(torch.equal(state[k], v) for k, v in model.state_dict().items())


# ------------------------------------------------------------------ the alert object
def _threshold_hit_at(model, graphs, node, k: int) -> float:
    with torch.no_grad():
        r = torch.sigmoid(model(graphs)[:, node].double()).numpy()
    return float(r[: k + 1].max())


def test_alert_explanation_contents(model, episode, tmp_path):
    ep, graphs, node = episode
    thr = _threshold_hit_at(model, graphs, node, 2)
    a = explain_alert(model, ep, graphs, TIMES, node, thr, WINDOW, FAST)
    k = TIMES.index(a["alert_time"])
    assert a["flagged"] and a["risk"] >= thr and k <= 2
    assert {f["feature"].split(".")[0] for f in a["features"]} == {"account", "order", "trade"}
    assert len(a["features"]) == len(ACCOUNT_FEATURES) + len(ORDER_FEATURES) + 5
    assert {e["relation"] for e in a["edges"]} <= {"submits", "cancels", "matches", "next"} and a["edges"]
    assert set(a["edge_contribution_by_relation"]) == {"submits", "cancels", "matches", "next"}
    # Edges and orders really belong to the account.
    owner = ep.orders["account"].to_numpy()
    assert all(owner[e["order_row"]] == node for e in a["edges"]) and all(owner[o["order_row"]] == node for o in a["orders"])
    assert all(owner[e["next_order_row"]] == node for e in a["edges"] if "next_order_row" in e)
    assert a["events"] == sorted(a["events"], key=lambda e: e["time"]) and a["summary"].startswith("Alert at")
    assert a["deletion"]["orders_deleted"] > 0
    save_json(a, tmp_path / "a.json")
    assert json.loads((tmp_path / "a.json").read_text(encoding="utf-8"))["account"] == node
    plot_alert({**a, **_figure_data(ep, a, FAST.context_s), "title": "t"}, tmp_path / "a.png")
    assert (tmp_path / "a.png").stat().st_size > 10_000


def test_explanation_uses_nothing_after_the_alert(model, episode):
    """Same explanation from the full episode and from one whose later events are hidden."""
    ep, graphs, node = episode
    thr = _threshold_hit_at(model, graphs, node, 1)
    a = explain_alert(model, ep, graphs, TIMES, node, thr, WINDOW, FAST)
    t = a["alert_time"]
    keep = int((ep.orders["submit_time"] <= t).sum())
    o = ep.orders.iloc[:keep].copy()
    o.loc[o["end_time"] > t, "end_time"] = np.inf
    o.loc[o["cancel_time"] > t, "cancel_time"] = np.inf
    past = dataclasses.replace(ep, orders=o, executions=ep.executions[ep.executions["time"] <= t],
                               modifies=ep.modifies[ep.modifies["time"] <= t], trades=ep.trades[ep.trades["time"] <= t])
    n = TIMES.index(t) + 1
    b = explain_alert(model, past, graphs[:n], TIMES[:n], node, thr, WINDOW, FAST)
    for key in ("alert_time", "risk", "features", "edges", "orders", "events", "patterns", "deletion", "summary"):
        assert json.dumps(a[key]) == json.dumps(b[key]), key


def test_unflagged_account_is_explained_at_the_last_snapshot(model, episode):
    ep, graphs, node = episode
    a = explain_alert(model, ep, graphs, TIMES, node, 0.999999, WINDOW, FAST)
    assert not a["flagged"] and a["alert_time"] == TIMES[-1] and a["summary"].startswith("No alert")


def test_first_alert():
    assert first_alert(np.array([0.1, 0.6, 0.9, 0.2]), 0.5) == 1
    assert first_alert(np.array([0.1, 0.2]), 0.5) is None


# ------------------------------------------------------------------ raw events
def test_order_rows_match_graph_nodes(episode):
    ep, graphs, _ = episode
    for g, t in zip(graphs, TIMES):
        rows = snapshot_orders(ep, t, WINDOW)
        assert len(rows) == g["order"].num_nodes
        np.testing.assert_allclose(g["order"].x[:, 2].numpy(), np.log1p(ep.orders["quantity"].to_numpy()[rows]), rtol=1e-5)


def test_spoofing_shows_up_in_events_and_patterns(episode):
    ep, _, node = episode
    p = observable_patterns(ep, node, 240.0)
    assert p["cancels_then_opposite_fill"] > 0 and p["layered_cancels"] > 0 and p["self_trades"] == 0
    ev = event_sequence(ep, node, 0.0, 240.0)
    kinds = [e["event"] for e in ev]
    assert {"SUBMIT", "CANCEL", "FILL"} <= set(kinds)
    i = kinds.index("CANCEL")
    fill = next(e for e in ev[i:] if e["event"] == "FILL")
    assert fill["side"] != ev[i]["side"] and fill["time"] - ev[i]["time"] <= 2.0
    assert observable_patterns(ep, node, 20.0)["orders"] == 0  # nothing before it starts


def test_aggregate_and_config(model, episode):
    ep, graphs, node = episode
    thr = _threshold_hit_at(model, graphs, node, 1)
    a = explain_alert(model, ep, graphs, TIMES, node, thr, WINDOW, FAST) | {"agent_type": "ppo:g1_a0"}
    agg = aggregate([a, {**a, "agent_type": "spoofer"}])
    assert set(agg["features"]["family"]) == {"ppo", "spoofer"}
    assert agg["features"].groupby("family")["share"].sum().to_numpy() == pytest.approx(1.0)
    assert load_config(load_yaml("configs/explainability.yaml")) == ExplainRunConfig()

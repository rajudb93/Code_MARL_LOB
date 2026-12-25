"""Temporal heterogeneous GNN: shapes, temporal causality, empty graphs, learning."""

from __future__ import annotations

import numpy as np
import torch

from src.defender.gnn_model import (
    GNNConfig,
    GraphEpisode,
    TemporalHeteroGNN,
    edge_index_dict,
    predict,
    relation_types,
    train_gnn,
)
from src.defender.graph_builder import build_sequence, build_snapshot, snapshot_times
from tests.test_baselines import synthetic_episode


def _sequence():
    ep, node = synthetic_episode()
    return build_sequence(ep, snapshot_times(0.0, 30.0, 5.0), 5.0), node


def test_forward_shapes_and_reverse_relations():
    seq, _ = _sequence()
    model = TemporalHeteroGNN(GNNConfig(hidden=16))
    out = model(seq)
    assert out.shape == (len(seq), 4)
    edges = edge_index_dict(seq[-1])
    assert set(edges) == set(relation_types())
    fwd = edges[("account", "submits", "order")]
    assert torch.equal(edges[("order", "rev_submits", "account")], fwd.flip(0))


def test_scores_at_k_depend_only_on_snapshots_up_to_k():
    """Streaming causality of the temporal model: appending later snapshots never changes earlier scores."""
    seq, _ = _sequence()
    torch.manual_seed(0)
    model = TemporalHeteroGNN(GNNConfig(hidden=16)).eval()
    with torch.no_grad():
        full = model(seq)
        for k in range(1, len(seq) + 1):
            assert torch.allclose(model(seq[:k]), full[:k], atol=1e-6)


def test_snapshots_without_orders_or_trades_are_handled():
    ep, _ = synthetic_episode()
    first = build_snapshot(ep, 1.0, 5.0)  # one resting order, no trades, no cancels
    assert first["trade"].num_nodes == 0 and first["order"].num_nodes == 1
    assert first["account", "cancels", "order"].edge_index.shape == (2, 0)
    out = TemporalHeteroGNN(GNNConfig(hidden=8))([first])
    assert torch.isfinite(out).all()


def test_static_ablation_has_no_memory():
    seq, _ = _sequence()
    model = TemporalHeteroGNN(GNNConfig(hidden=16, temporal=False)).eval()
    with torch.no_grad():
        alone = model([seq[-1]])
        in_seq = model(seq)[-1:]
    assert torch.allclose(alone, in_seq, atol=1e-6)


def test_training_separates_the_spoofer_and_is_reproducible():
    seq, node = _sequence()
    labels = np.zeros(4, dtype=int)
    labels[node[0]] = 1
    ep = GraphEpisode(seq, labels)
    cfg = GNNConfig(hidden=16, epochs=40, patience=40, lr=0.01, dropout=0.0)
    model, hist = train_gnn([lambda: ep], [lambda: ep], cfg)
    assert hist[-1]["train_loss"] < hist[0]["train_loss"]
    p = predict(model, seq)[-1]
    active = ep.active_mask()[-1].numpy()
    assert p[node[0]] == p[active].max()
    model2, _ = train_gnn([lambda: ep], [lambda: ep], cfg)
    assert np.allclose(predict(model2, seq), predict(model, seq), atol=1e-5)
    assert ep.active_mask()[-1].sum() == 3  # the idle account never counts


def test_step_by_step_equals_forward():
    """Streaming surveillance (Milestone 4) carries the GRU state with ``step``; it must equal ``forward``."""
    seq, _ = _sequence()
    torch.manual_seed(1)
    model = TemporalHeteroGNN(GNNConfig(hidden=16)).eval()
    with torch.no_grad():
        full = model(seq)
        state, rows = None, []
        for g in seq:
            out, state = model.step(g, state)
            rows.append(out)
    assert torch.allclose(full, torch.stack(rows), atol=1e-6)


def test_warm_start_never_returns_a_worse_model_than_its_start():
    seq, node = _sequence()
    labels = np.zeros(4, dtype=int)
    labels[node[0]] = 1
    ep = GraphEpisode(seq, labels)
    cfg = GNNConfig(hidden=16, epochs=30, patience=30, lr=0.01, dropout=0.0)
    trained, _ = train_gnn([lambda: ep], [lambda: ep], cfg)
    # A huge learning rate wrecks the weights; selection must fall back to the warm start.
    bad = GNNConfig(hidden=16, epochs=2, patience=2, lr=50.0, dropout=0.0)
    tuned, hist = train_gnn([lambda: ep], [lambda: ep], bad, init_state=trained.state_dict())
    assert hist[0]["epoch"] == -1
    assert hist[0]["val_auprc"] >= max(h["val_auprc"] for h in hist[1:]) or np.allclose(
        predict(tuned, seq), predict(trained, seq), atol=1e-6)
    assert predict(tuned, seq)[-1][node[0]] == predict(tuned, seq)[-1][ep.active_mask()[-1].numpy()].max()


def test_selection_by_validation_loss_keeps_the_lowest_loss_entry():
    seq, node = _sequence()
    labels = np.zeros(4, dtype=int)
    labels[node[0]] = 1
    ep = GraphEpisode(seq, labels)
    start, _ = train_gnn([lambda: ep], [lambda: ep], GNNConfig(hidden=16, epochs=3, patience=3, lr=0.01, dropout=0.0))
    for selection in ("loss", "auprc"):
        cfg = GNNConfig(hidden=16, epochs=6, patience=6, lr=0.01, dropout=0.0, selection=selection)
        _, hist = train_gnn([lambda: ep], [lambda: ep], cfg, init_state=start.state_dict())
        chosen = [h for h in hist if h["selected"]]
        assert len(chosen) == 1
        if selection == "loss":
            assert chosen[0]["val_loss"] == min(h["val_loss"] for h in hist)
        else:
            best = max((round(h["val_auprc"], 3), -h["val_loss"]) for h in hist)
            assert (round(chosen[0]["val_auprc"], 3), -chosen[0]["val_loss"]) == best


def test_selection_rejects_unknown_rule():
    import pytest

    from src.training.coevolution import FinetuneConfig

    seq, _ = _sequence()
    ep = GraphEpisode(seq, np.zeros(4, dtype=int))
    with pytest.raises(ValueError):
        train_gnn([lambda: ep], [lambda: ep], GNNConfig(hidden=8, epochs=1, selection="f1"))
    with pytest.raises(ValueError):
        FinetuneConfig(selection="f1")
    assert FinetuneConfig().selection == "auprc"  # v1-v3 behaviour stays the default

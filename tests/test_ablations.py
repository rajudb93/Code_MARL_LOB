"""Milestone 5 ablations: every variant removes exactly one component, on matched data."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
import torch

from src.defender.gnn_model import GNNConfig, TemporalHeteroGNN, hide_modifies, homogeneous_graph
from src.defender.graph_builder import ACCOUNT_FEATURES, ORDER_FEATURES, build_sequence, prepare_episode
from src.experiments.ablations import (
    AblationConfig,
    Dataset,
    Variant,
    analyse,
    check_isolation,
    count_parameters,
    default_variants,
    latest_only_spec,
    load_config,
    seed_mean_diff,
)
from src.simulator.config import SimulationConfig
from src.simulator.market import run_simulation
from src.training.coevolution import PolicyArchive, PolicyRef
from src.utils.io import load_yaml

SMALL = {"hidden": 16, "num_layers": 2, "dropout": 0.0}


@pytest.fixture(scope="module")
def graphs():
    res = run_simulation(SimulationConfig(seed=2, duration_s=180.0))
    ep = prepare_episode(res.events, res.trades, res.l1, len(res.agents), np.random.default_rng(0))
    return build_sequence(ep, [60.0, 120.0, 180.0], 60.0)


def _model(**kw) -> TemporalHeteroGNN:
    torch.manual_seed(0)
    return TemporalHeteroGNN(GNNConfig(**SMALL, **kw)).eval()


def test_each_variant_toggles_one_component():
    by = {v.name: v for v in default_variants()}
    assert by["full"].removed() == []
    assert {n: v.removed() for n, v in by.items() if n != "full"} == {
        "no_archive": ["archive"], "no_temporal": ["temporal"], "homogeneous": ["heterogeneous"],
        "homogeneous_wide": ["heterogeneous"], "no_modifies": ["modifies"]}
    full = by["full"].gnn_config(SMALL, 1)
    assert by["no_archive"].gnn_config(SMALL, 1) == full  # only the data changes
    assert by["no_temporal"].gnn_config(SMALL, 1) == dataclasses.replace(full, temporal=False)
    assert by["homogeneous"].gnn_config(SMALL, 1) == dataclasses.replace(full, heterogeneous=False)
    with pytest.raises(ValueError):
        AblationConfig(variants=[Variant("full"), Variant("both", archive=False, temporal=False)])
    with pytest.raises(ValueError):
        AblationConfig(variants=[Variant("no_archive", archive=False)])


def test_wide_homogeneous_matches_the_full_parameter_count():
    wide = Variant("w", heterogeneous=False, match_parameters=True).gnn_config(SMALL, 0)
    target = count_parameters(GNNConfig(**SMALL))
    assert abs(count_parameters(wide) - target) / target < 0.05
    assert count_parameters(GNNConfig(**SMALL, heterogeneous=False)) < 0.5 * target


def test_temporal_toggle_controls_memory(graphs):
    for temporal in (True, False):
        m = _model(temporal=temporal)
        with torch.no_grad():
            alone, after_history = m([graphs[-1]])[-1], m(graphs)[-1]
        assert torch.allclose(alone, after_history) is not temporal


def test_homogeneous_graph_removes_types_but_keeps_links(graphs):
    g = graphs[-1]
    x, edges = homogeneous_graph(g)
    n = [g[t].x.size(0) for t in ("account", "order", "trade")]
    assert x.size(0) == sum(n)
    assert torch.equal(edges, torch.unique(edges.flip(0), dim=1))  # undirected
    pairs = set(map(tuple, edges.T.tolist()))
    s, d = g["account", "cancels", "order"].edge_index
    assert all((a, n[0] + b) in pairs for a, b in zip(s.tolist(), d.tolist()))
    s, d = g["order", "matches", "trade"].edge_index
    assert all((n[0] + a, n[0] + n[1] + b) in pairs for a, b in zip(s.tolist(), d.tolist()))


def test_homogeneous_model_ignores_the_cancels_relation(graphs):
    """cancels duplicates submits links, so without types the edge set cannot express a cancel."""
    no_cancels = [g.clone() for g in graphs]
    for g in no_cancels:
        g["account", "cancels", "order"].edge_index = torch.zeros(2, 0, dtype=torch.long)
    with torch.no_grad():
        homo, hetero = _model(heterogeneous=False), _model()
        assert torch.allclose(homo(graphs), homo(no_cancels))
        assert not torch.allclose(hetero(graphs), hetero(no_cancels))
        assert homo(graphs).shape == hetero(graphs).shape


def test_hidden_modify_counts_cannot_affect_the_score(graphs):
    """The shortcut control must ignore both modify features and nothing else."""
    marked = [g.clone() for g in graphs]
    for g in marked:
        g["account"].x[:, ACCOUNT_FEATURES.index("log_modifies")] = 3.0
        g["order"].x[:, ORDER_FEATURES.index("log_num_modifies")] = 1.0
    with torch.no_grad():
        for het in (True, False):
            blind, normal = _model(use_modifies=False, heterogeneous=het), _model(heterogeneous=het)
            assert torch.equal(blind(graphs), blind(marked)) and not torch.allclose(normal(graphs), normal(marked))
            assert torch.allclose(blind(graphs), normal(graphs))  # nobody modifies in this background market
    hidden = hide_modifies(marked[0])
    for nt, names in (("account", ACCOUNT_FEATURES), ("order", ORDER_FEATURES)):
        keep = [i for i, n in enumerate(names) if "modifies" not in n]
        assert len(keep) == len(names) - 1 and torch.equal(hidden[nt].x[:, keep], marked[0][nt].x[:, keep])


def _meta(split: str, seed: int, types: list[str], labels: list[int]) -> dict:
    return {"split": split, "seed": seed, "agent_types": types, "labels": labels}


def test_latest_only_data_changes_the_policies_and_nothing_else():
    old, new = PolicyRef("g0_a0", "a.zip"), PolicyRef("g3_a0", "b.zip", generation=3)
    spec = {"split": "coevo_train_g1", "seed": 5, "attacker_types": ["spoofer"], "param_regime": "train", "max_attackers": 2,
            "zero_attacker_prob": 0.3, "policies": [dataclasses.asdict(old)]}
    s = latest_only_spec({"spec": spec}, [new], np.random.default_rng(0))
    assert s.policies == [new] and s.split == "latest_train_g1"
    assert {k: v for k, v in s.key().items() if k not in ("split", "policies")} == {
        k: v for k, v in spec.items() if k not in ("split", "policies")}


def test_isolation_check_catches_leaks():
    archive = PolicyArchive([PolicyRef("g0_a0", "a.zip")])
    ok = _meta("coevo_train_g1", 1, ["noise", "ppo:g0_a0", "spoofer"], [0, 1, 1])
    evals = [_meta("h2_benign", 99, [], [])]
    check_isolation({True: Dataset([(None, ok)], [])}, evals, archive)
    for bad in (_meta("x", 99, ["noise"], [0]), _meta("x", 1, ["wash_trader"], [1]), _meta("x", 1, ["ppo:br_final"], [1])):
        with pytest.raises(ValueError):
            check_isolation({True: Dataset([(None, ok)], [(None, bad)])}, evals, archive)


def test_analysis_reports_paired_differences():
    rng = np.random.default_rng(0)
    rows = [{"split": sp, "episode": e + 100 * i, "agent_type": "spoofer" if j == 0 else "noise", "label": int(j == 0),
             "full_s0": float(j == 0), "full_s1": float(j == 0), "no_temporal_s0": rng.random(), "no_temporal_s1": rng.random()}
            for i, sp in enumerate(("heldout_family", "heldout_regime", "heldout_policy", "in_distribution", "benign"))
            for e in range(6) for j in range(int(sp == "benign"), 20)]
    frame = pd.DataFrame(rows)
    d, lo, hi = seed_mean_diff(frame, ["full_s0"], ["full_s0"], 50)
    assert d == lo == hi == 0.0
    info = [{"variant": v, "seed": s, "threshold": 0.5} for v in ("full", "no_temporal") for s in (0, 1)]
    per_seed, summary, recall = analyse(frame, info, 100)
    t = summary.set_index(["group", "variant"])
    assert t.loc[("heldout_pooled", "full"), "auprc"] == 1.0
    assert t.loc[("heldout_pooled", "no_temporal"), "component_helps"]
    benign = per_seed[(per_seed["group"] == "benign") & (per_seed["variant"] == "full")]
    assert (benign["false_alert_rate"] == 0).all() and recall.loc["spoofer", "full"] == 1.0


def test_config_file_matches_defaults():
    assert load_config(load_yaml("configs/ablations.yaml")) == AblationConfig()


def test_seed_mean_diff_without_episodes_or_positives_returns_nan():
    """Tiny smoke runs can leave a held-out group empty; the analysis must not crash (Milestone 6 smoke profile)."""
    empty = pd.DataFrame({"episode": [], "label": [], "a": [], "b": []})
    assert all(np.isnan(v) for v in seed_mean_diff(empty, ["a"], ["b"], n_boot=10))
    no_pos = pd.DataFrame({"episode": [1, 1, 2], "label": [0, 0, 0], "a": [0.1, 0.2, 0.3], "b": [0.3, 0.2, 0.1]})
    assert all(np.isnan(v) for v in seed_mean_diff(no_pos, ["a"], ["b"], n_boot=10))

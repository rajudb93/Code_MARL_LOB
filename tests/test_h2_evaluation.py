"""Milestone 4 H2 evaluation: config, isolation audit, eval specs, metrics and the decision rule."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from src.evaluation.h2_evaluation import (
    COMPARATORS,
    EvalSplitConfig,
    H2Config,
    IsolationError,
    audit_isolation,
    eval_specs,
    evaluate,
    h2_verdict,
    load_config,
    paired_differences,
)
from src.evaluation.metrics import paired_bootstrap_diff
from src.simulator.config import SimulationConfig
from src.training.coevolution import CoevolutionConfig, PolicyArchive, PolicyRef
from src.utils.io import load_yaml

M3_SPLITS = [{"name": "train", "seed_start": 10_000, "num_episodes": 32, "attacker_types": ["spoofer", "layering"]},
             {"name": "val", "seed_start": 20_000, "num_episodes": 8, "attacker_types": ["spoofer", "layering"]}]
HELDOUT = [PolicyRef("heldout_ppo_cancel_seed1", "m2/ppo_cancel_seed1.zip", generation=-1),
           PolicyRef("br_final", "run/heldout_policies/br_final_seed900.zip", generation=4)]
BENIGN = PolicyRef("benign_no_cancel", "m2/ppo_no_cancel_seed0.zip", allow_cancel=False, generation=-1)


def _setup():
    coevo = CoevolutionConfig(heldout_policies=["m2/ppo_cancel_seed1.zip"], benign_policy="m2/ppo_no_cancel_seed0.zip")
    archive = PolicyArchive([PolicyRef("g0_a0", "m2/ppo_cancel_seed0.zip", generation=0),
                             PolicyRef("g1_a0", "run/policies/gen1_a0.zip", generation=1)],
                            coevo.forbidden_policies())
    return coevo, H2Config(), archive


def _meta(seed: int, types: list[str], labels: list[int], policies=(), regime: str = "train") -> dict:
    return {"seed": seed, "agent_types": types, "labels": labels, "param_regime": regime,
            "spec": {"policies": [{"name": p} for p in policies]}}


def test_config_file_loads_and_eval_splits_are_disjoint():
    sim, coevo, h2 = load_yaml_config()
    assert sim == SimulationConfig()
    assert [s.name for s in h2.splits] == ["heldout_family", "heldout_regime", "heldout_policy", "in_distribution",
                                           "benign"]
    assert set(h2.splits[0].attacker_types).isdisjoint(coevo.episodes.scripted_types)
    assert h2.splits[1].param_regime == "heldout"
    assert coevo.env.hard_negatives and coevo.env.detector_weight > 0
    with pytest.raises(KeyError):
        load_config({"h2": {"not_a_key": 1}})
    with pytest.raises(ValueError, match="overlap"):
        H2Config(splits=[EvalSplitConfig("a", 0, 3), EvalSplitConfig("b", 2, 3)])


def load_yaml_config():
    return load_config(load_yaml("configs/coevolution.yaml"))


def test_isolation_audit_passes_on_clean_setup():
    coevo, h2, archive = _setup()
    train = [_meta(50_100, ["noise", "spoofer", "ppo:g1_a0"], [0, 1, 1], ["g1_a0"]),
             _meta(10_000, ["noise", "layering"], [0, 1])]
    evals = [_meta(60_000, ["noise", "wash_trader"], [0, 1])]
    audit = audit_isolation(coevo, h2, archive, HELDOUT, BENIGN, train, evals, M3_SPLITS, {100_000})
    assert audit["passed"] and len(audit["checks"]) >= 12


@pytest.mark.parametrize("leak", ["eval_seed", "family", "policy", "benign", "regime", "positive", "attacker_seed"])
def test_isolation_audit_catches_every_leak(leak):
    coevo, h2, archive = _setup()
    train = [_meta(50_100, ["noise", "spoofer", "ppo:g1_a0"], [0, 1, 1], ["g1_a0"])]
    m2_seeds = {100_000}
    if leak == "eval_seed":
        h2 = dataclasses.replace(h2, diagnostic_seeds=[50_101])  # a co-evolution defender seed
    elif leak == "family":
        train.append(_meta(50_102, ["noise", "momentum_ignition"], [0, 1]))
    elif leak == "policy":
        train.append(_meta(50_103, ["noise", "ppo:br_final"], [0, 1], ["br_final"]))
    elif leak == "benign":
        train.append(_meta(50_104, ["noise", "ppo:benign_no_cancel"], [0, 0], ["benign_no_cancel"]))
    elif leak == "regime":
        train.append(_meta(50_105, ["noise", "spoofer"], [0, 1], regime="heldout"))
    elif leak == "positive":
        train.append(_meta(50_106, ["noise", "mystery"], [0, 1]))
    elif leak == "attacker_seed":
        m2_seeds = {62_000}  # an H2 eval seed was used to train an attacker
    with pytest.raises(IsolationError):
        audit_isolation(coevo, h2, archive, HELDOUT, BENIGN, train, None, M3_SPLITS, m2_seeds)


def test_isolation_audit_catches_heldout_policy_in_unguarded_archive():
    coevo, h2, _ = _setup()
    unguarded = PolicyArchive([PolicyRef("g0_a0", "m2/ppo_cancel_seed1.zip", generation=0)])  # no forbidden list
    with pytest.raises(IsolationError):
        audit_isolation(coevo, h2, unguarded, HELDOUT, BENIGN)


def test_eval_specs_assign_policies_round_robin_with_benign_trader():
    coevo, h2, archive = _setup()
    specs = eval_specs(h2, archive, HELDOUT, BENIGN)
    by = lambda name: [s for s in specs if s.split == f"h2_{name}"]  # noqa: E731
    pol = by("heldout_policy")
    assert [s.policies[0].name for s in pol[:4]] == ["heldout_ppo_cancel_seed1", "br_final"] * 2
    assert all(s.policies[-1].name == "benign_no_cancel" and not s.attacker_types for s in pol)
    ind = by("in_distribution")
    assert {s.policies[0].name for s in ind} == {"g0_a0", "g1_a0"}
    fam = by("heldout_family")
    assert all(len(s.policies) == 1 and s.attacker_types == ["momentum_ignition", "wash_trader"] for s in fam)
    assert all(s.param_regime == "heldout" for s in by("heldout_regime"))
    assert all(s.max_attackers == 0 for s in by("benign"))
    assert {s.seed for s in specs} == {s for sp in h2.splits for s in sp.seeds}


# ------------------------------------------------------------------ metrics
def _frame(n_eps: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_eps):
        y = np.zeros(30, dtype=int)
        y[:2] = 1
        rows.append(pd.DataFrame({"split": "heldout_family" if e % 2 else "heldout_policy", "episode": e,
                                  "label": y, "active": True, "agent_type": np.where(y, "bad", "good"),
                                  "perfect": y + rng.uniform(0, 0.5, 30), "noisy": rng.uniform(0, 1, 30)}))
    return pd.concat(rows, ignore_index=True)


def test_paired_bootstrap_diff_detects_a_real_gap_and_not_a_tie():
    f = _frame()
    d, lo, hi = paired_bootstrap_diff(f, "perfect", "noisy", n_boot=300)
    assert d > 0.5 and lo > 0 and lo <= d <= hi
    d, lo, hi = paired_bootstrap_diff(f, "noisy", "noisy", n_boot=100)
    assert d == lo == hi == 0.0
    assert np.isnan(paired_bootstrap_diff(f.assign(label=0), "perfect", "noisy", n_boot=10)[0])


def test_evaluate_reports_false_alert_rate_and_groups():
    f = _frame()
    groups = {"heldout_pooled": ["heldout_family", "heldout_policy"], "heldout_family": ["heldout_family"]}
    m = evaluate(f, ["perfect", "noisy"], {"perfect": 1.0, "noisy": 0.5}, groups, n_boot=50)
    p = m[(m["group"] == "heldout_pooled") & (m["model"] == "perfect")].iloc[0]
    assert p["auprc"] == 1.0 and p["recall"] == 1.0 and p["false_alert_rate"] == 0.0 and p["n"] == 600
    q = m[(m["group"] == "heldout_pooled") & (m["model"] == "noisy")].iloc[0]
    assert 0.3 < q["false_alert_rate"] < 0.7


def _verdict_inputs(gap: float, fa_ref: float):
    comps = list(COMPARATORS)
    diffs = pd.DataFrame([{"group": g, "comparator": c, "auprc_diff": gap, "diff_lo": gap - 0.05,
                           "diff_hi": gap + 0.05, "significant": gap - 0.05 > 0}
                          for g in ("heldout_pooled", "heldout_family") for c in comps])
    met = [{"group": "heldout_pooled", "model": m, "auprc": 0.5, "false_alert_rate": 0.0} for m in comps]
    met += [{"group": "heldout_pooled", "model": "gnn_coevo", "auprc": 0.5 + gap, "false_alert_rate": 0.0},
            {"group": "benign", "model": "gnn_coevo", "auprc": np.nan, "false_alert_rate": fa_ref},
            {"group": "benign", "model": "gnn_m3", "auprc": np.nan, "false_alert_rate": 0.002}]
    return pd.DataFrame(met), diffs


def test_h2_verdict_rule():
    h2 = H2Config()
    assert h2_verdict(*_verdict_inputs(0.2, 0.005), h2)["h2_supported"]
    assert not h2_verdict(*_verdict_inputs(0.02, 0.005), h2)["h2_supported"]  # interval touches 0
    v = h2_verdict(*_verdict_inputs(0.2, 0.05), h2)  # too many benign false alerts
    assert not v["h2_supported"] and v["beats_all_comparators"] and not v["false_alert_ok"]
    assert v["by_split"]["heldout_family"]["beats_all_comparators"]


def test_paired_differences_skip_groups_without_positives():
    f = _frame()
    groups = {"heldout_pooled": ["heldout_family", "heldout_policy"], "none": ["nothing"]}
    d = paired_differences(f, "perfect", ["noisy"], groups, n_boot=50)
    assert list(d["group"]) == ["heldout_pooled"] and bool(d["significant"].iloc[0])

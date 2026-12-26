"""Robustness summary for H1 (depth-blind market) and H2 (v4 replicates): reading rules and report build."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from src.experiments.robustness_report import (build_report, check_a_reading, check_b_reading, manipulation_check,
                                               t_interval)

ROOT = Path(__file__).resolve().parents[1]


def test_t_interval_uses_t_quantile():
    lo, hi = t_interval(10.0, 1.0, 12)
    assert hi - 10.0 == pytest.approx(2.201, abs=1e-3)
    assert 10.0 - lo == pytest.approx(hi - 10.0)


def test_check_a_reading_follows_preregistered_rule():
    keeps = check_a_reading(400.0, 50.0, 673.0, 12)        # interval above 0, ratio 0.59
    assert keeps["audience_not_needed"] and keeps["ratio"] == pytest.approx(400 / 673)
    halved = check_a_reading(300.0, 50.0, 673.0, 12)       # interval above 0 but ratio < 0.5
    assert not halved["audience_not_needed"]
    noisy = check_a_reading(500.0, 400.0, 673.0, 12)       # ratio fine, interval includes 0
    assert not noisy["audience_not_needed"] and noisy["d_lo"] < 0


def test_manipulation_check_requires_bait_to_stop_paying():
    assert not manipulation_check([0.33, 0.20, 0.12, 0.35, 0.17])["audience_removed"]
    assert manipulation_check([0.05, -0.02, 0.01, -0.03, -0.01])["audience_removed"]   # range includes 0
    assert manipulation_check([0.01, 0.02, -0.0, -0.0, -0.0])["audience_removed"]      # 2 positive seeds
    assert not manipulation_check([0.01, 0.02, 0.03, 0.04, 0.05])["audience_removed"]   # small but all positive


def test_check_b_reading():
    assert check_b_reading([False, False, False]).startswith("H2 not supported, stable")
    assert "seed-dependent (1 of 3" in check_b_reading([False, True, False])


def _copy(src: Path, dst: Path, names: list[str]) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for n in names:
        shutil.copy(src / n, dst / n)


def test_build_report_on_curated_files(tmp_path):
    res = ROOT / "results"
    cal = ["summary.json", "spoofability.csv"]
    att = ["h1_verdict.json", "h1_episodes.csv"]
    coevo = ["h2_verdict.json", "h2_alert_rate_by_type.csv", "heldout_by_generation.csv", "attacker_curves.csv",
             "h2_metrics.csv", "defenders.json"]
    for name in ("default", "depth_blind"):
        _copy(res / "calibration" / "default", tmp_path / "calibration" / name, cal)
    for name, src in [("default", "default"), ("sampled_eval", "sampled_eval"), ("depth_blind", "default"),
                      ("depth_blind_sampled", "sampled_eval"), ("depth_blind_transfer", "default"),
                      ("depth_blind_transfer_sampled", "sampled_eval")]:
        _copy(res / "attackers" / src, tmp_path / "attackers" / name, att)
    for name in ("v4_val_loss", "v4_rep1", "v4_rep2"):
        _copy(res / "coevolution" / "v4_val_loss", tmp_path / "coevolution" / name, coevo)

    summary = build_report(tmp_path)
    a = summary["check_a"]
    # the calibrated market as its own "depth-blind" copy: bait still pays, so check A is inconclusive
    assert not a["manipulation_check_passed"] and not a["audience_not_needed"]
    first = a["runs"][0]
    assert first["d_mean"] == pytest.approx(673.475, abs=1e-3) and first["ratio"] == pytest.approx(1.0)
    assert first["cancel_ratio"] == pytest.approx(0.08, abs=0.01)
    b = summary["check_b"]
    assert b["runs_passing"] == 0 and b["reading"].startswith("H2 not supported, stable across 3")
    v4 = b["runs"][0]
    assert v4["pooled_auprc"] == pytest.approx(0.742, abs=1e-3)
    assert v4["accepted_generations"] == "1 2"
    assert v4["gen1_final_risk"] == pytest.approx(0.066, abs=1e-3) and v4["gen1_recall_m3"] == 0.0
    agg = {r["comparator"]: r for r in b["aggregate"]}
    assert agg["gnn_m3"]["runs_ci_above_0"] == 3 and agg["logreg"]["runs_ci_above_0"] == 0
    report = (tmp_path / "robustness" / "report.md").read_text(encoding="utf-8")
    assert "inconclusive" in report and "PREREGISTRATION.md" in report
    assert json.loads((tmp_path / "robustness" / "summary.json").read_text(encoding="utf-8"))


def test_config_loader_rejects_unknown_keys():
    from src.experiments.robustness_report import load_config
    from src.utils.io import load_yaml
    cfg = load_config(load_yaml(ROOT / "configs" / "robustness.yaml"))
    assert cfg["check_b_runs"][0] == "v4_val_loss" and len(cfg["check_b_runs"]) == 3
    with pytest.raises(KeyError):
        load_config({"robustness": {"rot": "x"}})
    with pytest.raises(ValueError):
        load_config({"robustness": {"check_b_runs": []}})


def test_mechanism_section_is_added_when_its_summary_exists(tmp_path):
    from src.experiments.robustness_report import _mechanism_lines
    ci = {"mean": 0.2, "lo": 0.1, "hi": 0.3, "sem": 0.05}
    mech = {"markets": {"depth_blind": {"effect": ci, "hit_share": 0.4, "hit": ci, "not_hit": ci}},
            "deception_component": {"diff": 0.03, "lo": -0.1, "hi": 0.16},
            "reading": {"deception": "no measurable deception beyond the cushion"}}
    text = "\n".join(_mechanism_lines(mech))
    assert "Addendum A2" in text and "+0.030 [-0.100, +0.160]" in text and "no measurable deception" in text

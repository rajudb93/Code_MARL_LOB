"""Spoof mechanism experiment: instrumentation leaves trading unchanged, cycles pair, summaries follow the rule."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.calibration.spoofability import SpoofabilityConfig, run_spoof_arm
from src.experiments.spoof_mechanism import (SpoofMechanismConfig, load_config, reading, run_arm, summarise, welch)
from src.simulator.config import SimulationConfig
from src.utils.io import load_yaml

ROOT = Path(__file__).resolve().parents[1]


def test_shipped_config_loads_and_matches_the_calibration_spoofer():
    sim, cfg = load_config(load_yaml(ROOT / "configs" / "spoof_mechanism.yaml"))
    cal = load_yaml(ROOT / "configs" / "calibration.yaml")["calibration"]["spoofability"]
    for k, v in cal["spoofer"].items():
        assert getattr(cfg.spoofer, k) == v
    assert cfg.duration_s == cal["duration_s"] and set(cfg.markets) == {"calibrated", "depth_blind"}
    with pytest.raises(KeyError):
        load_config({"spoof_mechanism": {}, "extra": 1})


@pytest.mark.parametrize("use_bait", [True, False])
def test_instrumented_spoofer_trades_exactly_like_the_positive_control(use_bait):
    sim = SimulationConfig()
    cfg = SpoofMechanismConfig(seeds=[3], duration_s=1_200.0, workers=1)
    cycles = run_arm(sim, cfg, "calibrated", 3, use_bait)
    ref = run_spoof_arm(sim, SpoofabilityConfig(duration_s=1_200.0, spoofer=cfg.spoofer), 3, use_bait)
    g = cycles[cycles["qty"] > 0]
    assert len(cycles) > 10
    assert (g["edge"] * g["qty"]).sum() / g["qty"].sum() == pytest.approx(ref.execution_edge)
    assert cycles.attrs["execution_edge"] == pytest.approx(ref.execution_edge)
    if not use_bait:
        assert (cycles["bait_hit"] == 0).all()


def _toy_cycles() -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(0)
    for market, gain_hit, gain_not in (("calibrated", 1.0, 0.3), ("depth_blind", 1.0, 0.0)):
        for seed in range(6):
            for c in range(40):
                hit = int(c % 4 == 0) * 500
                base = rng.normal()
                rows.append({"market": market, "seed": seed, "arm": "control", "cycle": c, "time_s": c, "side": 1,
                             "qty": 100, "edge": base, "bait_hit": 0})
                gain = gain_hit if hit else gain_not
                rows.append({"market": market, "seed": seed, "arm": "bait", "cycle": c, "time_s": c, "side": 1,
                             "qty": 100, "edge": base + gain + 0.01 * rng.normal(), "bait_hit": hit})
    return pd.DataFrame(rows)


def test_summarise_splits_hit_and_not_hit_cycles_and_reads_the_rule():
    seeds, summary = summarise(_toy_cycles())
    blind, cal = summary["markets"]["depth_blind"], summary["markets"]["calibrated"]
    assert blind["hit_share"] == pytest.approx(0.25)
    assert blind["hit"]["mean"] == pytest.approx(1.0, abs=0.02) and abs(blind["not_hit"]["mean"]) < 0.02
    assert cal["not_hit"]["mean"] == pytest.approx(0.3, abs=0.02)
    assert summary["deception_component"]["diff"] == pytest.approx(0.75 * 0.3, abs=0.02)
    read = reading(summary)
    assert read["deception"] == "depth readers add a measurable part"
    assert read["cushion"].startswith("supported")
    assert len(seeds) == 12


def test_welch_matches_scipy():
    from scipy import stats
    a, b = np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.5, 0.7, 0.2, 0.9, 1.1])
    w = welch(a, b)
    t = stats.ttest_ind(a, b, equal_var=False)
    assert w["diff"] / w["se"] == pytest.approx(t.statistic)


def test_offsets_are_summarised_separately_against_one_control():
    from src.experiments.spoof_mechanism import reading_offsets, summarise_offsets
    base = _toy_cycles()
    bait = base[base["arm"] == "bait"]
    far = bait.assign(edge=base.loc[base["arm"] == "control", "edge"].to_numpy() + 0.001, bait_hit=0)
    cycles = pd.concat([base[base["arm"] == "control"].assign(offset=-1), bait.assign(offset=3), far.assign(offset=8)])
    seeds, summary = summarise_offsets(cycles, [3, 8])
    assert set(summary["offsets"]) == {"3", "8"} and set(seeds["offset"]) == {3, 8}
    assert summary["offsets"]["8"]["markets"]["depth_blind"]["effect"]["mean"] == pytest.approx(0.001, abs=1e-3)
    read = reading_offsets(summary["offsets"])
    assert read["deception_3_ticks"] == "depth readers add a measurable part at 3 ticks"
    assert "8 ticks" in read["touch_channel"]
    with pytest.raises(ValueError):
        load_config({"spoof_mechanism": {"bait_offsets": [-1]}})

"""Stylised-fact checks on synthetic series with known properties, plus the pipeline."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.calibration.bars import make_bars
from src.calibration.runner import CalibrationConfig, load_configs, run_calibration
from src.calibration.spoofability import SpoofabilityConfig
from src.calibration.stylized_facts import (
    FactThresholds,
    acf,
    check_heavy_tails,
    check_linear_autocorrelation,
    check_volatility_clustering,
    check_volume_volatility,
    evaluate_stylized_facts,
    hill_tail_index,
    ljung_box,
)
from src.simulator.config import SimulationConfig
from src.utils.io import load_yaml

TH = FactThresholds()
N = 5000


def garch_t(n: int, seed: int) -> np.ndarray:
    """GARCH(1,1) with Student-t(5) innovations: heavy tails + volatility clustering."""
    rng = np.random.default_rng(seed)
    omega, a, b = 1e-6, 0.1, 0.85
    var = omega / (1 - a - b)
    r = np.empty(n)
    for i in range(n):
        z = rng.standard_t(5) / np.sqrt(5 / 3)
        r[i] = np.sqrt(var) * z
        var = omega + a * r[i] ** 2 + b * var
    return r


@pytest.fixture(scope="module")
def gaussian():
    return np.random.default_rng(0).normal(0, 1e-3, N)


@pytest.fixture(scope="module")
def garch():
    return garch_t(N, 1)


def test_acf_matches_known_ar1():
    rng = np.random.default_rng(2)
    x = np.zeros(20_000)
    for i in range(1, len(x)):
        x[i] = 0.6 * x[i - 1] + rng.standard_normal()
    rho = acf(x, 3)
    assert rho == pytest.approx([0.6, 0.36, 0.216], abs=0.03)


def test_ljung_box_rejects_only_dependent_series(gaussian):
    _, p_iid = ljung_box(gaussian, 10)
    ar = np.convolve(gaussian, [1, 0.5], mode="valid")
    _, p_ar = ljung_box(ar, 10)
    assert p_iid > 0.01 and p_ar < 1e-10


def test_hill_estimator_recovers_pareto_index():
    rng = np.random.default_rng(3)
    x = rng.pareto(3.0, 200_000) + 1.0  # tail index 3
    assert hill_tail_index(x, 0.02) == pytest.approx(3.0, rel=0.1)


def test_heavy_tails(gaussian, garch):
    assert not check_heavy_tails(gaussian, TH).passed
    res = check_heavy_tails(garch, TH)
    assert res.passed and res.metrics["excess_kurtosis"] > 1


def test_volatility_clustering(gaussian, garch):
    assert not check_volatility_clustering(gaussian, TH).passed
    shuffled = np.random.default_rng(0).permutation(garch)
    assert not check_volatility_clustering(shuffled, TH).passed
    assert check_volatility_clustering(garch, TH).passed


def test_linear_autocorrelation(gaussian, garch):
    assert check_linear_autocorrelation(gaussian, TH).passed
    assert check_linear_autocorrelation(garch, TH).passed
    rng = np.random.default_rng(4)
    ar = np.zeros(N)
    for i in range(1, N):
        ar[i] = 0.3 * ar[i - 1] + rng.standard_normal()
    res = check_linear_autocorrelation(ar, TH)
    assert not res.passed and res.metrics["acf_lag1"] == pytest.approx(0.3, abs=0.05)


def test_volume_volatility(garch):
    rng = np.random.default_rng(5)
    linked = 1000 * np.abs(garch) / np.abs(garch).mean() + rng.exponential(300, N)
    independent = rng.exponential(1000, N)
    assert check_volume_volatility(linked, garch, TH).passed
    assert not check_volume_volatility(independent, garch, TH).passed
    with pytest.raises(ValueError):
        check_volume_volatility(independent[:-1], garch, TH)


def test_evaluate_returns_all_four_facts(garch):
    names = [f.name for f in evaluate_stylized_facts(garch, np.abs(garch) * 1e6)]
    assert names == [
        "heavy_tails", "volatility_clustering",
        "no_linear_autocorrelation", "volume_volatility_correlation",
    ]


def test_make_bars_aggregates_mid_and_volume():
    l1 = pd.DataFrame({"time": np.arange(1, 61, dtype=float), "mid": np.linspace(100, 160, 60)})
    trades = pd.DataFrame({"time": [5.0, 15.0, 15.5, 59.0], "quantity": [10, 20, 30, 40]})
    bars = make_bars(l1, trades, bar_seconds=10, warmup_s=10)
    assert list(bars["end_time"]) == [20, 30, 40, 50, 60]
    assert list(bars["volume"]) == [50, 0, 0, 0, 40]  # 5.0 is inside warm-up
    mid_at = dict(zip(l1["time"], l1["mid"]))
    assert bars["mid"].iloc[0] == mid_at[20.0]
    assert bars["log_return"].iloc[0] == pytest.approx(np.log(mid_at[20.0] / mid_at[10.0]))


def test_yaml_config_matches_code_defaults():
    sim, cal = load_configs(load_yaml(Path(__file__).parents[1] / "configs" / "calibration.yaml"))
    assert sim == SimulationConfig()
    assert cal.bar_seconds > 0 and len(cal.seeds) >= 3
    assert min(cal.seeds) >= 100  # held-out seeds; parameters were tuned on seeds 0-3
    assert cal.spoofability.enabled


def test_unknown_config_keys_rejected():
    with pytest.raises(KeyError):
        SimulationConfig.from_dict({"noise": {"cout": 3}})
    with pytest.raises(KeyError):
        load_configs({"simulaton": {}})


def test_calibration_pipeline_writes_outputs(tmp_path):
    sim = dataclasses.replace(SimulationConfig(), duration_s=1800.0, warmup_s=120.0)
    cal = CalibrationConfig(
        run_name="t", seeds=[0], bar_seconds=10, output_dir=str(tmp_path), workers=1,
        spoofability=SpoofabilityConfig(enabled=False),
    )
    report = run_calibration(sim, cal, log=False)
    run_dir = tmp_path / "t"
    for name in ("summary.csv", "summary.json", "report.md", "config_used.yaml"):
        assert (run_dir / name).exists()
    for name in ("price_path", "return_distribution", "autocorrelation",
                 "volume_volatility", "activity_timeseries"):
        assert (run_dir / "seed_0" / f"{name}.png").stat().st_size > 10_000
    summary = json.loads((run_dir / "summary.json").read_text())
    assert set(summary["pass_rates"]) == set(report.pass_rates)
    assert len(report.outcomes[0].bars) == (1800 - 120) // 10
    # Statistical validity is checked by the full calibration run, not by this 30-minute smoke test.
    assert len(report.outcomes[0].facts) == 4 and report.spoofability is None

"""Benchmark config loading and an end-to-end mini run."""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from src.evaluation.defender_benchmark import (
    BenchmarkConfig,
    SplitConfig,
    load_benchmark_config,
    run_benchmark,
)
from src.simulator.config import SimulationConfig
from src.utils.io import load_yaml


def test_config_file_loads_with_disjoint_splits():
    sim, bench = load_benchmark_config(load_yaml("configs/defender.yaml"))
    assert sim == SimulationConfig()  # the calibrated market
    names = [s.name for s in bench.splits]
    assert names == ["train", "val", "test", "test_heldout"]
    seeds = [set(s.seeds) for s in bench.splits]
    assert all(a.isdisjoint(b) for i, a in enumerate(seeds) for b in seeds[i + 1:])
    train_types = set(bench.splits[0].attacker_types)
    assert train_types.isdisjoint(bench.splits[3].attacker_types)  # held-out types never trained on
    with pytest.raises(KeyError):
        load_benchmark_config({"benchmark": {"not_a_key": 1}})


def test_overlapping_splits_are_rejected():
    with pytest.raises(ValueError):
        BenchmarkConfig(splits=[SplitConfig("train", 0, 3), SplitConfig("val", 2, 2)])


@pytest.mark.slow
def test_benchmark_runs_end_to_end(tmp_path):
    bench = BenchmarkConfig(
        output_dir=str(tmp_path), run_name="mini", workers=1, n_boot=20, make_plots=True,
        splits=[SplitConfig("train", 1, 2), SplitConfig("val", 3, 1), SplitConfig("test", 4, 1),
                SplitConfig("test_heldout", 5, 1, ["wash_trader"])],
    )
    bench = dataclasses.replace(
        bench,
        episode=dataclasses.replace(bench.episode, duration_s=780.0, inject_start_min_s=30.0,
                                    inject_start_max_s=200.0, zero_attacker_prob=0.0),
        gnn=dataclasses.replace(bench.gnn, epochs=1, hidden=16),
        pnn=dataclasses.replace(bench.pnn, epochs=1),
        first_snapshot_s=600.0,
    )
    result = run_benchmark(SimulationConfig(), bench, log=lambda _: None)
    models = {"gnn", "gnn_static", "rules", "gbm", "logreg", "pnn"}
    assert set(result.metrics["model"]) == models
    assert set(result.metrics["split"]) == {"val", "test", "test_heldout"}
    for name in ("report.md", "metrics.csv", "scores_final.csv", "pr_curves.png", "config_used.yaml",
                 "alert_rate_by_type.csv", "pnn_shape_functions.png"):
        assert (result.run_dir / name).exists(), name
    scores = pd.read_csv(result.run_dir / "scores_final.csv")
    assert scores["label"].sum() >= 1 and scores[sorted(models)].notna().all().all()

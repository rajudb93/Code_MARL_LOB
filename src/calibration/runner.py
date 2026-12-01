"""Runs the simulator over several seeds and checks the stylised facts and spoofability.

Seeds (and the spoof/control arms of the spoofability check) run in parallel
worker processes. Each worker uses single-threaded BLAS, because several
multi-threaded OpenBLAS pools exhaust memory on small machines. Results do not
depend on the number of workers: every run is seeded independently.

Outputs (under ``<output_dir>/<run_name>/``):
- ``seed_<s>/``: diagnostic plots, ``bars.csv``, ``facts.json``, ``agents.csv``
- ``summary.csv``: one row per (seed, fact) with pass/fail and key metric
- ``spoofability.csv``: paired spoof-vs-control results per seed
- ``summary.json``: everything above plus aggregate pass rates
- ``report.md``: human-readable report
- ``config_used.yaml``: the exact configuration of the run
"""

from __future__ import annotations

import dataclasses
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.calibration.bars import make_bars
from src.calibration.plots import make_all_plots
from src.calibration.spoofability import SpoofabilityConfig, run_spoof_arm, summarise
from src.calibration.stylized_facts import FactResult, FactThresholds, evaluate_stylized_facts
from src.simulator.config import SimulationConfig, from_dict
from src.simulator.market import run_simulation
from src.utils.io import save_json, save_yaml

KEY_METRIC = {
    "heavy_tails": "excess_kurtosis",
    "volatility_clustering": "mean_acf_abs_returns",
    "no_linear_autocorrelation": "acf_lag1",
    "volume_volatility_correlation": "spearman_rho",
}
_SINGLE_THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


@dataclass
class CalibrationConfig:
    run_name: str = "default"
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    bar_seconds: float = 30.0
    output_dir: str = "results/calibration"
    make_plots: bool = True
    min_pass_fraction: float = 1.0
    workers: int = 4
    thresholds: FactThresholds = field(default_factory=FactThresholds)
    spoofability: SpoofabilityConfig = field(default_factory=SpoofabilityConfig)


@dataclass
class SeedOutcome:
    seed: int
    facts: list[FactResult]
    bars: pd.DataFrame
    wall_time_s: float
    num_trades: int
    num_wakeups: int


@dataclass
class CalibrationReport:
    run_dir: Path
    outcomes: list[SeedOutcome]
    pass_rates: dict[str, float]
    spoofability: dict | None
    passed: bool


def load_configs(raw: dict[str, Any]) -> tuple[SimulationConfig, CalibrationConfig]:
    unknown = set(raw) - {"simulation", "calibration"}
    if unknown:
        raise KeyError(f"unknown top-level config keys: {sorted(unknown)}")
    sim = SimulationConfig.from_dict(raw.get("simulation") or {})
    cal = from_dict(CalibrationConfig, raw.get("calibration") or {})
    return sim, cal


def run_seed(sim_cfg: SimulationConfig, cal: CalibrationConfig, seed: int, seed_dir: Path | None) -> SeedOutcome:
    # Stylised facts need trades and L1 only; the event log is not recorded.
    cfg = dataclasses.replace(sim_cfg, seed=seed, record_events=False)
    start = time.perf_counter()
    result = run_simulation(cfg)
    wall = time.perf_counter() - start
    bars = make_bars(result.l1, result.trades, cal.bar_seconds, cfg.warmup_s)
    facts = evaluate_stylized_facts(bars["log_return"].to_numpy(), bars["volume"].to_numpy(), cal.thresholds)
    if seed_dir is not None:
        seed_dir.mkdir(parents=True, exist_ok=True)
        bars.to_csv(seed_dir / "bars.csv", index=False)
        result.agents.to_csv(seed_dir / "agents.csv", index=False)
        save_json([f.to_dict() for f in facts], seed_dir / "facts.json")
        if cal.make_plots:
            make_all_plots(result.l1, bars, seed_dir, cfg.warmup_s)
    return SeedOutcome(seed, facts, bars, wall, len(result.trades), result.num_wakeups)


def run_calibration(
    sim_cfg: SimulationConfig, cal: CalibrationConfig, log: bool = True
) -> CalibrationReport:
    run_dir = Path(cal.output_dir) / cal.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(
        {"simulation": sim_cfg.to_dict(), "calibration": dataclasses.asdict(cal)},
        run_dir / "config_used.yaml",
    )
    spoof_on = cal.spoofability.enabled
    arms = [(s, bait) for s in cal.seeds for bait in (True, False)] if spoof_on else []
    workers = max(1, min(cal.workers, len(cal.seeds) + len(arms)))
    start = time.perf_counter()
    if workers == 1:
        outcomes = [run_seed(sim_cfg, cal, s, run_dir / f"seed_{s}") for s in cal.seeds]
        spoof_runs = [run_spoof_arm(sim_cfg, cal.spoofability, s, bait) for s, bait in arms]
    else:
        saved = {k: os.environ.get(k) for k in _SINGLE_THREAD_ENV}
        os.environ.update({k: "1" for k in _SINGLE_THREAD_ENV})  # inherited by spawned workers
        try:
            with ProcessPoolExecutor(workers) as pool:
                seed_futs = [pool.submit(run_seed, sim_cfg, cal, s, run_dir / f"seed_{s}") for s in cal.seeds]
                spoof_futs = [pool.submit(run_spoof_arm, sim_cfg, cal.spoofability, s, b) for s, b in arms]
                outcomes = [f.result() for f in seed_futs]
                spoof_runs = [f.result() for f in spoof_futs]
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    if log:
        for o in outcomes:
            status = ", ".join(f"{f.name}={'PASS' if f.passed else 'FAIL'}" for f in o.facts)
            print(f"[seed {o.seed}] {o.wall_time_s:.1f}s, {o.num_trades} trades, "
                  f"{len(o.bars)} bars: {status}", flush=True)

    fact_names = [f.name for f in outcomes[0].facts]
    pass_rates = {
        name: float(np.mean([next(f for f in o.facts if f.name == name).passed for o in outcomes]))
        for name in fact_names
    }
    spoof_summary = summarise(spoof_runs, cal.spoofability) if spoof_on else None
    if log and spoof_summary:
        print(f"[spoofability] mean paired effect {spoof_summary['mean_effect_cents']:+.3f} c/share, "
              f"positive in {spoof_summary['positive_fraction']:.0%} of seeds: "
              f"{'PASS' if spoof_summary['passed'] else 'FAIL'}", flush=True)
    passed = all(rate >= cal.min_pass_fraction for rate in pass_rates.values())
    if spoof_summary is not None:
        passed = passed and spoof_summary["passed"]
    if log:
        print(f"[total] {time.perf_counter() - start:.0f}s wall with {workers} worker(s)", flush=True)
    report = CalibrationReport(run_dir, outcomes, pass_rates, spoof_summary, passed)
    _write_summary(report, sim_cfg, cal)
    return report


def summary_frame(outcomes: list[SeedOutcome]) -> pd.DataFrame:
    rows = []
    for o in outcomes:
        for f in o.facts:
            rows.append({
                "seed": o.seed,
                "fact": f.name,
                "passed": f.passed,
                "key_metric": KEY_METRIC[f.name],
                "value": f.metrics[KEY_METRIC[f.name]],
                **{f"m_{k}": v for k, v in f.metrics.items()},
            })
    return pd.DataFrame(rows)


def _write_summary(report: CalibrationReport, sim_cfg: SimulationConfig, cal: CalibrationConfig) -> None:
    df = summary_frame(report.outcomes)
    df.to_csv(report.run_dir / "summary.csv", index=False)
    if report.spoofability is not None:
        pd.DataFrame(report.spoofability["per_seed"]).to_csv(report.run_dir / "spoofability.csv", index=False)
    save_json(
        {
            "run_name": cal.run_name,
            "passed": report.passed,
            "min_pass_fraction": cal.min_pass_fraction,
            "pass_rates": report.pass_rates,
            "spoofability": report.spoofability,
            "seeds": [
                {
                    "seed": o.seed,
                    "wall_time_s": o.wall_time_s,
                    "num_trades": o.num_trades,
                    "num_wakeups": o.num_wakeups,
                    "num_bars": len(o.bars),
                    "facts": [f.to_dict() for f in o.facts],
                }
                for o in report.outcomes
            ],
        },
        report.run_dir / "summary.json",
    )
    (report.run_dir / "report.md").write_text(_markdown(report, df, sim_cfg, cal), encoding="utf-8")


def _markdown(report: CalibrationReport, df: pd.DataFrame, sim_cfg: SimulationConfig, cal: CalibrationConfig) -> str:
    th = cal.thresholds
    verdict = "PASS" if report.passed else "FAIL"
    lines = [
        f"# Stylised-fact calibration report: `{cal.run_name}`",
        "",
        f"**Overall: {verdict}**. Every fact must pass in at least "
        f"{cal.min_pass_fraction:.0%} of seeds"
        + (", and the spoofability positive control must pass." if report.spoofability else "."),
        "",
        f"- Seeds: {', '.join(map(str, cal.seeds))}",
        f"- Session length: {sim_cfg.duration_s / 3600:.2f} h simulated, "
        f"warm-up {sim_cfg.warmup_s:.0f} s excluded",
        f"- Bars: {cal.bar_seconds:.0f} s mid-price log returns",
        f"- Agents: {sim_cfg.noise.count} noise, {sim_cfg.value.count} value, "
        f"{sim_cfg.momentum.count} momentum, {sim_cfg.imbalance.count} order-book-imbalance, "
        f"{sim_cfg.market_maker.count} market maker",
        f"- Tick size: {sim_cfg.rules.tick_size} cent(s)",
        "",
        "## Pass rates",
        "",
        "| Fact | Criterion | Pass rate | Mean key metric |",
        "|---|---|---|---|",
    ]
    for o_fact in report.outcomes[0].facts:
        name = o_fact.name
        sub = df[df["fact"] == name]
        lines.append(
            f"| {name} | {o_fact.criterion} | {report.pass_rates[name]:.0%} | "
            f"{KEY_METRIC[name]} = {sub['value'].mean():.3f} |"
        )
    lines += ["", "## Per-seed results", ""]
    lines += [
        "| Seed | Bars | Trades | Excess kurtosis | Hill index | Mean ACF(\\|r\\|) | LB p(\\|r\\|) "
        "| ACF(r,1) | Mean \\|ACF(r)\\| | Spearman(vol, \\|r\\|) | All pass |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for o in report.outcomes:
        m = {f.name: f.metrics for f in o.facts}
        lines.append(
            f"| {o.seed} | {len(o.bars)} | {o.num_trades} | "
            f"{m['heavy_tails']['excess_kurtosis']:.2f} | {m['heavy_tails']['hill_tail_index']:.2f} | "
            f"{m['volatility_clustering']['mean_acf_abs_returns']:.3f} | "
            f"{m['volatility_clustering']['ljung_box_p_abs']:.1e} | "
            f"{m['no_linear_autocorrelation']['acf_lag1']:.3f} | "
            f"{m['no_linear_autocorrelation']['mean_abs_acf']:.3f} | "
            f"{m['volume_volatility_correlation']['spearman_rho']:.3f} | "
            f"{'yes' if all(f.passed for f in o.facts) else 'no'} |"
        )
    sp = report.spoofability
    if sp is not None:
        sc = cal.spoofability.spoofer
        lines += [
            "",
            "## Spoofability (positive control for H1)",
            "",
            f"**{'PASS' if sp['passed'] else 'FAIL'}**: {sp['criterion']}. A scripted spoofer rests "
            f"{sc.bait_levels} x {sc.bait_size} shares of bait on the opposite side for {sc.lead_s:.0f} s, "
            f"cancels it, then trades {sc.trade_size} shares (every {sc.period_s:.0f} s, "
            f"{cal.spoofability.duration_s / 3600:.1f} h runs). The control makes the same trades without "
            "bait, on the same seed and fundamental path. Execution edge = cents per share better than "
            "the mid when the bait was placed.",
            "",
            f"Mean paired effect: **{sp['mean_effect_cents']:+.3f} c/share** "
            f"(SEM {sp['sem_effect_cents']:.3f}), positive in {sp['positive_fraction']:.0%} of seeds.",
            "",
            "| Seed | Edge with bait | Edge control | Effect | Bait fill rate | P&L with bait ($) | P&L control ($) |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in sp["per_seed"]:
            lines.append(
                f"| {r['seed']} | {r['edge_spoof']:+.3f} | {r['edge_control']:+.3f} | {r['effect']:+.3f} | "
                f"{r['bait_fill_rate']:.1%} | {r['pnl_spoof'] / 100:+,.0f} | {r['pnl_control'] / 100:+,.0f} |"
            )
    first = report.outcomes[0].seed
    lines += [
        "",
        "## Thresholds",
        "",
        f"- Lags tested: 1..{th.max_lag}; significance level alpha = {th.alpha}",
        f"- Heavy tails: excess kurtosis > {th.min_excess_kurtosis}, Jarque-Bera p < alpha "
        f"(Hill index on top {th.hill_tail_fraction:.0%} reported only)",
        f"- Volatility clustering: mean ACF(|r|) > {th.min_mean_abs_return_acf}, Ljung-Box(|r|) p < alpha",
        f"- No linear autocorrelation: |ACF(r,1)| < {th.max_abs_acf_lag1}, "
        f"mean |ACF(r)| < {th.max_mean_abs_acf}",
        f"- Volume-volatility: Spearman rho > {th.min_volume_volatility_corr}, p < alpha",
        "",
        f"## Plots (seed {first})",
        "",
    ]
    if cal.make_plots:
        for name in ("price_path", "return_distribution", "autocorrelation",
                     "volume_volatility", "activity_timeseries"):
            lines.append(f"![{name}](seed_{first}/{name}.png)")
            lines.append("")
    return "\n".join(lines) + "\n"

"""CLI: run the Milestone 1 stylised-fact calibration.

Usage:
    python -m src.experiments.run_calibration --config configs/calibration.yaml
    python -m src.experiments.run_calibration --config configs/calibration.yaml \
        --seeds 0 1 --duration 3600 --run-name quick
"""

from __future__ import annotations

import argparse
import dataclasses
import sys

from src.calibration.runner import load_configs, run_calibration
from src.utils.io import load_yaml


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/calibration.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", help="override calibration.seeds")
    parser.add_argument("--duration", type=float, help="override simulation.duration_s (seconds)")
    parser.add_argument("--run-name", help="override calibration.run_name")
    parser.add_argument("--output-dir", help="override calibration.output_dir")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--workers", type=int, help="override calibration.workers (parallel processes)")
    parser.add_argument("--no-spoofability", action="store_true", help="skip the spoofability check")
    parser.add_argument("--strict", action="store_true", help="exit with code 1 if calibration fails")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    sim, cal = load_configs(load_yaml(args.config))
    if args.duration is not None:
        sim = dataclasses.replace(sim, duration_s=args.duration)
    overrides = {}
    if args.seeds:
        overrides["seeds"] = args.seeds
    if args.run_name:
        overrides["run_name"] = args.run_name
    if args.output_dir:
        overrides["output_dir"] = args.output_dir
    if args.no_plots:
        overrides["make_plots"] = False
    if args.workers:
        overrides["workers"] = args.workers
    if args.no_spoofability:
        overrides["spoofability"] = dataclasses.replace(cal.spoofability, enabled=False)
    cal = dataclasses.replace(cal, **overrides)

    report = run_calibration(sim, cal)
    print()
    for name, rate in report.pass_rates.items():
        print(f"  {name:32s} pass rate {rate:.0%}")
    if report.spoofability is not None:
        sp = report.spoofability
        print(f"  {'spoofability (positive control)':32s} {'PASS' if sp['passed'] else 'FAIL'} "
              f"(effect {sp['mean_effect_cents']:+.3f} c/share)")
    print(f"\nOverall: {'PASS' if report.passed else 'FAIL'}  ->  {report.run_dir / 'report.md'}")
    return 0 if (report.passed or not args.strict) else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""CLI: run the Milestone 3 defender benchmark (temporal hetero GNN vs baselines).

Usage:
    python -m src.experiments.run_defender_benchmark --config configs/defender.yaml
    python -m src.experiments.run_defender_benchmark --quick --run-name smoke
"""

from __future__ import annotations

import argparse
import dataclasses
import sys

from src.evaluation.defender_benchmark import MODEL_LABELS, SplitConfig, load_benchmark_config, run_benchmark
from src.utils.io import load_yaml


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/defender.yaml")
    parser.add_argument("--run-name", help="override benchmark.run_name")
    parser.add_argument("--workers", type=int, help="override benchmark.workers")
    parser.add_argument("--epochs", type=int, help="override benchmark.gnn.epochs")
    parser.add_argument("--no-cache", action="store_true", help="regenerate cached episodes")
    parser.add_argument("--no-ablation", action="store_true", help="skip the static-GNN ablation")
    parser.add_argument("--quick", action="store_true",
                        help="tiny smoke run: 4/2/2/2 episodes of 20 minutes, 3 GNN epochs")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    sim, bench = load_benchmark_config(load_yaml(args.config))
    if args.quick:
        scale = 1_200.0 / bench.episode.duration_s  # attacker start windows shrink with the shorter episodes
        splits = [SplitConfig(s.name, s.seed_start, n, s.attacker_types,
                              {k: (v * scale if k.startswith("attacker_start") else v) for k, v in s.episode.items()})
                  for s, n in zip(bench.splits, (4, 2, 2, 2))]
        bench = dataclasses.replace(
            bench, splits=splits, run_name="quick", n_boot=200,
            episode=dataclasses.replace(bench.episode, duration_s=1_200.0, inject_start_max_s=600.0),
            gnn=dataclasses.replace(bench.gnn, epochs=3),
        )
    overrides = {}
    if args.run_name:
        overrides["run_name"] = args.run_name
    if args.workers:
        overrides["workers"] = args.workers
    if args.no_cache:
        overrides["reuse_cache"] = False
    if args.no_ablation:
        overrides["run_static_ablation"] = False
    if args.epochs:
        overrides["gnn"] = dataclasses.replace(bench.gnn, epochs=args.epochs)
    bench = dataclasses.replace(bench, **overrides)

    result = run_benchmark(sim, bench, log=lambda msg: print(msg, flush=True))
    print()
    for split, part in result.metrics.groupby("split", sort=False):
        print(f"{split}:")
        for _, r in part.iterrows():
            print(f"  {MODEL_LABELS[r['model']]:44s} AUPRC {r['auprc']:.3f}  F1 {r['f1']:.3f}  "
                  f"P {r['precision']:.2f}  R {r['recall']:.2f}")
    print(f"\nReport: {result.run_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

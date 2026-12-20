"""CLI: Milestone 2 PPO attackers (train, H1 evaluation, Milestone 3 detector check).

Usage:
    python -m src.experiments.run_attacker_experiment --config configs/attacker.yaml
    python -m src.experiments.run_attacker_experiment --stage eval      # reuse trained policies
    python -m src.experiments.run_attacker_experiment --quick --run-name smoke
"""

from __future__ import annotations

import argparse
import dataclasses
import sys

from src.evaluation.attacker_eval import load_attacker_config, run_experiment
from src.utils.io import load_yaml


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/attacker.yaml")
    parser.add_argument("--stage", choices=["train", "eval", "all"], default="all")
    parser.add_argument("--run-name", help="override attacker.run_name")
    parser.add_argument("--workers", type=int, help="override attacker.workers")
    parser.add_argument("--timesteps", type=int, help="override attacker.ppo.total_timesteps")
    parser.add_argument("--quick", action="store_true",
                        help="smoke run: 1 seed per arm, 8k steps, 2-minute episodes, 2 eval and 1 detector seed")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    sim, cfg = load_attacker_config(load_yaml(args.config))
    if args.quick:
        cfg = dataclasses.replace(
            cfg, run_name="quick", train_seeds=cfg.train_seeds[:1], eval_seeds=cfg.eval_seeds[:2],
            detector_seeds=cfg.detector_seeds[:1],
            env=dataclasses.replace(cfg.env, episode_s=120.0),
            ppo=dataclasses.replace(cfg.ppo, total_timesteps=8_192, n_steps=512, n_envs=2),
        )
    overrides = {}
    if args.run_name:
        overrides["run_name"] = args.run_name
    if args.workers:
        overrides["workers"] = args.workers
    if args.timesteps:
        overrides["ppo"] = dataclasses.replace(cfg.ppo, total_timesteps=args.timesteps)
    cfg = dataclasses.replace(cfg, **overrides)

    result = run_experiment(sim, cfg, args.stage, log=lambda m: print(m, flush=True))
    if result is not None:
        print(f"\nH1 supported: {result.verdict['h1_supported']}")
        for arm, v in result.verdict["arms"].items():
            print(f"  {arm:18s} mean P&L ${v['mean_pnl_cents'] / 100:9.2f}  signature {v['spoofing_signature']}"
                  + (f"  paired vs no-cancel ${v['paired_pnl_vs_no_cancel_cents'] / 100:+.2f}"
                     if "paired_pnl_vs_no_cancel_cents" in v else ""))
        print(f"\nReport: {result.run_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

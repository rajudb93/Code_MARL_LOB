"""CLI: Milestone 4 co-evolution (attackers vs temporal GNN defender, policy archive) and the H2 evaluation.

Usage:
    python -m src.experiments.run_coevolution --config configs/coevolution.yaml
    python -m src.experiments.run_coevolution --stage eval            # re-evaluate a finished run
    python -m src.experiments.run_coevolution --quick                 # ~10 min smoke run

Needs the Milestone 2 policies (``results/attackers/default/policies``) and the Milestone 3 run with
its cache (``results/defender/default``). Every stage resumes from what is already on disk.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys

from src.evaluation.h2_evaluation import load_config, run_h2
from src.training.coevolution import load_state, run_coevolution
from src.utils.io import load_yaml, save_yaml


def quick(coevo, h2):
    """Tiny but complete: 2 generations, 1 attacker each, 7-minute episodes (2 snapshots)."""
    coevo = dataclasses.replace(
        coevo, run_name="quick", generations=2, attackers_per_generation=1, m3_replay_episodes=2,
        env=dataclasses.replace(coevo.env, episode_s=420.0),
        ppo=dataclasses.replace(coevo.ppo, total_timesteps=1_024, n_steps=256, n_envs=2, batch_size=64),
        episodes=dataclasses.replace(coevo.episodes, train_per_generation=2, val_per_generation=1),
        finetune=dataclasses.replace(coevo.finetune, epochs=1),
        best_response=dataclasses.replace(coevo.best_response, total_timesteps=512),
    )
    splits = [dataclasses.replace(s, num_episodes=2 if s.policy_source != "none" else 1) for s in h2.splits]
    h2 = dataclasses.replace(h2, splits=splits, diagnostic_seeds=h2.diagnostic_seeds[:1], n_boot=100)
    return coevo, h2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/coevolution.yaml")
    parser.add_argument("--stage", choices=["train", "eval", "all"], default="all")
    parser.add_argument("--run-name", help="override coevolution.run_name")
    parser.add_argument("--workers", type=int, help="override coevolution.workers")
    parser.add_argument("--quick", action="store_true", help="smoke run (see quick())")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    sim, coevo, h2 = load_config(load_yaml(args.config))
    if args.quick:
        coevo, h2 = quick(coevo, h2)
    overrides = {k: v for k, v in (("run_name", args.run_name), ("workers", args.workers)) if v}
    coevo = dataclasses.replace(coevo, **overrides)
    coevo.run_path.mkdir(parents=True, exist_ok=True)
    save_yaml({"simulation": sim.to_dict(), "coevolution": dataclasses.asdict(coevo), "h2": dataclasses.asdict(h2)},
              coevo.run_path / "config_used.yaml")
    log = lambda m: print(m, flush=True)  # noqa: E731

    state = run_coevolution(sim, coevo, log) if args.stage in ("train", "all") else load_state(coevo)
    if args.stage in ("eval", "all"):
        result = run_h2(sim, coevo, h2, state, log)
        v = result.verdict
        print(f"\nH2 supported: {v['h2_supported']}  (co-evolved pooled held-out PR-AUC {v['pooled_auprc']:.3f}, "
              f"best comparator {v['best_comparator']} {v['best_comparator_auprc']:.3f})")
        print(f"Report: {result.run_dir / 'report.md'}")
    return 0



if __name__ == "__main__":
    raise SystemExit(main())

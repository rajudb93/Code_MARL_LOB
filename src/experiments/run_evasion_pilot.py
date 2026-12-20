"""CLI: can one PPO attacker learn to evade a co-evolved defender? (see src/training/evasion_pilot.py)

Usage:
    python -m src.experiments.run_evasion_pilot --config configs/evasion_pilot.yaml
    python -m src.experiments.run_evasion_pilot --quick      # tiny smoke run

Needs a finished co-evolution run. Market, env, penalty and base PPO settings come from its config.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys

from src.evaluation.h2_evaluation import load_config
from src.simulator.config import from_dict
from src.training.evasion_pilot import PilotConfig, run_pilot
from src.utils.io import load_yaml, save_yaml


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/evasion_pilot.yaml")
    parser.add_argument("--quick", action="store_true", help="smoke run: 512 steps per arm, 2 evaluation markets")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    raw = load_yaml(args.config)
    unknown = set(raw) - {"coevolution_config", "pilot"}
    if unknown:
        raise KeyError(f"unknown top-level config keys: {sorted(unknown)}")
    sim, coevo, _ = load_config(load_yaml(raw["coevolution_config"]))
    pilot = from_dict(PilotConfig, raw["pilot"])
    if args.quick:
        small = {"total_timesteps": 512, "n_steps": 128, "n_envs": 2, "batch_size": 64}
        coevo = dataclasses.replace(coevo, env=dataclasses.replace(coevo.env, episode_s=420.0))
        pilot = dataclasses.replace(pilot, run_name="pilot_quick", eval_seeds=pilot.eval_seeds[:2],
                                    arms=[dataclasses.replace(a, ppo={**a.ppo, **small}) for a in pilot.arms])
    pilot.run_path.mkdir(parents=True, exist_ok=True)
    save_yaml({"simulation": sim.to_dict(), "coevolution": dataclasses.asdict(coevo),
               "pilot": dataclasses.asdict(pilot)}, pilot.run_path / "config_used.yaml")
    verdict = run_pilot(pilot, sim, coevo, lambda m: print(m, flush=True))
    print(verdict.round(3).to_string(index=False))
    print(f"Report: {pilot.run_path / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

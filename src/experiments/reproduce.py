"""Milestone 6: run the experiment pipeline from one command, with a run manifest.

    python -m src.experiments.reproduce --list                       # profiles and their stages
    python -m src.experiments.reproduce --profile smoke --dry-run    # print the commands, run nothing
    python -m src.experiments.reproduce --profile smoke              # ~15-35 min: every milestone, quick mode
    python -m src.experiments.reproduce --profile smoke --clean      # same, after deleting the smoke outputs
    python -m src.experiments.reproduce --profile full               # the dissertation runs (~10 h)
    python -m src.experiments.reproduce --profile full --only coevolution_v4 --force

Profiles live in ``configs/reproduce.yaml``. Output: ``results/reproducibility/<profile>/`` with
``manifest.json``, one log per stage under ``logs/``, derived configs under ``configs/`` and ``<stage>.done``
markers (stages already done are skipped unless ``--force``). Logic: ``src/reproducibility/runner.py``.
"""

from __future__ import annotations

import argparse
import sys

from src.reproducibility.runner import KeepAwake, load_profiles, profile_dir, run_profile


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/reproduce.yaml")
    parser.add_argument("--profile", default="smoke")
    parser.add_argument("--list", action="store_true", help="list profiles and stages, then exit")
    parser.add_argument("--only", nargs="+", metavar="STAGE", help="run only these stages")
    parser.add_argument("--from", dest="start", metavar="STAGE", help="start at this stage")
    parser.add_argument("--force", action="store_true", help="rerun stages that are already done")
    parser.add_argument("--clean", action="store_true",
                        help="delete each stage's own outputs first and rerun it (smoke-type profiles only)")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    parser.add_argument("--keep-going", action="store_true", help="continue after a failed stage")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    profiles = load_profiles(args.config)
    if args.list:
        for p in profiles.values():
            print(f"{p.name}  (~{p.expected_minutes:.0f} min)  {p.description}")
            for s in p.stages:
                print(f"    {s.name:18s} {s.module:26s} {s.config}  {s.description}")
        return 0
    if args.profile not in profiles:
        parser.error(f"unknown profile {args.profile!r}; choose from {sorted(profiles)}")
    profile = profiles[args.profile]
    print(f"Profile {profile.name}: {profile.description} (~{profile.expected_minutes:.0f} min)", flush=True)
    with KeepAwake():
        manifest = run_profile(profile, only=args.only, start=args.start, force=args.force,
                               dry_run=args.dry_run, keep_going=args.keep_going, clean=args.clean,
                               log=lambda m: print(m, flush=True))
    if not args.dry_run:
        print(f"Manifest: {(profile_dir(profile) / 'manifest.json').as_posix()}  "
              f"(complete: {manifest['complete']})")
    return 1 if manifest["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

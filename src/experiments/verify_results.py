"""Milestone 6: verify the dissertation results and the repository before submission.

    python -m src.experiments.verify_results                   # configs + quoted numbers + git hygiene
    python -m src.experiments.verify_results --smoke smoke     # also require a complete smoke profile run
    python -m src.experiments.verify_results --pytest fast     # also run the test suite (fast | full)

Checks (``src/reproducibility/checks.py``): every config loads through its loader; every headline number in
``configs/expected_results.yaml`` matches the curated result files, and so does every tagged number in the
documents listed there (``<!--c:CLAIM_ID-->`` markers, e.g. in ``PROJECT_GUIDE.md``); the files git would track contain no
contact details, weights, policies, pickles, caches or ``docs/`` files and stay small. Writes
``results/reproducibility/verification.json`` and ``verification.md``; exits 1 if any check fails.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import sys
from collections import Counter

from src.reproducibility.checks import (CheckResult, check_claims, check_configs, check_documents, check_hygiene,
                                         parse_claims)
from src.reproducibility.runner import REPO_ROOT, environment_info
from src.utils.io import load_yaml, save_json


def check_smoke(profile: str) -> list[CheckResult]:
    path = REPO_ROOT / "results" / "reproducibility" / profile / "manifest.json"
    if not path.exists():
        return [CheckResult("smoke", f"profile {profile}", False, f"no manifest at {path.relative_to(REPO_ROOT)}")]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    results = [CheckResult("smoke", f"profile {profile} complete", bool(manifest.get("complete")),
                           f"updated {manifest.get('updated')}")]
    for name, stage in manifest.get("stages", {}).items():
        files = stage.get("files", [])
        results.append(CheckResult("smoke", f"stage {name}", stage.get("status") == "ok" and bool(files),
                                   f"{stage.get('status')}, exit {stage.get('returncode')}, "
                                   f"{stage.get('minutes')} min, {len(files)} files written"))
    return results


def run_pytest(mode: str) -> list[CheckResult]:
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"] + (["-m", "not slow"] if mode == "fast" else [])
    out = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
    tail = [line for line in out.stdout.splitlines() if line.strip()][-1:] or ["no output"]
    return [CheckResult("pytest", f"pytest ({mode})", out.returncode == 0, tail[0])]


def write_markdown(results: list[CheckResult], env: dict, path) -> None:
    lines = ["# Verification report (Milestone 6)", "",
             f"Generated {_dt.datetime.now().isoformat(timespec='seconds')} by `python -m src.experiments.verify_results`.",
             f"Python {env['python']} on {env['platform']}; git commit {(env['git']['commit'] or 'none')[:10]}"
             f"{' (uncommitted changes)' if env['git']['dirty'] else ''}.", ""]
    counts = Counter((r.check, r.passed) for r in results)
    lines += ["| Check | Passed | Failed |", "|---|---|---|"]
    for check in dict.fromkeys(r.check for r in results):
        lines.append(f"| {check} | {counts[(check, True)]} | {counts[(check, False)]} |")
    lines += ["", f"**Overall: {'PASS' if all(r.passed for r in results) else 'FAIL'}**", ""]
    for check in dict.fromkeys(r.check for r in results):
        lines += [f"## {check}", "", "| Item | Chapter | Result | Detail |", "|---|---|---|---|"]
        for r in (x for x in results if x.check == check):
            detail = r.detail.replace("|", "/").replace("\n", " ")
            lines.append(f"| {r.name} | {r.chapter} | {'pass' if r.passed else '**FAIL**'} | {detail} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--claims", default="configs/expected_results.yaml")
    parser.add_argument("--smoke", metavar="PROFILE", help="require a complete run of this reproduce profile")
    parser.add_argument("--pytest", choices=["fast", "full"], help="also run the test suite")
    parser.add_argument("--no-hygiene", action="store_true", help="skip the git hygiene scan")
    parser.add_argument("--output-dir", default="results/reproducibility")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    results = check_configs()
    raw_claims = load_yaml(REPO_ROOT / args.claims)
    claims = parse_claims(raw_claims)
    results += check_claims(claims)
    results += check_documents(raw_claims.get("documents", []), claims, min_markers=20)
    if not args.no_hygiene:
        results += check_hygiene()
    if args.smoke:
        results += check_smoke(args.smoke)
    if args.pytest:
        results += run_pytest(args.pytest)

    env = environment_info()
    out = REPO_ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    save_json({"generated": _dt.datetime.now().isoformat(timespec="seconds"), "environment": env,
               "passed": all(r.passed for r in results), "results": [r.to_dict() for r in results]},
              out / "verification.json")
    write_markdown(results, env, out / "verification.md")
    for r in results:
        if not r.passed:
            print(f"FAIL [{r.check}] {r.name}: {r.detail}")
    n_fail = sum(not r.passed for r in results)
    print(f"{len(results) - n_fail}/{len(results)} checks passed. Report: {(out / 'verification.md').as_posix()}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())

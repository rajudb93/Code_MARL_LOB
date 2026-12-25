"""Profile runner: runs the experiment pipeline (Milestones 1-5) stage by stage and writes a run manifest.

A *profile* (``configs/reproduce.yaml``) is an ordered list of stages. Each stage is one experiment entry point
(``python -m src.experiments.<module>``) with a config file and extra CLI arguments. Two profiles ship:

- ``smoke``: every milestone in its quick mode, chained on its own outputs (the defender, attackers and
  co-evolution of the smoke run feed the later smoke stages), so a fresh clone can check the whole pipeline in
  about half an hour without touching the curated ``default`` results.
- ``full``: the dissertation runs, exactly the configs whose outputs are curated under ``results/``.

For a stage with ``overrides`` or a profile with ``rewrite``, the runner writes a *derived* config to
``results/reproducibility/<profile>/configs/<stage>.yaml``: the stage's YAML, deep-merged with ``overrides``,
with every string value rewritten by ``rewrite`` (exact substring replacement, applied in order). The tokens
``{run_name}`` and ``{derived:<stage>}`` (path of another stage's derived config) are expanded first.

Every stage runs in a subprocess with its own log. A ``<stage>.done`` marker makes the profile resumable;
``--force`` reruns. The manifest (``manifest.json``) records the git state, the Python and package versions,
the platform, and per stage the command, config hashes, timings, exit code and the files it produced.
"""

from __future__ import annotations

import copy
import dataclasses
import datetime as _dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import yaml

from src.utils.io import load_yaml, save_json

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGES = ("numpy", "scipy", "pandas", "matplotlib", "torch", "torch_geometric", "scikit-learn",
            "gymnasium", "stable-baselines3", "PyYAML", "pytest")
HASHED_SUFFIXES = {".json", ".csv", ".md", ".yaml"}
HASH_LIMIT_BYTES = 8 * 1024 * 1024


@dataclasses.dataclass
class StageSpec:
    """One pipeline stage: ``python -m src.experiments.<module> --config <config> <args...>``."""

    name: str
    module: str
    config: str
    args: list[str] = dataclasses.field(default_factory=list)
    overrides: dict[str, Any] = dataclasses.field(default_factory=dict)
    outputs: list[str] = dataclasses.field(default_factory=list)   # folders this stage writes (manifest listing)
    requires: list[str] = dataclasses.field(default_factory=list)  # files that must exist before it runs
    description: str = ""

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StageSpec":
        unknown = set(d) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"unknown stage keys {sorted(unknown)} in stage {d.get('name')!r}")
        return cls(**d)


@dataclasses.dataclass
class Profile:
    name: str
    description: str
    run_name: str
    stages: list[StageSpec]
    rewrite: dict[str, str] = dataclasses.field(default_factory=dict)
    expected_minutes: float = 0.0

    def stage(self, name: str) -> StageSpec:
        for s in self.stages:
            if s.name == name:
                return s
        raise KeyError(f"profile {self.name!r} has no stage {name!r}; stages: {[s.name for s in self.stages]}")


def load_profiles(path: str | Path = "configs/reproduce.yaml") -> dict[str, Profile]:
    raw = load_yaml(path).get("reproduce", {})
    unknown = set(raw) - {"profiles"}
    if unknown:
        raise ValueError(f"unknown keys {sorted(unknown)} under 'reproduce'")
    profiles: dict[str, Profile] = {}
    for name, p in raw.get("profiles", {}).items():
        allowed = {"description", "run_name", "stages", "rewrite", "expected_minutes"}
        if set(p) - allowed:
            raise ValueError(f"unknown keys {sorted(set(p) - allowed)} in profile {name!r}")
        stages = [StageSpec.from_dict(s) for s in p.get("stages", [])]
        names = [s.name for s in stages]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate stage names in profile {name!r}: {names}")
        profiles[name] = Profile(name=name, description=p.get("description", ""), run_name=p.get("run_name", ""),
                                 stages=stages, rewrite=dict(p.get("rewrite", {})),
                                 expected_minutes=float(p.get("expected_minutes", 0.0)))
    return profiles


# ---------------------------------------------------------------------------------------------- derived configs

def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursive dict merge; ``overrides`` wins, lists are replaced, not merged. ``base`` is not modified."""
    out = copy.deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def rewrite_strings(obj: Any, rules: list[tuple[str, str]]) -> Any:
    """Apply substring replacements, in order, to every string inside ``obj``."""
    if isinstance(obj, dict):
        return {k: rewrite_strings(v, rules) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rewrite_strings(v, rules) for v in obj]
    if isinstance(obj, str):
        for old, new in rules:
            obj = obj.replace(old, new)
    return obj


def profile_dir(profile: Profile, root: Path = REPO_ROOT) -> Path:
    return root / "results" / "reproducibility" / profile.name


def derived_config_path(profile: Profile, stage: str, root: Path = REPO_ROOT) -> Path:
    return profile_dir(profile, root) / "configs" / f"{stage}.yaml"


def expand_tokens(text: str, profile: Profile, root: Path = REPO_ROOT) -> str:
    text = text.replace("{run_name}", profile.run_name)
    while "{derived:" in text:
        start = text.index("{derived:")
        end = text.index("}", start)
        stage = text[start + len("{derived:"):end]
        profile.stage(stage)  # raises if unknown
        rel = derived_config_path(profile, stage, root).relative_to(root).as_posix()
        text = text[:start] + rel + text[end + 1:]
    return text


def needs_derived_config(profile: Profile, stage: StageSpec) -> bool:
    return bool(stage.overrides or profile.rewrite)


def build_config(profile: Profile, stage: StageSpec, root: Path = REPO_ROOT) -> dict[str, Any]:
    """The stage's config as it will run: the YAML, deep-merged with overrides, with paths rewritten."""
    data = load_yaml(root / stage.config)
    overrides = rewrite_strings(stage.overrides, [("{run_name}", profile.run_name)])
    data = deep_merge(data, overrides)
    rules = [(old, expand_tokens(new, profile, root)) for old, new in profile.rewrite.items()]
    return rewrite_strings(data, rules)


def write_derived_configs(profile: Profile, root: Path = REPO_ROOT) -> dict[str, Path]:
    """Write every derived config of the profile (all at once, so cross-references resolve)."""
    paths: dict[str, Path] = {}
    for stage in profile.stages:
        if not needs_derived_config(profile, stage):
            continue
        path = derived_config_path(profile, stage.name, root)
        path.parent.mkdir(parents=True, exist_ok=True)
        header = (f"# Derived by src/reproducibility/runner.py from {stage.config} for profile "
                  f"'{profile.name}', stage '{stage.name}'. Do not edit; edit configs/reproduce.yaml.\n")
        with open(path, "w", encoding="utf-8") as f:
            f.write(header)
            yaml.safe_dump(build_config(profile, stage, root), f, sort_keys=False)
        paths[stage.name] = path
    return paths


def stage_command(profile: Profile, stage: StageSpec, python: str = sys.executable,
                  root: Path = REPO_ROOT) -> list[str]:
    config = (derived_config_path(profile, stage.name, root).relative_to(root).as_posix()
              if needs_derived_config(profile, stage) else stage.config)
    args = [expand_tokens(a, profile, root) for a in stage.args]
    return [python, "-m", f"src.experiments.{stage.module}", "--config", config, *args]


# ------------------------------------------------------------------------------------------------- environment

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(args: list[str], root: Path) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_state(root: Path = REPO_ROOT) -> dict[str, Any]:
    status = _git(["status", "--porcelain"], root)
    changed = [line for line in (status or "").splitlines() if line.strip()]
    return {
        "commit": _git(["rev-parse", "HEAD"], root),
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], root),
        "dirty": bool(changed),
        "changed_files": len(changed),
    }


def package_versions(names: tuple[str, ...] = PACKAGES) -> dict[str, str | None]:
    from importlib import metadata

    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def environment_info(root: Path = REPO_ROOT) -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "executable": Path(sys.executable).name,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "packages": package_versions(),
        "git": git_state(root),
    }


def list_outputs(folders: list[str], root: Path = REPO_ROOT, since: float | None = None) -> list[dict[str, Any]]:
    """Files under the given folders (modified at or after ``since`` if given), with size and sha256 of the
    small text results. Caches, model weights and policies are listed by size only."""
    files: list[dict[str, Any]] = []
    for folder in folders:
        base = root / folder
        if not base.exists():
            continue
        for path in sorted(p for p in base.rglob("*") if p.is_file()):
            stat = path.stat()
            if since is not None and stat.st_mtime < since - 1.0:
                continue
            entry: dict[str, Any] = {"path": path.relative_to(root).as_posix(), "bytes": stat.st_size}
            if path.suffix in HASHED_SUFFIXES and stat.st_size <= HASH_LIMIT_BYTES and "cache" not in path.parts:
                entry["sha256"] = sha256_file(path)
            files.append(entry)
    return files


class KeepAwake:
    """Stops Windows from sleeping while a long profile runs (no-op elsewhere)."""

    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001

    def __enter__(self) -> "KeepAwake":
        if sys.platform == "win32":
            import ctypes

            ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED)
        return self

    def __exit__(self, *exc: object) -> None:
        if sys.platform == "win32":
            import ctypes

            ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS)


# ------------------------------------------------------------------------------------------------------ running

def _now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def select_stages(profile: Profile, only: list[str] | None = None, start: str | None = None) -> list[StageSpec]:
    stages = profile.stages
    if start:
        idx = [s.name for s in stages].index(profile.stage(start).name)
        stages = stages[idx:]
    if only:
        for name in only:
            profile.stage(name)
        stages = [s for s in stages if s.name in only]
    return stages


def missing_requirements(profile: Profile, stage: StageSpec, root: Path = REPO_ROOT) -> list[str]:
    return [r for r in (expand_tokens(x, profile, root) for x in stage.requires) if not (root / r).exists()]


def cleanable_outputs(profile: Profile, stage: StageSpec, root: Path = REPO_ROOT) -> list[str]:
    """The stage's output folders, if they may be deleted; raises ``ValueError`` otherwise.

    Allowed only if every folder lies under ``results/<area>/`` and is named after the profile's own run name,
    and that name is not ``default``: the curated dissertation results can never be deleted this way.
    """
    outputs = [expand_tokens(o, profile, root) for o in stage.outputs]
    for out in outputs:
        parts = Path(out).parts
        if (profile.run_name in ("", "default") or parts[0] != "results" or len(parts) < 3
                or not parts[-1].startswith(profile.run_name)):
            raise ValueError(f"refusing to clean {out!r}: only results/<area>/{profile.run_name or '<run_name>'}* "
                             f"folders of a non-default profile can be cleaned")
    return outputs


def clean_outputs(profile: Profile, stage: StageSpec, root: Path = REPO_ROOT) -> list[str]:
    """Delete the stage's output folders, so it cannot resume from earlier results (caches, policies)."""
    removed = []
    for out in cleanable_outputs(profile, stage, root):
        if (root / out).exists():
            shutil.rmtree(root / out)
            removed.append(out)
    return removed


def run_profile(profile: Profile, *, only: list[str] | None = None, start: str | None = None,
                force: bool = False, dry_run: bool = False, keep_going: bool = False, clean: bool = False,
                python: str = sys.executable, root: Path = REPO_ROOT,
                log: Callable[[str], None] = print,
                runner: Callable[..., int] | None = None) -> dict[str, Any]:
    """Run (or plan) the selected stages; returns the manifest. ``runner`` replaces the subprocess call in tests.

    ``clean`` deletes each selected stage's outputs and reruns it (implies ``force``); see :func:`clean_outputs`.
    """
    out_dir = profile_dir(profile, root)
    stages = select_stages(profile, only, start)
    if clean:
        force = True
        for stage in stages:  # validate everything before deleting anything
            cleanable_outputs(profile, stage, root)
    derived = write_derived_configs(profile, root) if not dry_run else {}
    manifest_path = out_dir / "manifest.json"
    manifest: dict[str, Any] = {"profile": profile.name, "description": profile.description,
                                "run_name": profile.run_name, "created": _now(), "dry_run": dry_run,
                                "environment": environment_info(root), "stages": {}}
    if manifest_path.exists() and not dry_run:
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["stages"] = old.get("stages", {})
            manifest["created"] = old.get("created", manifest["created"])
        except (OSError, ValueError):
            pass
    manifest["updated"] = _now()

    failed = False
    for stage in stages:
        cmd = stage_command(profile, stage, python, root)
        marker = out_dir / f"{stage.name}.done"
        entry: dict[str, Any] = {"module": stage.module, "config": stage.config, "description": stage.description,
                                 "command": [Path(cmd[0]).name, *cmd[1:]],
                                 "config_sha256": sha256_file(root / stage.config)}
        if stage.name in derived:
            entry["derived_config"] = derived[stage.name].relative_to(root).as_posix()
            entry["derived_config_sha256"] = sha256_file(derived[stage.name])
        if dry_run:
            log(f"[plan] {stage.name}: {' '.join(entry['command'])}")
            manifest["stages"][stage.name] = {**entry, "status": "planned"}
            continue
        if marker.exists() and not force:
            log(f"[skip] {stage.name}: already done ({marker.relative_to(root).as_posix()}; --force to rerun)")
            continue
        missing = missing_requirements(profile, stage, root)
        if missing:
            log(f"[fail] {stage.name}: missing prerequisites {missing}")
            manifest["stages"][stage.name] = {**entry, "status": "missing_prerequisites", "missing": missing}
            failed = True
            if not keep_going:
                break
            continue
        if clean:
            for removed in clean_outputs(profile, stage, root):
                log(f"[clean] {stage.name}: removed {removed}")
        log_path = out_dir / "logs" / f"{stage.name}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log(f"[run ] {stage.name}: {' '.join(entry['command'])}  (log: {log_path.relative_to(root).as_posix()})")
        started, t0 = _now(), time.time()
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "OPENBLAS_NUM_THREADS": "1"}
        if runner is not None:
            code = runner(cmd, log_path=log_path, cwd=root, env=env)
        else:
            with open(log_path, "w", encoding="utf-8") as fh:
                code = subprocess.run(cmd, cwd=root, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
        elapsed = time.time() - t0
        outputs = [expand_tokens(o, profile, root) for o in stage.outputs]
        entry.update({"status": "ok" if code == 0 else "failed", "returncode": code, "started": started,
                      "finished": _now(), "minutes": round(elapsed / 60, 2),
                      "log": log_path.relative_to(root).as_posix(), "outputs": outputs,
                      "files": list_outputs(outputs, root, since=t0)})
        manifest["stages"][stage.name] = entry
        log(f"[{'done' if code == 0 else 'FAIL'}] {stage.name}: exit {code} after {elapsed / 60:.1f} min")
        out_dir.mkdir(parents=True, exist_ok=True)
        save_json(manifest, manifest_path)
        if code == 0:
            marker.write_text(_now() + "\n", encoding="utf-8")
        else:
            failed = True
            if not keep_going:
                break

    manifest["complete"] = (not failed and not dry_run
                            and all((out_dir / f"{s.name}.done").exists() for s in profile.stages))
    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        save_json(manifest, manifest_path)
    manifest["failed"] = failed
    return manifest

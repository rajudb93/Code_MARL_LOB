"""Verification checks for the dissertation results (Milestone 6).

Three independent checks, each returning a list of :class:`CheckResult`:

- :func:`check_configs`: every experiment YAML under ``configs/`` loads through its experiment's own loader
  (``from_dict`` rejects unknown keys, so a typo fails here, not three hours into a run).
- :func:`check_claims`: every headline number quoted in the write-up (``configs/expected_results.yaml``) is
  read back from the curated result files and compared with the quoted value. A claim names a file and either a
  JSON path, a CSV row filter + column, or a count over a JSON list.
- :func:`check_documents`: every number in a document (for example ``PROJECT_GUIDE.md``) that is tagged with
  an invisible marker ``<!--c:CLAIM_ID-->`` (optionally ``<!--c:CLAIM_ID*SCALE-->``, e.g. ``*0.01`` for cents
  to dollars) must equal that claim's value from the result files, to the precision it is written with.
- :func:`check_hygiene`: the files git would track (``git ls-files --cached --others --exclude-standard``) hold
  no e-mail addresses, phone numbers or strings from a local deny-list, no model weights, policies, pickles or
  caches, nothing from ``docs/``, and no file above the size limit. The deny-list file itself is git-ignored.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import re
import subprocess
from pathlib import Path
from typing import Any, Callable

from src.utils.io import load_yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclasses.dataclass
class CheckResult:
    check: str
    name: str
    passed: bool
    detail: str = ""
    chapter: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------------------------------- configs

def _config_loaders() -> dict[str, Callable[[dict[str, Any]], Any]]:
    from src.calibration.runner import load_configs
    from src.evaluation.attacker_eval import load_attacker_config
    from src.evaluation.defender_benchmark import load_benchmark_config
    from src.evaluation.h2_evaluation import load_config as load_coevolution_config
    from src.experiments.ablations import load_config as load_ablation_config
    from src.experiments.explain_alerts import load_config as load_explain_config
    from src.experiments.robustness_report import load_config as load_robustness_config
    from src.experiments.spoof_mechanism import load_config as load_spoof_mechanism_config
    from src.experiments.wind_tunnel import load_config as load_wind_tunnel_config
    from src.simulator.config import from_dict
    from src.training.evasion_pilot import PilotConfig

    def load_pilot(raw: dict[str, Any]) -> Any:
        unknown = set(raw) - {"coevolution_config", "pilot"}
        if unknown:
            raise KeyError(f"unknown top-level keys {sorted(unknown)}")
        return from_dict(PilotConfig, raw["pilot"])

    def load_reproduce(raw: dict[str, Any]) -> Any:
        from src.reproducibility.runner import load_profiles

        return load_profiles(REPO_ROOT / "configs" / "reproduce.yaml")

    def load_expected(raw: dict[str, Any]) -> Any:
        return parse_claims(raw)

    return {
        "calibration.yaml": load_configs,
        "attacker.yaml": load_attacker_config,
        "attacker_sampled.yaml": load_attacker_config,
        "defender.yaml": load_benchmark_config,
        "coevolution.yaml": load_coevolution_config,
        "coevolution_v4.yaml": load_coevolution_config,
        "evasion_pilot.yaml": load_pilot,
        "wind_tunnel.yaml": load_wind_tunnel_config,
        "spoof_mechanism.yaml": load_spoof_mechanism_config,
        "spoof_mechanism_offsets.yaml": load_spoof_mechanism_config,
        "robustness.yaml": load_robustness_config,
        "ablations.yaml": load_ablation_config,
        "explainability.yaml": load_explain_config,
        "reproduce.yaml": load_reproduce,
        "expected_results.yaml": load_expected,
    }


def check_configs(config_dir: Path | None = None) -> list[CheckResult]:
    config_dir = config_dir or REPO_ROOT / "configs"
    loaders = _config_loaders()
    results = []
    for path in sorted(config_dir.glob("*.yaml")):
        loader = loaders.get(path.name)
        if loader is None:
            results.append(CheckResult("configs", path.name, False, "no loader registered for this config"))
            continue
        try:
            loader(load_yaml(path))
            results.append(CheckResult("configs", path.name, True, "loads"))
        except Exception as exc:  # noqa: BLE001 - report any loader failure
            results.append(CheckResult("configs", path.name, False, f"{type(exc).__name__}: {exc}"))
    return results


# ---------------------------------------------------------------------------------------------------- claims

@dataclasses.dataclass
class Claim:
    """One quoted number. Exactly one of ``json``, ``column`` (with ``where``) or ``count`` selects the value."""

    id: str
    file: str
    text: str = ""
    chapter: str = ""
    json: str | None = None
    where: dict[str, Any] = dataclasses.field(default_factory=dict)
    column: str | None = None
    count: dict[str, Any] | None = None
    equals: Any = None
    approx: float | None = None
    tol: float = 0.0006   # numbers are quoted to 3 decimals

    def __post_init__(self) -> None:
        selectors = sum(x is not None for x in (self.json, self.column, self.count))
        if selectors != 1:
            raise ValueError(f"claim {self.id}: give exactly one of json, column or count")
        if (self.equals is None) == (self.approx is None):
            raise ValueError(f"claim {self.id}: give exactly one of equals or approx")


def parse_claims(raw: dict[str, Any]) -> list[Claim]:
    claims = []
    allowed = {f.name for f in dataclasses.fields(Claim)}
    unknown_top = set(raw) - {"claims", "documents"}
    if unknown_top:
        raise ValueError(f"unknown top-level keys {sorted(unknown_top)}")
    for d in raw.get("claims", []):
        unknown = set(d) - allowed
        if unknown:
            raise ValueError(f"unknown keys {sorted(unknown)} in claim {d.get('id')!r}")
        claims.append(Claim(**d))
    ids = [c.id for c in claims]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate claim ids")
    return claims


def json_get(data: Any, path: str) -> Any:
    """Dotted path into nested dicts/lists; integer parts index lists (``verdict.comparisons.gnn_m3.ci.0``)."""
    for part in path.split("."):
        if isinstance(data, list):
            data = data[int(part)]
        else:
            data = data[part]
    return data


def _coerce(text: str) -> Any:
    if text in ("True", "true"):
        return True
    if text in ("False", "false"):
        return False
    try:
        return float(text)
    except ValueError:
        return text


def _matches(row: dict[str, Any], where: dict[str, Any]) -> bool:
    return all(str(row.get(k)) == str(v) or _coerce(str(row.get(k))) == v for k, v in where.items())


def claim_value(claim: Claim, root: Path = REPO_ROOT) -> Any:
    path = root / claim.file
    if claim.json is not None:
        return json_get(json.loads(path.read_text(encoding="utf-8")), claim.json)
    if claim.count is not None:
        data = json.loads(path.read_text(encoding="utf-8"))
        return sum(1 for row in data if _matches(row, claim.count))
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if _matches(r, claim.where)]
    if len(rows) != 1:
        raise LookupError(f"{len(rows)} rows match {claim.where} in {claim.file}")
    return _coerce(rows[0][claim.column])


def check_claims(claims: list[Claim], root: Path = REPO_ROOT) -> list[CheckResult]:
    results = []
    for c in claims:
        try:
            value = claim_value(c, root)
        except Exception as exc:  # noqa: BLE001
            results.append(CheckResult("claims", c.id, False, f"{type(exc).__name__}: {exc}", c.chapter))
            continue
        if c.approx is not None:
            ok = isinstance(value, (int, float)) and math.isfinite(value) and abs(value - c.approx) <= c.tol
            detail = f"{c.text}: quoted {c.approx}, file {value:.4f}" if isinstance(value, float) else \
                f"{c.text}: quoted {c.approx}, file {value}"
        else:
            ok = value == c.equals
            detail = f"{c.text}: quoted {c.equals}, file {value}"
        results.append(CheckResult("claims", c.id, bool(ok), detail, c.chapter))
    return results


# ------------------------------------------------------------------------------------------------- documents

DOC_MARKER_RE = re.compile(
    r"(?P<num>[-+]?\$?[\d,]*\.?\d+)(?P<pct>%?)\s*<!--c:(?P<id>[A-Za-z0-9_]+)(?:\*(?P<scale>[-+0-9.eE]+))?-->")


def parse_quoted_number(text: str) -> tuple[float, float]:
    """``"$1,151"`` -> (1151.0, 0.5); ``"+0.061"`` -> (0.061, 0.0005): the value and half a unit of its last digit."""
    clean = text.replace("$", "").replace(",", "")
    decimals = len(clean.split(".")[1]) if "." in clean else 0
    return float(clean), 0.5 * 10 ** (-decimals) + 1e-9


def check_documents(paths: list[str], claims: list[Claim], root: Path = REPO_ROOT,
                    min_markers: int = 1) -> list[CheckResult]:
    """Every tagged number in the documents matches its claim's value (see module docstring)."""
    by_id = {c.id: c for c in claims}
    results = []
    for rel in paths:
        path = root / rel
        if not path.exists():
            results.append(CheckResult("documents", rel, False, "document not found"))
            continue
        text = path.read_text(encoding="utf-8")
        markers = list(DOC_MARKER_RE.finditer(text))
        bad = []
        for m in markers:
            claim = by_id.get(m.group("id"))
            if claim is None:
                bad.append(f"{m.group(0)}: unknown claim id")
                continue
            try:
                value = float(claim_value(claim, root)) * float(m.group("scale") or 1.0)
            except Exception as exc:  # noqa: BLE001
                bad.append(f"{m.group('id')}: {type(exc).__name__}: {exc}")
                continue
            if m.group("pct"):
                value *= 100.0
            quoted, tol = parse_quoted_number(m.group("num"))
            if abs(quoted - value) > tol:
                bad.append(f"{m.group('id')}: document says {m.group('num')}{m.group('pct')}, result file gives {value:.4g}")
        ok = not bad and len(markers) >= min_markers
        detail = "; ".join(bad) if bad else f"{len(markers)} tagged numbers match the result files"
        if len(markers) < min_markers:
            detail = f"only {len(markers)} tagged numbers (expected at least {min_markers})"
        results.append(CheckResult("documents", rel, ok, detail))
    return results


# --------------------------------------------------------------------------------------------------- hygiene

# Anchored at token starts and length-bounded, so a long token without "@" is linear, not quadratic.
EMAIL_RE = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63}){0,8}\.[A-Za-z]{2,24}")
PHONE_RE = re.compile(r"(?<![\d.])(?:\+91[\s-]?)?[6-9]\d{9}(?![\d.])")
ALLOWED_EMAILS = {"noreply@anthropic.com"}
RESERVED_DOMAINS = ("@example.com", "@example.org", "@example.net")  # RFC 2606 documentation domains
FORBIDDEN_SUFFIXES = {".pt", ".ckpt", ".pkl", ".zip", ".docx", ".pptx", ".pdf", ".npz"}
FORBIDDEN_PARTS = {"cache", "policies", "heldout_policies", "defenders", "models", ".venv", "docs"}
TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".json", ".csv", ".txt", ".toml", ".cfg", ".ini", ""}


def candidate_files(root: Path = REPO_ROOT) -> list[str]:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], cwd=root,
                         capture_output=True, text=True, check=True)
    return [line for line in out.stdout.splitlines() if line.strip()]


def load_denylist(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def scan_text(text: str, denylist: list[str]) -> list[str]:
    """Findings in one text: e-mail addresses, 10-digit mobile numbers, deny-listed strings (case-insensitive)."""
    findings = [f"email {m}" for m in set(EMAIL_RE.findall(text))
                if m.lower() not in ALLOWED_EMAILS and not m.lower().endswith(RESERVED_DOMAINS)]
    findings += [f"phone {m}" for m in set(PHONE_RE.findall(text))]
    low = text.lower()
    findings += [f"deny-listed '{d[:3]}...'" for d in denylist if d.lower() in low]
    return findings


def check_hygiene(root: Path = REPO_ROOT, files: list[str] | None = None, denylist_path: Path | None = None,
                  max_mb: float = 3.0, total_mb: float = 30.0) -> list[CheckResult]:
    files = candidate_files(root) if files is None else files
    denylist = load_denylist(denylist_path or root / "docs" / "privacy_denylist.txt")
    results = []
    privacy, artefacts, big = [], [], []
    total = 0
    for rel in files:
        path = root / rel
        if not path.is_file():
            continue
        size = path.stat().st_size
        total += size
        parts = set(Path(rel).parts)
        if path.suffix.lower() in FORBIDDEN_SUFFIXES or parts & FORBIDDEN_PARTS:
            artefacts.append(rel)
        if size > max_mb * 1024 * 1024:
            big.append(f"{rel} ({size / 2**20:.1f} MiB)")
        if path.suffix.lower() in TEXT_SUFFIXES and size <= 20 * 1024 * 1024:
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            found = scan_text(text, denylist)
            if found:
                privacy.append(f"{rel}: {', '.join(sorted(found))}")
    results.append(CheckResult("hygiene", "no personal or third-party contact details", not privacy,
                               "; ".join(privacy) or f"{len(files)} files scanned, deny-list of {len(denylist)} "
                                                     f"local strings"))
    results.append(CheckResult("hygiene", "no weights, policies, pickles, caches or docs/ files", not artefacts,
                               "; ".join(artefacts[:20]) or "none"))
    results.append(CheckResult("hygiene", f"no file above {max_mb:g} MiB", not big, "; ".join(big) or "none"))
    results.append(CheckResult("hygiene", f"tracked total at most {total_mb:g} MiB", total <= total_mb * 1024 * 1024,
                               f"{total / 2**20:.1f} MiB in {len(files)} files"))
    return results

"""Milestone 6 reproducibility harness: profile runner, derived configs, manifest, claims and hygiene checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.reproducibility import checks, runner
from src.reproducibility.checks import Claim, check_claims, check_hygiene, claim_value, parse_claims, scan_text
from src.reproducibility.runner import (Profile, StageSpec, build_config, deep_merge, expand_tokens, load_profiles,
                                        rewrite_strings, run_profile, stage_command)
from src.utils.io import load_yaml

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------------- shipped configs

def test_shipped_profiles_reference_real_modules_and_configs():
    profiles = load_profiles(ROOT / "configs" / "reproduce.yaml")
    assert {"smoke", "full"} <= set(profiles)
    for p in profiles.values():
        for s in p.stages:
            assert (ROOT / "src" / "experiments" / f"{s.module}.py").exists(), s.module
            assert (ROOT / s.config).exists(), s.config
    # the full profile reproduces every curated dissertation run, in dependency order
    full = [s.name for s in profiles["full"].stages]
    assert full.index("defender") < full.index("attackers") < full.index("coevolution_v3") < full.index("ablations")


def test_smoke_profile_chains_on_its_own_outputs():
    smoke = load_profiles(ROOT / "configs" / "reproduce.yaml")["smoke"]
    attackers = build_config(smoke, smoke.stage("attackers"), ROOT)
    assert attackers["attacker"]["train_seeds"] == [0, 1]
    assert attackers["attacker"]["detector_run"] == f"results/defender/{smoke.run_name}"
    coevo = build_config(smoke, smoke.stage("coevolution"), ROOT)
    assert coevo["coevolution"]["run_name"] == smoke.run_name
    assert coevo["coevolution"]["base_defender_run"] == f"results/defender/{smoke.run_name}"
    assert all(smoke.run_name in p for p in coevo["coevolution"]["initial_attackers"])
    abl = build_config(smoke, smoke.stage("ablations"), ROOT)
    assert abl["ablations"]["coevolution_config"] == "results/reproducibility/smoke/configs/coevolution.yaml"
    text = json.dumps([build_config(smoke, s, ROOT) for s in smoke.stages])
    assert "results/defender/default" not in text and "results/attackers/default" not in text


def test_shipped_claims_parse_and_point_at_results():
    claims = parse_claims(load_yaml(ROOT / "configs" / "expected_results.yaml"))
    assert len(claims) >= 30
    assert all(c.file.startswith("results/") and c.chapter for c in claims)
    ids = {c.id for c in claims}
    assert {"m2_h1_deterministic", "m2_h1_sampled", "m4_v3_h2", "m4_v4_h2"} <= ids


@pytest.mark.slow
def test_every_shipped_config_loads():
    results = checks.check_configs(ROOT / "configs")
    assert results and all(r.passed for r in results), [r for r in results if not r.passed]


# --------------------------------------------------------------------------------------------- runner helpers

def test_deep_merge_and_rewrite():
    base = {"a": {"b": 1, "c": [1, 2]}, "d": "x"}
    merged = deep_merge(base, {"a": {"c": [3]}, "e": 2})
    assert merged == {"a": {"b": 1, "c": [3]}, "d": "x", "e": 2}
    assert base["a"]["c"] == [1, 2]  # not modified
    assert rewrite_strings({"p": ["results/x/default/f", 3]}, [("results/x/default", "results/x/s")]) == \
        {"p": ["results/x/s/f", 3]}


def _toy_repo(tmp_path: Path) -> Profile:
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "a.yaml").write_text(yaml.safe_dump({"sec": {"run_name": "default", "n": 1,
                                                                         "dep": "results/up/default"}}))
    (tmp_path / "configs" / "b.yaml").write_text(yaml.safe_dump({"sec": {"cfg": "configs/a.yaml"}}))
    stages = [StageSpec(name="first", module="m1", config="configs/a.yaml", args=["--run-name", "{run_name}"],
                        overrides={"sec": {"n": 2}}, outputs=["results/first/{run_name}"]),
              StageSpec(name="second", module="m2", config="configs/b.yaml",
                        requires=["results/first/{run_name}/ok.txt"], outputs=["results/second/{run_name}"])]
    return Profile(name="toy", description="", run_name="s1", stages=stages,
                   rewrite={"results/up/default": "results/up/{run_name}", "configs/a.yaml": "{derived:first}"})


def test_tokens_and_derived_configs(tmp_path):
    p = _toy_repo(tmp_path)
    assert expand_tokens("x/{run_name}/{derived:second}", p, tmp_path) == \
        "x/s1/results/reproducibility/toy/configs/second.yaml"
    first = build_config(p, p.stage("first"), tmp_path)
    assert first["sec"] == {"run_name": "default", "n": 2, "dep": "results/up/s1"}
    second = build_config(p, p.stage("second"), tmp_path)
    assert second["sec"]["cfg"] == "results/reproducibility/toy/configs/first.yaml"
    cmd = stage_command(p, p.stage("first"), "py", tmp_path)
    assert cmd == ["py", "-m", "src.experiments.m1", "--config", "results/reproducibility/toy/configs/first.yaml",
                   "--run-name", "s1"]
    with pytest.raises(KeyError):
        expand_tokens("{derived:nope}", p, tmp_path)


def test_unknown_stage_keys_rejected(tmp_path):
    path = tmp_path / "r.yaml"
    path.write_text(yaml.safe_dump({"reproduce": {"profiles": {"x": {"stages": [
        {"name": "a", "module": "m", "config": "c", "argz": []}]}}}}))
    with pytest.raises(ValueError, match="argz"):
        load_profiles(path)


def test_run_profile_manifest_markers_resume_and_prerequisites(tmp_path):
    p = _toy_repo(tmp_path)
    calls = []

    def fake_runner(cmd, log_path, cwd, env):
        calls.append(cmd[2])
        out = tmp_path / "results" / ("first" if cmd[2].endswith("m1") else "second") / "s1"
        out.mkdir(parents=True, exist_ok=True)
        (out / "ok.txt").write_text("done")
        log_path.write_text("log")
        return 0

    m = run_profile(p, root=tmp_path, python="py", runner=fake_runner, log=lambda _: None)
    assert calls == ["src.experiments.m1", "src.experiments.m2"]
    assert m["complete"] and not m["failed"]
    saved = json.loads((tmp_path / "results/reproducibility/toy/manifest.json").read_text())
    st = saved["stages"]["first"]
    assert st["status"] == "ok" and st["returncode"] == 0 and st["derived_config"].endswith("first.yaml")
    assert any(f["path"] == "results/first/s1/ok.txt" for f in st["files"])
    assert saved["environment"]["packages"]["numpy"]
    # second call: both stages skipped (resume); --force reruns
    calls.clear()
    run_profile(p, root=tmp_path, python="py", runner=fake_runner, log=lambda _: None)
    assert calls == []
    run_profile(p, root=tmp_path, python="py", runner=fake_runner, log=lambda _: None, only=["second"], force=True)
    assert calls == ["src.experiments.m2"]


def test_run_profile_stops_on_failure_and_missing_prerequisites(tmp_path):
    p = _toy_repo(tmp_path)
    m = run_profile(p, root=tmp_path, python="py", runner=lambda cmd, **kw: 3, log=lambda _: None)
    assert m["failed"] and not m["complete"]
    assert m["stages"]["first"]["status"] == "failed" and "second" not in m["stages"]
    assert not (tmp_path / "results/reproducibility/toy/first.done").exists()
    m = run_profile(p, root=tmp_path, python="py", runner=lambda cmd, **kw: 0, log=lambda _: None,
                    only=["second"])
    assert m["stages"]["second"]["status"] == "missing_prerequisites"
    assert m["stages"]["second"]["missing"] == ["results/first/s1/ok.txt"]


def test_dry_run_writes_nothing(tmp_path):
    p = _toy_repo(tmp_path)
    m = run_profile(p, root=tmp_path, python="py", dry_run=True, runner=lambda *a, **k: 1 / 0, log=lambda _: None)
    assert {s["status"] for s in m["stages"].values()} == {"planned"}
    assert not (tmp_path / "results").exists()


# ------------------------------------------------------------------------------------------------------ claims

def test_claim_selectors(tmp_path):
    (tmp_path / "v.json").write_text(json.dumps({"a": {"b": [0.5, {"c": True}]}}))
    (tmp_path / "rows.json").write_text(json.dumps([{"t": "x", "f": True}, {"t": "x", "f": False}, {"t": "y", "f": True}]))
    (tmp_path / "m.csv").write_text("split,model,auprc\nval,gnn,0.93\ntest,gnn,1.0\n")
    assert claim_value(Claim(id="j", file="v.json", json="a.b.0", approx=0.5), tmp_path) == 0.5
    assert claim_value(Claim(id="k", file="v.json", json="a.b.1.c", equals=True), tmp_path) is True
    assert claim_value(Claim(id="n", file="rows.json", count={"t": "x", "f": True}, approx=1), tmp_path) == 1
    assert claim_value(Claim(id="c", file="m.csv", where={"split": "val"}, column="auprc", approx=0.93),
                       tmp_path) == 0.93
    res = check_claims([Claim(id="ok", file="m.csv", where={"split": "val"}, column="auprc", approx=0.9301),
                        Claim(id="off", file="m.csv", where={"split": "val"}, column="auprc", approx=0.95),
                        Claim(id="amb", file="m.csv", where={"model": "gnn"}, column="auprc", approx=1.0),
                        Claim(id="gone", file="none.csv", where={}, column="x", approx=1.0)], tmp_path)
    assert [r.passed for r in res] == [True, False, False, False]
    assert "2 rows match" in res[2].detail


def test_claim_validation():
    with pytest.raises(ValueError):
        Claim(id="x", file="f", json="a", column="b", approx=1.0)
    with pytest.raises(ValueError):
        Claim(id="x", file="f", json="a")
    with pytest.raises(ValueError, match="unknown"):
        parse_claims({"claims": [{"id": "x", "file": "f", "json": "a", "equals": 1, "typo": 2}]})


# ----------------------------------------------------------------------------------------------------- hygiene

def test_scan_text_finds_contact_details_only():
    phone, addr = "98765" + "43210", "a.b" + "@uni.edu"  # built at run time: the hygiene scan of this file stays clean
    found = scan_text(f"mail {addr} or call +91 {phone}; seed 100001, t=9000000000.5, "
                      "noreply@anthropic.com, doc@example.org", ["Secret Name"])
    assert f"email {addr}" in found
    assert not any("example.org" in f for f in found)
    assert any(f.startswith("phone") for f in found)
    assert not any("anthropic" in f for f in found)
    assert scan_text("nothing personal, ids 1234567890 and 60000", []) == []
    assert scan_text("SECRET name appears", ["Secret Name"]) == ["deny-listed 'Sec...'"]


def test_check_hygiene_flags_artefacts_size_and_privacy(tmp_path):
    (tmp_path / "ok.md").write_text("fine")
    (tmp_path / "leak.md").write_text("contact someone@" + "uni.edu")
    (tmp_path / "model.pt").write_bytes(b"0" * 10)
    (tmp_path / "big.csv").write_text("x" * 2_000_000)
    deny = tmp_path / "deny.txt"
    deny.write_text("# comment\nhidden\n")
    (tmp_path / "d.md").write_text("HIDDEN word")
    res = {r.name: r for r in check_hygiene(tmp_path, ["ok.md", "leak.md", "model.pt", "big.csv", "d.md"],
                                            denylist_path=deny, max_mb=1.0, total_mb=10.0)}
    privacy = res["no personal or third-party contact details"]
    assert not privacy.passed and "leak.md" in privacy.detail and "d.md" in privacy.detail
    assert not res["no weights, policies, pickles, caches or docs/ files"].passed
    assert not res["no file above 1 MiB"].passed
    assert res["tracked total at most 10 MiB"].passed
    clean = check_hygiene(tmp_path, ["ok.md"], denylist_path=deny, max_mb=1.0, total_mb=10.0)
    assert all(r.passed for r in clean)


def test_clean_deletes_only_own_outputs_and_refuses_curated_runs(tmp_path):
    p = _toy_repo(tmp_path)
    stale = tmp_path / "results/first/s1/stale.txt"
    stale.parent.mkdir(parents=True)
    stale.write_text("old")
    other = tmp_path / "results/first/default/keep.txt"
    other.parent.mkdir(parents=True)
    other.write_text("curated")
    seen = []

    def fake_runner(cmd, log_path, cwd, env):
        seen.append(stale.exists())
        out = tmp_path / "results/first/s1"
        out.mkdir(parents=True, exist_ok=True)
        (out / "ok.txt").write_text("done")
        return 0

    run_profile(p, root=tmp_path, python="py", runner=fake_runner, log=lambda _: None, only=["first"], clean=True)
    assert seen == [False] and other.exists()
    curated = Profile(name="full", description="", run_name="default", stages=p.stages)
    with pytest.raises(ValueError, match="refusing"):
        run_profile(curated, root=tmp_path, python="py", runner=fake_runner, log=lambda _: None, clean=True)
    assert other.exists()


# -------------------------------------------------------------------------------------------------- documents

def test_parse_quoted_number_precision():
    from src.reproducibility.checks import parse_quoted_number

    assert parse_quoted_number("$1,151") == pytest.approx((1151.0, 0.5))
    assert parse_quoted_number("+0.061")[0] == pytest.approx(0.061)
    assert parse_quoted_number("+0.061")[1] == pytest.approx(0.0005, abs=1e-8)
    assert parse_quoted_number("-0.018")[0] == pytest.approx(-0.018)


def test_check_documents_flags_stale_numbers(tmp_path):
    from src.reproducibility.checks import check_documents

    (tmp_path / "v.json").write_text(json.dumps({"auprc": 0.7423, "pnl_cents": 115102.4}))
    claims = [Claim(id="a", file="v.json", json="auprc", approx=0.742),
              Claim(id="p", file="v.json", json="pnl_cents", approx=115102, tol=60)]
    (tmp_path / "ok.md").write_text("PR-AUC 0.742<!--c:a--> and $1,151<!--c:p*0.01--> per episode")
    (tmp_path / "stale.md").write_text("PR-AUC 0.699<!--c:a--> and $1,151<!--c:p*0.01-->")
    (tmp_path / "unknown.md").write_text("value 1.0<!--c:nope-->")
    res = {r.name: r for r in check_documents(["ok.md", "stale.md", "unknown.md", "gone.md"], claims, tmp_path)}
    assert res["ok.md"].passed and "2 tagged numbers" in res["ok.md"].detail
    assert not res["stale.md"].passed and "document says 0.699" in res["stale.md"].detail
    assert not res["unknown.md"].passed and "unknown claim id" in res["unknown.md"].detail
    assert not res["gone.md"].passed
    assert not check_documents(["ok.md"], claims, tmp_path, min_markers=5)[0].passed


def test_project_guide_numbers_match_results():
    from src.reproducibility.checks import check_documents

    raw = load_yaml(ROOT / "configs" / "expected_results.yaml")
    res = check_documents(raw["documents"], parse_claims(raw), ROOT, min_markers=20)
    assert res and all(r.passed for r in res), [r.detail for r in res]

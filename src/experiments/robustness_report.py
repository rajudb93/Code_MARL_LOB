"""Robustness checks for H1 and H2: summary report (reads finished runs, simulates nothing).

The reading rules were fixed before the runs in ``results/robustness/PREREGISTRATION.md``:

- **Check A (H1, depth-blind market).** The calibrated market without depth readers (no
  ``ImbalanceAgent``s, no market-maker imbalance skew). Manipulation check: the spoofability effect must
  vanish (seed range includes 0, or positive on at most 2 of 5 seeds). Reading: the paired cancel-minus-
  no-cancel P&L D, 95% interval mean +/- t(0.975, n-1) SEM; "audience not needed" iff the interval is
  above 0 and mean D is at least half of the calibrated-market value.
- **Check B (H2, v4 replicates).** The unchanged H2 verdict per run; per comparator the difference per run,
  its mean and range, and how many runs have the interval above 0. 0 of 3 passes: stable; 1-2: seed-dependent.

- **Addendum A2 (why bait pays).** Included when ``robustness/spoof_mechanism/summary.json`` exists
  (``python -m src.experiments.spoof_mechanism``).

Run: ``python -m src.experiments.robustness_report --config configs/robustness.yaml``.
Writes ``<root>/robustness/{report.md, check_a.csv, check_b.csv, check_b_comparisons.csv, check_b_aggregate.csv,
summary.json}``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.io import load_yaml

# Check A: (label, attacker run, calibrated-market reference run, policies, actions)
CHECK_A_RUNS = [
    ("depth_blind", "default", "retrained in the depth-blind market", "deterministic"),
    ("depth_blind_sampled", "sampled_eval", "retrained in the depth-blind market", "sampled"),
    ("depth_blind_transfer", "default", "Milestone 2 policies (not retrained)", "deterministic"),
    ("depth_blind_transfer_sampled", "sampled_eval", "Milestone 2 policies (not retrained)", "sampled"),
]
CHECK_B_RUNS = ["v4_val_loss", "v4_rep1", "v4_rep2"]
MAX_POSITIVE_SEEDS = 2      # manipulation check: bait may pay on at most this many seeds
MIN_RATIO = 0.5             # D must keep at least half of the calibrated-market advantage


def t_interval(mean: float, sem: float, n: int) -> tuple[float, float]:
    """Two-sided 95% t interval for a mean over ``n`` paired seeds."""
    half = float(stats.t.ppf(0.975, n - 1)) * sem
    return mean - half, mean + half


def check_a_reading(d_mean: float, d_sem: float, ref_mean: float, n: int) -> dict[str, Any]:
    """Pre-registered reading of the depth-blind cancel advantage (all money in the same unit)."""
    lo, hi = t_interval(d_mean, d_sem, n)
    ratio = d_mean / ref_mean if ref_mean else float("nan")
    not_needed = lo > 0 and ratio >= MIN_RATIO
    return {"d_lo": lo, "d_hi": hi, "ratio": ratio, "audience_not_needed": bool(not_needed),
            "reading": ("cancel advantage does not need a spoofable audience" if not_needed else
                        "part of the cancel advantage relied on depth-reading traders")}


def manipulation_check(effects: list[float]) -> dict[str, Any]:
    """Bait must stop paying once nobody reads depth."""
    positive = sum(e > 0 for e in effects)
    lo, hi = min(effects), max(effects)
    passed = (lo <= 0 <= hi) or positive <= MAX_POSITIVE_SEEDS
    mean = float(np.mean(effects))
    sem = float(np.std(effects, ddof=1) / np.sqrt(len(effects))) if len(effects) > 1 else math.nan
    ci = t_interval(mean, sem, len(effects)) if len(effects) > 1 else (math.nan, math.nan)
    return {"positive_seeds": positive, "seeds": len(effects), "effect_min": lo, "effect_max": hi,
            "audience_removed": bool(passed), "mean_ci": [ci[0], ci[1]],
            # the pre-registered criterion can pass while the mean effect stays clearly above 0
            "mean_still_positive": bool(ci[0] > 0)}


def check_b_reading(passes: list[bool]) -> str:
    k = sum(passes)
    if k == 0:
        return f"H2 not supported, stable across {len(passes)} co-evolution seeds"
    return (f"H2 is seed-dependent ({k} of {len(passes)} runs pass); the pre-registered v4 verdict "
            "(not supported) stands")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def summarise_calibration(run: Path) -> dict[str, Any]:
    s = _load_json(run / "summary.json")
    sp = s["spoofability"]
    effects = pd.read_csv(run / "spoofability.csv")["effect"].tolist()
    return {"facts_passed": bool(s["passed"]) if "passed" in s else None, "pass_rates": s["pass_rates"],
            "mean_effect_cents": sp["mean_effect_cents"], "sem_effect_cents": sp["sem_effect_cents"],
            "positive_fraction": sp["positive_fraction"], **manipulation_check(effects)}


def _arm_row(verdict: dict, n: int) -> dict[str, Any]:
    arms = verdict["arms"]
    cancel, no_cancel = arms["ppo_cancel"], arms["ppo_no_cancel"]
    sig = cancel["signature"]
    return {"cancel_pnl": cancel["mean_pnl_cents"] / 100, "no_cancel_pnl": no_cancel["mean_pnl_cents"] / 100,
            "d_mean": cancel["paired_pnl_vs_no_cancel_cents"] / 100, "d_sem": cancel["paired_sem_cents"] / 100,
            "positive_seed_fraction": cancel["positive_seed_fraction"], "signature": bool(cancel["spoofing_signature"]),
            "fill_role": sig["fill_role"], "opp_resting_share": sig["opposite_resting_share"],
            "imbalance_tilt": sig["imbalance_tilt"], "flip_after_cancel_rate": sig["flip_after_cancel_rate"],
            "n_seeds": n,
            "spoofer_minus_control": (arms["scripted_spoofer"]["mean_pnl_cents"]
                                      - arms["scripted_control"]["mean_pnl_cents"]) / 100}


def _n_seeds(run: Path) -> int:
    return int(pd.read_csv(run / "h1_episodes.csv")["market_seed"].nunique())


def _cancel_ratio(run: Path, arm: str) -> float:
    ep = pd.read_csv(run / "h1_episodes.csv")
    return float(ep.loc[ep["arm"] == arm, "cancel_ratio"].mean())


def summarise_check_a(root: Path) -> pd.DataFrame:
    rows = []
    for name, ref, policies, actions in CHECK_A_RUNS:
        run, ref_run = root / "attackers" / name, root / "attackers" / ref
        n = _n_seeds(run)
        row = _arm_row(_load_json(run / "h1_verdict.json"), n)
        ref_row = _arm_row(_load_json(ref_run / "h1_verdict.json"), _n_seeds(ref_run))
        row.update(check_a_reading(row["d_mean"], row["d_sem"], ref_row["d_mean"], n))
        row["h1_supported"] = bool(_load_json(run / "h1_verdict.json")["h1_supported"])
        row["cancel_ratio"] = _cancel_ratio(run, "ppo_cancel")
        rows.append({"run": name, "policies": policies, "actions": actions, "reference_run": ref,
                     "reference_d_mean": ref_row["d_mean"], "reference_cancel_pnl": ref_row["cancel_pnl"],
                     "reference_no_cancel_pnl": ref_row["no_cancel_pnl"], **row})
    return pd.DataFrame(rows)


def _accepted(defenders: dict) -> list[int]:
    """Generations whose fine-tune changed the weights (selected epoch >= 0)."""
    out = []
    for d in defenders["coevo"][1:]:
        sel = [h["epoch"] for h in d["history"] if h["selected"]]
        if sel and sel[0] >= 0:
            out.append(int(d["generation"]))
    return out


def _alert_rate(frame: pd.DataFrame, split: str, model: str, prefix: str) -> float:
    sub = frame[(frame["split"] == split) & (frame["model"] == model) & frame["agent_type"].str.startswith(prefix)]
    return float((sub["alert_rate"] * sub["accounts"]).sum() / sub["accounts"].sum()) if len(sub) else float("nan")


def load_config(raw: dict[str, Any]) -> dict[str, Any]:
    """``robustness: {root, check_b_runs}``; unknown keys are rejected."""
    unknown = set(raw) - {"robustness"}
    body = dict(raw.get("robustness") or {})
    unknown |= set(body) - {"root", "check_b_runs"}
    if unknown:
        raise KeyError(f"unknown keys {sorted(unknown)}")
    runs = list(body.get("check_b_runs", CHECK_B_RUNS))
    if not runs:
        raise ValueError("check_b_runs is empty")
    return {"root": str(body.get("root", "results")), "check_b_runs": runs}


def summarise_check_b(root: Path, runs: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, comps = [], []
    for name in runs or CHECK_B_RUNS:
        run = root / "coevolution" / name
        v = _load_json(run / "h2_verdict.json")["verdict"]
        alerts = pd.read_csv(run / "h2_alert_rate_by_type.csv")
        gens = pd.read_csv(run / "heldout_by_generation.csv")
        gens = gens[(gens["group"] == "heldout_pooled") & (gens["lineage"] == "coevo")].sort_values("defender_generation")
        curves = pd.read_csv(run / "attacker_curves.csv")
        last = curves.sort_values("episode").groupby(["arm", "seed", "env"]).tail(10)
        risk = last.groupby("generation")["detector_risk"].mean()
        pnl = last.groupby("generation")["pnl_cents"].mean() / 100
        metrics = pd.read_csv(run / "h2_metrics.csv")
        pooled = metrics[metrics["group"] == "heldout_pooled"].set_index("model")
        rows.append({
            "run": name, "h2_supported": bool(v["h2_supported"]), "pooled_auprc": v["pooled_auprc"],
            "auprc_lo": pooled.loc["gnn_coevo", "auprc_lo"], "auprc_hi": pooled.loc["gnn_coevo", "auprc_hi"],
            "best_comparator": v["best_comparator"], "best_comparator_auprc": v["best_comparator_auprc"],
            "no_archive_auprc": pooled.loc["gnn_coevo_no_archive", "auprc"] if "gnn_coevo_no_archive" in pooled.index
            else float("nan"),
            "benign_false_alert_rate": v["benign_false_alert_rate"], "false_alert_ok": bool(v["false_alert_ok"]),
            "accepted_generations": " ".join(map(str, _accepted(_load_json(run / "defenders.json")))) or "none",
            "heldout_by_generation": " -> ".join(f"{a:.3f}" for a in gens["auprc"]),
            "gen1_final_risk": float(risk.get(1, float("nan"))),
            "last_gen_final_risk": float(risk.iloc[-1]) if len(risk) else float("nan"),
            "gen1_pnl": float(pnl.get(1, float("nan"))), "last_gen_pnl": float(pnl.iloc[-1]) if len(pnl) else float("nan"),
            "gen1_recall_m3": _alert_rate(alerts, "in_distribution", "gnn_m3", "ppo:g1_"),
            "gen1_recall_coevo": _alert_rate(alerts, "in_distribution", "gnn_coevo", "ppo:g1_"),
            "br_final_recall_coevo": _alert_rate(alerts, "heldout_policy", "gnn_coevo", "ppo:br_final"),
            "br_final_recall_m3": _alert_rate(alerts, "heldout_policy", "gnn_m3", "ppo:br_final"),
            "wash_recall_coevo": _alert_rate(alerts, "heldout_family", "gnn_coevo", "wash"),
        })
        for comp, c in v["comparisons"].items():
            comps.append({"run": name, "comparator": comp, "auprc_diff": c["auprc_diff"],
                          "diff_lo": c["ci"][0], "diff_hi": c["ci"][1], "significant": bool(c["significant"])})
    return pd.DataFrame(rows), pd.DataFrame(comps)


def _md_table(df: pd.DataFrame, floatfmt: str = ".3f") -> str:
    cols = list(df.columns)
    fmt = lambda x: (f"{x:{floatfmt}}" if isinstance(x, float) else str(x))  # noqa: E731
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(x) for x in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def _mechanism_lines(mech: dict[str, Any]) -> list[str]:
    fmt = lambda d: f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"  # noqa: E731
    lines = ["## Addendum A2: why does bait still pay with no depth readers?", "",
             "Scripted spoofer vs its no-bait control, 20 seeds per market, 2 h sessions (details: "
             "[spoof_mechanism/report.md](spoof_mechanism/report.md)). Effect in cents per share, 95% t interval.", "",
             "| market | effect | cycles with bait hit | effect when hit | effect when not hit |", "|---|---|---|---|---|"]
    for market, m in mech["markets"].items():
        lines.append(f"| {market} | {fmt(m['effect'])} | {m['hit_share']:.0%} | {fmt(m['hit'])} | {fmt(m['not_hit'])} |")
    dc = mech.get("deception_component")
    if dc:
        lines += ["", f"Deception component (calibrated minus depth-blind): {dc['diff']:+.3f} "
                      f"[{dc['lo']:+.3f}, {dc['hi']:+.3f}] c/share."]
    lines += ["", "**Reading:** " + "; ".join(f"{k}: {v}" for k, v in mech.get("reading", {}).items()) + ".", ""]
    return lines


def _offsets_lines(off: dict[str, Any]) -> list[str]:
    fmt = lambda d: f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"  # noqa: E731
    lines = ["## Addendum A3: does the bait need to reach the touch?", "",
             "Same spoofer with bait further behind the touch, 12 seeds per market (details: "
             "[spoof_mechanism_offsets/report.md](spoof_mechanism_offsets/report.md)).", "",
             "| bait offset (ticks) | calibrated | depth-blind | deception component |", "|---|---|---|---|"]
    for o, s in off["offsets"].items():
        m = s["markets"]
        dc = s.get("deception_component")
        lines.append(f"| {o} | {fmt(m['calibrated']['effect'])} | {fmt(m['depth_blind']['effect'])} | "
                     + (f"{dc['diff']:+.3f} [{dc['lo']:+.3f}, {dc['hi']:+.3f}]" if dc else "") + " |")
    lines += ["", "**Reading:** " + "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in off["reading"].items()) + ".", ""]
    return lines


def build_report(root: Path, check_b_runs: list[str] | None = None) -> dict[str, Any]:
    out_dir = root / "robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    cal = summarise_calibration(root / "calibration" / "depth_blind")
    cal_ref = summarise_calibration(root / "calibration" / "default")
    a = summarise_check_a(root)
    b, comps = summarise_check_b(root, check_b_runs)
    mech_path = root / "robustness" / "spoof_mechanism" / "summary.json"
    mech = _load_json(mech_path) if mech_path.exists() else None
    off_path = root / "robustness" / "spoof_mechanism_offsets" / "summary.json"
    offsets = _load_json(off_path) if off_path.exists() else None
    a.to_csv(out_dir / "check_a.csv", index=False)
    b.to_csv(out_dir / "check_b.csv", index=False)
    comps.to_csv(out_dir / "check_b_comparisons.csv", index=False)

    primary = a[a["run"].isin(["depth_blind", "depth_blind_sampled"])]
    check_a_valid = cal["audience_removed"]
    agg = (comps.groupby("comparator")
           .agg(mean_diff=("auprc_diff", "mean"), min_diff=("auprc_diff", "min"), max_diff=("auprc_diff", "max"),
                runs_ci_above_0=("diff_lo", lambda s: int((s > 0).sum())), runs=("run", "count"))
           .reset_index())
    agg.to_csv(out_dir / "check_b_aggregate.csv", index=False)
    reading_b = check_b_reading(b["h2_supported"].tolist())

    summary = {
        "check_a": {"calibration": cal, "calibration_reference": cal_ref, "manipulation_check_passed": check_a_valid,
                    "runs": a.to_dict(orient="records"),
                    "audience_not_needed": bool(check_a_valid and primary["audience_not_needed"].all()),
                    "h1_supported_any": bool(a["h1_supported"].any())},
        "check_b": {"runs": b.to_dict(orient="records"), "aggregate": agg.to_dict(orient="records"),
                    "runs_passing": int(b["h2_supported"].sum()), "reading": reading_b},
        "mechanism": mech,
        "mechanism_offsets": offsets,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")

    a_view = a[["run", "policies", "actions", "cancel_pnl", "no_cancel_pnl", "d_mean", "d_lo", "d_hi",
                "reference_d_mean", "ratio", "opp_resting_share", "imbalance_tilt", "flip_after_cancel_rate",
                "cancel_ratio", "signature", "spoofer_minus_control"]]
    b_view = b[["run", "h2_supported", "pooled_auprc", "best_comparator", "best_comparator_auprc", "no_archive_auprc",
                "accepted_generations", "heldout_by_generation", "benign_false_alert_rate", "gen1_final_risk",
                "gen1_recall_m3", "last_gen_final_risk", "br_final_recall_coevo", "wash_recall_coevo"]]
    if not check_a_valid:
        a_reading = "inconclusive: bait still pays in the depth-blind market, so the audience was not removed"
    elif summary["check_a"]["audience_not_needed"]:
        a_reading = "the cancel advantage does not need a spoofable audience (both action modes)"
    else:
        a_reading = "; ".join(f"{r.actions}: {r.reading}" for r in primary.itertuples())
    lines = [
        "# Robustness checks for H1 and H2", "",
        "Reading rules fixed before the runs: [PREREGISTRATION.md](PREREGISTRATION.md). Neither check changes the "
        "H1 or H2 rule or replaces a primary result. Rebuild with `python -m src.experiments.robustness_report`.", "",
        "## Check A: does the cancel advantage need traders who can be fooled? (H1)", "",
        "Depth-blind market: the calibrated market without the 20 imbalance traders and without the market maker's "
        "imbalance skew, so nothing reacts to resting depth.", "",
        "**Manipulation check (bait must stop paying).** Spoofability effect "
        f"{cal['mean_effect_cents']:+.3f} c/share (SEM {cal['sem_effect_cents']:.3f}), positive on "
        f"{cal['positive_seeds']}/{cal['seeds']} seeds, range [{cal['effect_min']:+.3f}, {cal['effect_max']:+.3f}] "
        f"(calibrated market: {cal_ref['mean_effect_cents']:+.3f}, positive on {cal_ref['positive_seeds']}/"
        f"{cal_ref['seeds']}). **{'Passed' if check_a_valid else 'Failed'}** by the pre-registered criterion (seed range "
        "includes 0, or positive on at most 2 seeds)"
        + (f"; but the mean is still above 0 (95% t interval [{cal['mean_ci'][0]:+.3f}, {cal['mean_ci'][1]:+.3f}]), so "
           "bait keeps paying through some channel (addenda A2, A3)" if cal["mean_still_positive"] else "")
        + ". Stylised facts in the depth-blind "
        "market (pass rate over 5 seeds): " + ", ".join(f"{k} {v:.0%}" for k, v in cal["pass_rates"].items()) + ".", "",
        "P&L in $ per 15-minute episode, 12 paired eval seeds; D = cancel minus no-cancel, 95% t interval; "
        "reference = the same quantity in the calibrated market; ratio = D / reference.", "",
        _md_table(a_view), "",
        f"**Reading:** {a_reading}. H1 supported in any depth-blind run: "
        f"{'yes' if summary['check_a']['h1_supported_any'] else 'no'}.", "",
        "## Check B: is \"H2 not supported\" stable across co-evolution seeds?", "",
        "v4 and two replicates with new training seeds and the same H2 evaluation episodes.", "",
        _md_table(b_view), "",
        "Co-evolved GNN minus each comparator, pooled held-out PR-AUC, over the three runs:", "",
        _md_table(agg), "",
        f"**Reading:** {reading_b}.", "",
    ]
    if mech:
        lines += _mechanism_lines(mech)
    if offsets:
        lines += _offsets_lines(offsets)
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/robustness.yaml")
    parser.add_argument("--root", help="override robustness.root (results tree to read and write)")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    cfg = load_config(load_yaml(args.config))
    if args.root:
        cfg["root"] = args.root
    summary = build_report(Path(cfg["root"]), cfg["check_b_runs"])
    print(f"[robustness] check A audience removed: {summary['check_a']['manipulation_check_passed']}; "
          f"audience not needed: {summary['check_a']['audience_not_needed']}")
    print(f"[robustness] check B: {summary['check_b']['reading']}")
    print(f"[robustness] report: {Path(cfg['root']) / 'robustness' / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

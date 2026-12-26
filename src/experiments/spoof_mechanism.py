"""Why does bait pay? Deception of depth readers versus a mechanical liquidity cushion.

Addendum A2 of ``results/robustness/PREREGISTRATION.md``. The scripted spoofer and its no-bait control run
on the same seeds (common random numbers) in two markets: the calibrated one and the depth-blind one (no
``ImbalanceAgent``s, no market-maker imbalance skew, so nothing reads depth beyond the touch). Every cycle
records the genuine trade's edge (cents per share versus the mid when the bait was placed) and how much bait
was hit during the lead time. Bait and control cycles share the same schedule, so they pair by cycle index.

- Spoofability effect per seed = bait edge minus control edge (the Milestone 1 positive control, recomputed).
- Deception component = calibrated effect minus depth-blind effect (Welch 95% interval over seeds).
- Cushion split: the paired per-cycle effect in cycles where bait was hit versus not hit, averaged per seed
  (descriptive: "hit" is an outcome of the bait arm).

Run: ``python -m src.experiments.spoof_mechanism --config configs/spoof_mechanism.yaml``
Writes ``<output_dir>/<run_name>/{report.md, cycles.csv, seeds.csv, summary.json, config_used.yaml}``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.attackers.scripted import ScriptedSpoofer, SpooferConfig
from src.simulator.config import SimulationConfig, from_dict
from src.simulator.exchange import NS_PER_SECOND
from src.simulator.market import Market
from src.utils.io import load_yaml, save_yaml

_SINGLE_THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
DEPTH_BLIND = {"imbalance": {"count": 0}, "market_maker": {"imbalance_skew_ticks": 0.0}}


@dataclass
class SpoofMechanismConfig:
    run_name: str = "spoof_mechanism"
    output_dir: str = "results/robustness"
    seeds: list[int] = field(default_factory=lambda: list(range(100, 120)))
    duration_s: float = 7_200.0
    workers: int = 2
    markets: dict[str, dict[str, Any]] = field(default_factory=lambda: {"calibrated": {}, "depth_blind": DEPTH_BLIND})
    spoofer: SpooferConfig = field(default_factory=SpooferConfig)
    bait_offsets: list[int] | None = None   # bait arms, ticks behind the touch (None: spoofer.bait_offset_ticks)

    def offsets(self) -> list[int]:
        return list(self.bait_offsets) if self.bait_offsets else [self.spoofer.bait_offset_ticks]


def load_config(raw: dict[str, Any]) -> tuple[SimulationConfig, SpoofMechanismConfig]:
    unknown = set(raw) - {"simulation", "spoof_mechanism"}
    if unknown:
        raise KeyError(f"unknown top-level keys {sorted(unknown)}")
    sim = SimulationConfig.from_dict(raw.get("simulation") or {})
    body = dict(raw.get("spoof_mechanism") or {})
    spoofer = from_dict(SpooferConfig, body.pop("spoofer", None))
    cfg = from_dict(SpoofMechanismConfig, body)
    cfg.spoofer = spoofer
    if any(o < 0 for o in cfg.offsets()):
        raise ValueError("bait_offsets must be >= 0")
    for name, overrides in cfg.markets.items():   # each market must build
        SimulationConfig.from_dict(_merge(sim.to_dict(), overrides or {}))
    return sim, cfg


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class InstrumentedSpoofer(ScriptedSpoofer):
    """``ScriptedSpoofer`` that also logs, per cycle, the genuine trade's edge and the bait hit before it.

    It overrides only ``wakeup`` to read state around the parent's own logic, so trading is unchanged.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.cycles: list[dict[str, Any]] = []
        self._fill_mark = 0

    def wakeup(self, current_time: int) -> None:
        if self._baiting:
            super().wakeup(current_time)
            self._fill_mark = self.bait_filled          # bait volume hit from here to the trade
            return
        n0, side, hit = len(self.executions), int(self.next_side), self.bait_filled - self._fill_mark
        super().wakeup(current_time)
        new = self.executions[n0:]
        qty = sum(e[3] for e in new)
        edge = sum(-e[1] * (e[2] - e[4]) * e[3] for e in new) / qty if qty else math.nan
        self.cycles.append({"cycle": len(self.cycles), "time_s": current_time / NS_PER_SECOND, "side": side,
                            "qty": qty, "edge": edge, "bait_hit": hit})


def run_arm(sim: SimulationConfig, cfg: SpoofMechanismConfig, market: str, seed: int, use_bait: bool,
            offset: int | None = None) -> pd.DataFrame:
    sim_cfg = SimulationConfig.from_dict(_merge(sim.to_dict(), cfg.markets[market] or {}))
    sim_cfg = dataclasses.replace(sim_cfg, seed=seed, duration_s=cfg.duration_s, record_events=False)
    m = Market(sim_cfg)
    offset = cfg.spoofer.bait_offset_ticks if offset is None else offset
    spoofer = InstrumentedSpoofer("spoofer", m.new_rng(), m.exchange,
                                  dataclasses.replace(cfg.spoofer, use_bait=use_bait, bait_offset_ticks=offset))
    m.add_agent(spoofer)
    m.kernel.run()
    out = pd.DataFrame(spoofer.cycles)
    out.insert(0, "offset", offset if use_bait else -1)
    out.insert(0, "arm", "bait" if use_bait else "control")
    out.insert(0, "seed", seed)
    out.insert(0, "market", market)
    out.attrs["execution_edge"] = spoofer.execution_edge()
    return out


def _weighted_edge(g: pd.DataFrame) -> float:
    g = g[g["qty"] > 0]
    return float((g["edge"] * g["qty"]).sum() / g["qty"].sum()) if len(g) else math.nan


def paired_cycles(cycles: pd.DataFrame) -> pd.DataFrame:
    """Bait and control cycles side by side (same market, seed and cycle index)."""
    keys = ["market", "seed", "cycle"]
    bait = cycles[cycles["arm"] == "bait"].set_index(keys)
    ctrl = cycles[cycles["arm"] == "control"].set_index(keys)
    ctrl = ctrl[["qty", "edge"]].rename(columns={"qty": "qty_control", "edge": "edge_control"})
    joined = bait[["side", "qty", "edge", "bait_hit"]].join(ctrl, how="inner")
    joined["diff"] = joined["edge"] - joined["edge_control"]
    joined["hit"] = joined["bait_hit"] > 0
    return joined.reset_index()


def _t_ci(values: np.ndarray) -> tuple[float, float, float, float]:
    v = values[np.isfinite(values)]
    if len(v) < 2:
        return (float(v.mean()) if len(v) else math.nan), math.nan, math.nan, math.nan
    mean, sem = float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))
    half = float(stats.t.ppf(0.975, len(v) - 1)) * sem
    return mean, sem, mean - half, mean + half


def welch(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Mean difference a - b with a Welch 95% interval."""
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    diff = float(a.mean() - b.mean())
    half = float(stats.t.ppf(0.975, df)) * se
    return {"diff": diff, "se": se, "lo": diff - half, "hi": diff + half, "df": df}


def summarise(cycles: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows = []
    for (market, seed), g in cycles.groupby(["market", "seed"]):
        b, c = _weighted_edge(g[g["arm"] == "bait"]), _weighted_edge(g[g["arm"] == "control"])
        rows.append({"market": market, "seed": seed, "edge_bait": b, "edge_control": c, "effect": b - c})
    seeds = pd.DataFrame(rows)
    pairs = paired_cycles(cycles)
    split = (pairs.groupby(["market", "seed", "hit"])["diff"].mean().unstack("hit")
             .rename(columns={True: "hit", False: "not_hit"}))
    hit_share = pairs.groupby(["market", "seed"])["hit"].mean()
    seeds = seeds.merge(split.reset_index(), on=["market", "seed"], how="left")
    seeds = seeds.merge(hit_share.rename("hit_share").reset_index(), on=["market", "seed"], how="left")
    out: dict[str, Any] = {"markets": {}}
    for market, g in seeds.groupby("market"):
        m: dict[str, Any] = {"seeds": int(len(g)), "positive_seeds": int((g["effect"] > 0).sum()),
                             "hit_share": float(g["hit_share"].mean())}
        for col in ("effect", "hit", "not_hit"):
            if col in g:
                mean, sem, lo, hi = _t_ci(g[col].to_numpy(dtype=float))
                m[col] = {"mean": mean, "sem": sem, "lo": lo, "hi": hi}
        out["markets"][market] = m
    if {"calibrated", "depth_blind"} <= set(seeds["market"]):
        cal = seeds.loc[seeds["market"] == "calibrated", "effect"].to_numpy(dtype=float)
        blind = seeds.loc[seeds["market"] == "depth_blind", "effect"].to_numpy(dtype=float)
        out["deception_component"] = welch(cal, blind)
    return seeds, out


def summarise_offsets(cycles: pd.DataFrame, offsets: list[int]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """``summarise`` per bait offset (each against the same control). One offset: the plain summary."""
    if "offset" not in cycles:
        cycles = cycles.assign(offset=np.where(cycles["arm"] == "bait", offsets[0], -1))
    ctrl = cycles[cycles["arm"] == "control"]
    frames, per = [], {}
    for o in offsets:
        seeds, s = summarise(pd.concat([ctrl, cycles[(cycles["arm"] == "bait") & (cycles["offset"] == o)]]))
        s["reading"] = reading(s)
        frames.append(seeds.assign(offset=o))
        per[str(o)] = s
    seeds = pd.concat(frames, ignore_index=True)
    if len(offsets) == 1:
        return seeds, per[str(offsets[0])]
    return seeds, {"offsets": per, "reading": reading_offsets(per)}


def reading_offsets(per: dict[str, dict[str, Any]]) -> dict[str, str]:
    """Pre-registered reading of addendum A3 (bait 3 and 8 ticks behind the touch)."""
    res: dict[str, str] = {}
    far = per.get("8", {}).get("markets", {}).get("depth_blind", {}).get("effect")
    if far:
        res["touch_channel"] = ("supported: with bait 8 ticks away the depth-blind effect is not distinguishable from 0"
                                if far["lo"] <= 0 <= far["hi"] else
                                "not supported: bait 8 ticks away still pays in the depth-blind market"
                                if far["lo"] > 0 else "bait 8 ticks away costs the spoofer in the depth-blind market")
    mid = per.get("3", {}).get("deception_component")
    if mid:
        res["deception_3_ticks"] = ("depth readers add a measurable part at 3 ticks" if mid["lo"] > 0 else
                                    "no measurable deception at 3 ticks")
    return res


def reading(summary: dict[str, Any]) -> dict[str, str]:
    """Pre-registered reading of addendum A2."""
    res: dict[str, str] = {}
    dc = summary.get("deception_component")
    if dc:
        res["deception"] = ("depth readers add a measurable part" if dc["lo"] > 0 else
                            "no measurable deception: removing depth readers does not measurably lower the effect")
    blind = summary["markets"].get("depth_blind")
    if blind and "hit" in blind and "not_hit" in blind:
        hit_pos = blind["hit"]["lo"] > 0
        not_hit_zero = blind["not_hit"]["lo"] <= 0 <= blind["not_hit"]["hi"]
        res["cushion"] = ("supported: the depth-blind gain comes from cycles where bait was hit" if hit_pos and
                          not_hit_zero else
                          "not as predicted: un-hit cycles also gain in the depth-blind market (unexplained channel)"
                          if not not_hit_zero else "not supported: hit cycles do not gain clearly")
    return res


def write_offsets_report(run_dir: Path, cfg: SpoofMechanismConfig, seeds: pd.DataFrame, summary: dict[str, Any]) -> None:
    fmt = lambda d: f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"  # noqa: E731
    lines = ["# Does the bait need to reach the touch?", "",
             "Addendum A3 of [PREREGISTRATION.md](../PREREGISTRATION.md). Scripted spoofer with bait at different "
             "distances behind the touch against its no-bait control, "
             f"{cfg.duration_s / 3600:g} h sessions, seeds {min(cfg.seeds)}-{max(cfg.seeds)}. Effect = bait minus "
             "control edge, cents per share; 95% t intervals over seeds.", "",
             "| bait offset (ticks) | market | effect | positive seeds | cycles with bait hit |", "|---|---|---|---|---|"]
    for o, s in summary["offsets"].items():
        for market, m in s["markets"].items():
            lines.append(f"| {o} | {market} | {fmt(m['effect'])} | {m['positive_seeds']}/{m['seeds']} | "
                         f"{m['hit_share']:.0%} |")
    lines += ["", "| bait offset (ticks) | deception component (calibrated minus depth-blind, Welch) |", "|---|---|"]
    for o, s in summary["offsets"].items():
        dc = s.get("deception_component")
        if dc:
            lines.append(f"| {o} | {dc['diff']:+.3f} [{dc['lo']:+.3f}, {dc['hi']:+.3f}] |")
    lines += [""] + [f"**{k.replace('_', ' ').capitalize()}:** {v}." for k, v in summary["reading"].items()] + [""]
    lines += ["## Per seed", "", "| offset | market | seed | effect |", "|---|---|---|---|"]
    for r in seeds.itertuples():
        lines.append(f"| {r.offset} | {r.market} | {r.seed} | {r.effect:+.3f} |")
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(run_dir: Path, cfg: SpoofMechanismConfig, seeds: pd.DataFrame, summary: dict[str, Any]) -> None:
    if "offsets" in summary:
        write_offsets_report(run_dir, cfg, seeds, summary)
        return
    read = reading(summary)
    lines = ["# Why does bait pay? Deception versus a mechanical cushion", "",
             "Addendum A2 of [PREREGISTRATION.md](../PREREGISTRATION.md). Scripted spoofer (bait "
             f"{cfg.spoofer.bait_levels} x {cfg.spoofer.bait_size} shares, {cfg.spoofer.bait_offset_ticks} tick behind "
             f"the touch, {cfg.spoofer.lead_s:g} s before each trade) against its no-bait control, "
             f"{cfg.duration_s / 3600:g} h sessions, seeds {min(cfg.seeds)}-{max(cfg.seeds)}. Edge in cents per share "
             "versus the mid when the bait was placed; 95% t intervals over seeds.", "",
             "| market | seeds | effect (bait - control) | positive seeds | cycles with bait hit | effect when hit "
             "| effect when not hit |", "|---|---|---|---|---|---|---|"]
    fmt = lambda d: f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"  # noqa: E731
    for market, m in summary["markets"].items():
        lines.append(f"| {market} | {m['seeds']} | {fmt(m['effect'])} | {m['positive_seeds']}/{m['seeds']} | "
                     f"{m['hit_share']:.0%} | {fmt(m['hit'])} | {fmt(m['not_hit'])} |")
    dc = summary.get("deception_component")
    if dc:
        lines += ["", f"**Deception component** (calibrated minus depth-blind effect, Welch): {dc['diff']:+.3f} "
                      f"[{dc['lo']:+.3f}, {dc['hi']:+.3f}] c/share: {read['deception']}."]
    if "cushion" in read:
        lines += ["", f"**Cushion:** {read['cushion']}."]
    lines += ["", "\"Hit\" is an outcome of the bait arm, so the hit/not-hit split is descriptive, not causal.", "",
              "## Per seed", "", "| market | seed | effect | when hit | when not hit | hit share |", "|---|---|---|---|---|---|"]
    for r in seeds.itertuples():
        lines.append(f"| {r.market} | {r.seed} | {r.effect:+.3f} | {r.hit:+.3f} | {r.not_hit:+.3f} | {r.hit_share:.0%} |")
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(sim: SimulationConfig, cfg: SpoofMechanismConfig, log: bool = True) -> dict[str, Any]:
    run_dir = Path(cfg.output_dir) / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_yaml({"simulation": sim.to_dict(), "spoof_mechanism": dataclasses.asdict(cfg)}, run_dir / "config_used.yaml")
    jobs = [(market, s, False, None) for market in cfg.markets for s in cfg.seeds]
    jobs += [(market, s, True, o) for o in cfg.offsets() for market in cfg.markets for s in cfg.seeds]
    start = time.perf_counter()
    if cfg.workers <= 1:
        frames = [run_arm(sim, cfg, *j) for j in jobs]
    else:
        saved = {k: os.environ.get(k) for k in _SINGLE_THREAD_ENV}
        os.environ.update({k: "1" for k in _SINGLE_THREAD_ENV})
        try:
            with ProcessPoolExecutor(cfg.workers) as pool:
                futs = [pool.submit(run_arm, sim, cfg, *j) for j in jobs]
                frames = []
                for i, f in enumerate(futs, 1):
                    frames.append(f.result())
                    if log and i % 10 == 0:
                        print(f"[spoof_mechanism] {i}/{len(jobs)} arms", flush=True)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    cycles = pd.concat(frames, ignore_index=True)
    cycles.to_csv(run_dir / "cycles.csv", index=False)
    return report(cfg, cycles, time.perf_counter() - start, log)


def report(cfg: SpoofMechanismConfig, cycles: pd.DataFrame | None = None, seconds: float | None = None,
           log: bool = True) -> dict[str, Any]:
    """Summaries and report from the per-cycle records (read from ``cycles.csv`` when not given)."""
    run_dir = Path(cfg.output_dir) / cfg.run_name
    if cycles is None:
        cycles = pd.read_csv(run_dir / "cycles.csv")
        prev = run_dir / "summary.json"
        seconds = json.loads(prev.read_text(encoding="utf-8")).get("seconds") if prev.exists() else None
    seeds, summary = summarise_offsets(cycles, cfg.offsets())
    seeds.to_csv(run_dir / "seeds.csv", index=False)
    summary["seconds"] = seconds
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(run_dir, cfg, seeds, summary)
    if log:
        per = summary["offsets"] if "offsets" in summary else {str(cfg.offsets()[0]): summary}
        for o, s in per.items():
            for market, m in s["markets"].items():
                print(f"[spoof_mechanism] offset {o}, {market}: effect {m['effect']['mean']:+.3f} c/share "
                      f"(hit {m['hit']['mean']:+.3f}, not hit {m['not_hit']['mean']:+.3f})", flush=True)
        for k, v in summary["reading"].items():
            print(f"[spoof_mechanism] {k}: {v}", flush=True)
        print(f"Report: {run_dir / 'report.md'}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/spoof_mechanism.yaml")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--run-name")
    parser.add_argument("--quick", action="store_true", help="2 seeds, 30-minute sessions")
    parser.add_argument("--stage", choices=["all", "report"], default="all",
                        help="report: rebuild the summary and report from the saved cycles.csv")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    sim, cfg = load_config(load_yaml(args.config))
    if args.workers:
        cfg.workers = args.workers
    if args.run_name:
        cfg.run_name = args.run_name
    if args.quick:
        cfg.seeds, cfg.duration_s = cfg.seeds[:2], 1_800.0
    if args.stage == "report":
        report(cfg)
    else:
        run(sim, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

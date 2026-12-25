"""Static figures for Milestone 5 (matplotlib, Agg, fixed palette). Every figure has a table twin in a report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from src.calibration.plots import SERIES, STYLE, TEXT, TEXT_2  # noqa: E402

# Colour follows the lever / attacker, never its rank. Marker shape repeats the identity.
LEVERS = {"baseline": ("Baseline", TEXT, "D"), "tick": ("Tick size", SERIES[0], "o"),
          "cancel_cap": ("Cancel cap", SERIES[1], "s"), "cancel_fee": ("Cancel fee", SERIES[2], "^"),
          "resting_time": ("Resting time", SERIES[4], "v")}
ATTACKER_STYLE = {"spoofer": ("Spoofer, fixed", SERIES[0], "o"), "spoofer_adapted": ("Spoofer, adapted", SERIES[1], "s"),
                  "layering": ("Layering, fixed", SERIES[2], "^")}
QUALITY_PANELS = [("spread_cents", "Spread (cents)"), ("cost_500_cents", "Cost of 500 shares (cents/share)"),
                  ("depth_10c", "Depth within 10 cents (shares)"), ("volatility_bp", "30 s volatility (bp)"),
                  ("pricing_error_cents", "Pricing error (cents)"), ("volume_per_min", "Volume (shares/min)")]


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path)
    plt.close(fig)
    return path


def _lever_handles(levers: dict[str, str]) -> list:
    return [plt.Line2D([], [], color=c, marker=m, ls="", label=lab)
            for key, (lab, c, m) in LEVERS.items() if key in levers.values()]


def plot_attack_gain(table: pd.DataFrame, levers: dict[str, str], path: Path) -> Path:
    """Net gain from bait with 95% intervals: settings on the y-axis, one marker per attacker."""
    names = list(levers)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(names) + 1.5))
        y = np.arange(len(names))[::-1]
        for j, (att, (label, color, marker)) in enumerate(ATTACKER_STYLE.items()):
            t = table[table["attacker"] == att].set_index("setting").loc[names]
            yy = y + 0.22 * (1 - j)
            ax.hlines(yy, t["net_gain_dollars_lo"], t["net_gain_dollars_hi"], color=color, lw=2)
            ax.plot(t["net_gain_dollars"], yy, marker, color=color, ms=6, mec="white", mew=0.8, label=label)
        ax.axvline(0, color=TEXT_2, lw=1)
        ax.set_yticks(y, names)
        ax.set_title("Gain from spoofing and layering under each rule")
        ax.set_xlabel("Net gain from bait after cancel fees ($ per session, 95% interval)")
        fig.legend(loc="lower center", ncol=3)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        return _save(fig, path)


def plot_quality(table: pd.DataFrame, levers: dict[str, str], path: Path) -> Path:
    """Attack-free market quality per setting, one measure per panel. The dashed line is the baseline."""
    names = list(levers)
    t = table.set_index("setting").loc[names]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(11, 0.46 * len(names) + 2.2), sharey=True)
        y = np.arange(len(names))[::-1]
        for ax, (col, title) in zip(axes.ravel(), QUALITY_PANELS):
            for yi, n in zip(y, names):
                _, color, marker = LEVERS[levers[n]]
                ax.plot(t.loc[n, col], yi, marker, color=color, ms=6)
            ax.axvline(t.loc["baseline", col], color=TEXT_2, lw=1, ls="--")
            ax.set_title(title)
            ax.set_yticks(y, names)
            ax.set_xlim(0, 1.1 * t[col].max())
            ax.xaxis.set_major_locator(MaxNLocator(5))
        fig.legend(handles=_lever_handles(levers), loc="lower center", ncol=5)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        return _save(fig, path)


def _place_numbers(ax: plt.Axes, points: list[tuple[float, float]]) -> None:
    """Number the points 1, 2, ...; points that coincide share one label, and each label takes the freest spot."""
    ax.autoscale_view()
    px = ax.transData.transform(np.asarray(points, dtype=float))
    scale = 72 / ax.figure.dpi  # pixels to points
    groups: list[list[int]] = []
    for i in range(len(px)):
        match = next((g for g in groups if np.hypot(*(px[g[0]] - px[i])) * scale < 2), None)
        groups.append([i]) if match is None else match.append(i)
    taken = [px[g[0]] * scale for g in groups]
    for g in groups:
        text, here = ", ".join(str(i + 1) for i in g), px[g[0]] * scale
        half = 2.6 * len(text)
        spots = [np.array([np.cos(a) * (9 + half), np.sin(a) * 12]) for a in np.arange(0, 2 * np.pi, np.pi / 6)]

        def room(d: np.ndarray) -> float:
            gaps = np.abs(np.asarray([t for t in taken if t is not taken[groups.index(g)]]) - (here + d))
            return float(np.min(np.maximum(gaps[:, 0] - half, gaps[:, 1])))

        best = max(spots, key=lambda d: min(room(d), 14))
        taken.append(here + best)
        ax.annotate(text, points[g[0]], textcoords="offset points", xytext=best, ha="center", va="center",
                    fontsize=8, color=TEXT)


def plot_tradeoff(attack: pd.DataFrame, quality: pd.DataFrame, levers: dict[str, str], path: Path) -> Path:
    """Net gain of the better spoofer (fixed or adapted) against the cost of immediacy. Lower left is better."""
    gain = attack[attack["attacker"].isin(["spoofer", "spoofer_adapted"])].groupby("setting")["net_gain_dollars"].max()
    q = quality.set_index("setting")
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.6, 5.0))
        numbers, points = [], []
        for i, (n, lever) in enumerate(levers.items(), start=1):
            _, color, marker = LEVERS[lever]
            points.append((q.loc[n, "cost_500_cents"], gain[n]))
            ax.plot(*points[-1], marker, color=color, ms=8, mec="white", mew=1)
            numbers.append(f"{i} {n}" + ("" if q.loc[n, "calibrated"] else " (facts fail)"))
        ax.axhline(0, color=TEXT_2, lw=1)
        ax.set_xlabel("Cost of a 500-share market order without attackers (cents/share)")
        ax.set_ylabel("Better spoofer's net gain ($ per session)")
        ax.set_title("Manipulation gain against the cost of trading")
        ax.legend(handles=_lever_handles(levers), loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5)
        ax.margins(0.08)
        _place_numbers(ax, points)
        ax.text(1.02, 1.0, "\n".join(numbers), transform=ax.transAxes, va="top", fontsize=8, color=TEXT)
        return _save(fig, path)


def plot_ablation(summary: pd.DataFrame, per_seed: pd.DataFrame, labels: dict[str, str], groups: dict[str, str],
                  path: Path) -> Path:
    """PR-AUC per variant: one small dot per training seed, a large marker for the mean; one panel per split."""
    names = [v for v in labels if v in set(summary["variant"])]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(groups), figsize=(3.4 * len(groups) + 2.4, 0.5 * len(names) + 1.5),
                                 squeeze=False, sharey=True)
        y = np.arange(len(names))[::-1]
        for ax, (group, title) in zip(axes[0], groups.items()):
            s = summary[summary["group"] == group].set_index("variant")
            for yi, n in zip(y, names):
                color = SERIES[0] if n == "full" else TEXT_2
                dots = per_seed[(per_seed["group"] == group) & (per_seed["variant"] == n)]["auprc"]
                ax.plot(dots, [yi] * len(dots), "o", color=color, ms=4, alpha=0.5)
                ax.plot(s.loc[n, "auprc"], yi, "D", color=color, ms=8, mec="white", mew=1.2)
            ax.set_title(title)
            ax.set_xlabel("PR-AUC (dots: training seeds)")
            ax.set_xlim(0, 1.03)
            ax.set_yticks(y, [labels[n] for n in names])
        fig.tight_layout()
        return _save(fig, path)


def plot_alert(alert: dict, path: Path) -> Path:
    """One alert: risk over time, top features, and the account's orders around the key order."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1, 1, 1.6]}, layout="constrained")
        ax = axes[0]
        ax.plot(alert["times"], alert["logits"], "-o", color=SERIES[0], ms=5)
        ax.axhline(alert["threshold_logit"], color=TEXT_2, lw=1, ls="--")
        ax.annotate("alert threshold", (alert["times"][-1], alert["threshold_logit"]), xytext=(0, -5), ha="right", va="top",
                    textcoords="offset points", fontsize=8, color=TEXT_2)
        ax.axvline(alert["alert_time"], color=TEXT_2, lw=1)
        ax.set_title("Risk score (logit) over time")
        ax.set_xlabel("Time (s); solid line: alert")
        ax = axes[1]
        feats = alert["features"][:8][::-1]
        ax.barh([f["feature"] for f in feats], [f["contribution"] for f in feats],
                color=[SERIES[1] if f["contribution"] > 0 else SERIES[0] for f in feats], height=0.6, zorder=3)
        ax.axvline(0, color=TEXT_2, lw=1)
        ax.set_title("Feature contributions (logit)")
        ax.set_xlabel("Orange raises the risk, blue lowers it")
        ax = axes[2]
        labelled: set[str] = set()
        for o in alert["episode_orders"]:
            color = SERIES[0] if o["side"] == "BUY" else SERIES[1]
            key = "Buy" if o["side"] == "BUY" else "Sell"
            ax.hlines(o["price"], o["start"], max(o["end"], o["start"] + 0.15), color=color,
                      lw=1.5 + 4 * min(1.0, o["quantity"] / 1_000), label=None if key in labelled else f"{key} order resting")
            labelled.add(key)
            if o["cancelled"]:
                ax.plot(o["end"], o["price"], "x", color=TEXT, ms=6, label=None if "c" in labelled else "Cancelled")
                labelled.add("c")
        for f in alert["episode_fills"]:
            ax.plot(f["time"], f["price"], "^" if f["side"] == "BUY" else "v", color=SERIES[5], ms=7, mec="white",
                    label=None if "f" in labelled else "Fill (up: buy, down: sell)")
            labelled.add("f")
        ax.set_title("The account's orders around the key order")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Price (cents)")
        ax.ticklabel_format(axis="y", useOffset=False)
        prices = [o["price"] for o in alert["episode_orders"] + alert["episode_fills"]]
        if prices:
            ax.set_ylim(min(prices) - 1.5, max(prices) + 1.5)
        else:
            ax.text(0.5, 0.5, "No own orders or fills in this window", transform=ax.transAxes, ha="center",
                    va="center", color=TEXT_2)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        if labelled:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        fig.suptitle(alert["title"], fontsize=11)
        return _save(fig, path)

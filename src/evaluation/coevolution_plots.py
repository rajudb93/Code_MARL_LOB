"""Static figures for Milestone 4 (matplotlib, Agg, fixed palette). Every figure has a table twin in report.md."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src.calibration.plots import BLUE, SERIES, STYLE, TEXT, TEXT_2  # noqa: E402

# Colour follows the lineage/model, never its rank.
LINEAGE_STYLE = {"coevo": (SERIES[0], "-", "o"), "no_archive": (SERIES[1], "--", "s"),
                 "fixed_matched": (SERIES[2], ":", "^")}
LINEAGE_LABEL = {"coevo": "Co-evolved (archive)", "no_archive": "Co-evolved, no archive", "fixed_matched": "Fixed data, matched"}
GROUP_TITLE = {"heldout_pooled": "All held-out splits", "heldout_family": "Held-out families",
               "heldout_regime": "Held-out parameter regime", "heldout_policy": "Held-out PPO policies"}


def _shared_legend(fig: plt.Figure, ax: plt.Axes) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4), bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1))


def plot_h2_auprc(metrics: pd.DataFrame, models: list[str], groups: list[str], labels: dict[str, str],
                  path: Path) -> Path:
    """PR-AUC with 95% episode-bootstrap intervals, one panel per held-out group, models on the y-axis."""
    groups = [g for g in groups if g in set(metrics["group"])]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(groups), figsize=(3.6 * len(groups) + 2.4, 0.42 * len(models) + 1.4),
                                 squeeze=False, sharey=True)
        ypos = np.arange(len(models))[::-1]
        for ax, group in zip(axes[0], groups):
            part = metrics[metrics["group"] == group].set_index("model")
            for y, m in zip(ypos, models):
                r = part.loc[m]
                color = SERIES[0] if m == "gnn_coevo" else TEXT_2
                ax.plot([r["auprc_lo"], r["auprc_hi"]], [y, y], color=color, lw=2, solid_capstyle="round")
                ax.plot(r["auprc"], y, "o", color=color, ms=8, mec="white", mew=1.5)
            ax.set_title(GROUP_TITLE.get(group, group))
            ax.set_xlabel("PR-AUC (95% episode bootstrap)")
            ax.set_xlim(0, 1.02)
            ax.set_yticks(ypos)
            ax.set_yticklabels([labels.get(m, m) for m in models])
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
    return path


def plot_crossplay(matrix: pd.DataFrame, path: Path) -> Path:
    """Heatmap of PR-AUC: defender generation (rows) x archive policy (columns), one panel per lineage."""
    lineages = list(dict.fromkeys(matrix["lineage"]))
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#eef4fc", BLUE, "#0b3a73"])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(lineages), figsize=(4.4 * len(lineages), 3.6), squeeze=False)
        for ax, lin in zip(axes[0], lineages):
            piv = matrix[matrix["lineage"] == lin].pivot_table(index="defender_generation", columns="policy",
                                                               values="auprc")
            img = ax.imshow(piv.to_numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto")
            for (i, j), v in np.ndenumerate(piv.to_numpy()):
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                            color="white" if v > 0.6 else TEXT)
            ax.set_xticks(range(piv.shape[1]))
            ax.set_xticklabels(piv.columns, rotation=45, ha="right")
            ax.set_yticks(range(piv.shape[0]))
            ax.set_yticklabels([f"D{g}" for g in piv.index])
            ax.set_xlabel("Archive attacker policy")
            ax.set_ylabel("Defender generation")
            ax.set_title(LINEAGE_LABEL.get(lin, lin))
            ax.grid(False)
        fig.colorbar(img, ax=axes[0].tolist(), label="PR-AUC", shrink=0.85)
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
    return path


def plot_heldout_by_generation(table: pd.DataFrame, path: Path) -> Path:
    part = table[table["group"] == "heldout_pooled"]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(5.6, 4.0))
        for lin, g in part.groupby("lineage", sort=False):
            color, ls, marker = LINEAGE_STYLE[lin]
            ax.plot(g["defender_generation"], g["auprc"], color=color, ls=ls, marker=marker, lw=2, ms=8,
                    label=LINEAGE_LABEL[lin])
        ax.set_xlabel("Defender generation (0 = Milestone 3 GNN)")
        ax.set_ylabel("Pooled held-out PR-AUC")
        ax.set_ylim(0, 1.02)
        ax.set_xticks(sorted(part["defender_generation"].unique()))
        ax.set_title("Held-out detection by defender generation")
        _shared_legend(fig, ax)
        fig.savefig(path)
        plt.close(fig)
    return path


def plot_dynamics(curves: pd.DataFrame, defenders: dict[str, list[dict]], path: Path) -> Path:
    """Attacker P&L and streamed risk per generation (training episodes), and defender validation PR-AUC."""
    gens = sorted(curves["generation"].unique())
    col = "detector_score" if "detector_score" in curves.columns else "detector_risk"
    agg = curves.groupby("generation").agg(pnl=("pnl_cents", "mean"), risk=(col, "mean"),
                                           pnl_sd=("pnl_cents", "std"), risk_sd=(col, "std"))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8))
        ax = axes[0]
        ax.bar(gens, agg["pnl"] / 100, color=SERIES[0], width=0.6)
        ax.errorbar(gens, agg["pnl"] / 100, yerr=agg["pnl_sd"] / 100, fmt="none", ecolor=TEXT_2, lw=1.2)
        ax.set_title("Attacker P&L per training episode")
        ax.set_xlabel("Attacker generation")
        ax.set_ylabel("Mean P&L ($), ±1 SD")
        ax.set_xticks(gens)
        ax = axes[1]
        ax.bar(gens, agg["risk"], color=SERIES[1], width=0.6)
        ax.errorbar(gens, agg["risk"], yerr=agg["risk_sd"], fmt="none", ecolor=TEXT_2, lw=1.2)
        ax.set_title("Detection by the defender it trained against")
        ax.set_xlabel("Attacker generation")
        ax.set_ylabel("Mean final penalty score, ±1 SD" if col == "detector_score" else "Mean final GNN risk, ±1 SD")
        ax.set_ylim(0, 1.02)
        ax.set_xticks(gens)
        ax = axes[2]
        for lin, entries in defenders.items():
            pts = [(e["generation"], e["val_auprc"]) for e in entries if e["generation"] > 0]
            if pts:
                color, ls, marker = LINEAGE_STYLE[lin]
                ax.plot(*zip(*pts), color=color, ls=ls, marker=marker, lw=2, ms=8, label=LINEAGE_LABEL[lin])
        ax.set_title("Defender validation PR-AUC")
        ax.set_xlabel("Defender generation")
        ax.set_ylabel("Val PR-AUC (own val set)")
        ax.set_ylim(0, 1.02)
        ax.set_xticks([g for g in gens])
        _shared_legend(fig, ax)
        fig.savefig(path)
        plt.close(fig)
    return path

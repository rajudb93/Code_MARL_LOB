"""Static figures for the Milestone 2 attacker experiment (matplotlib, Agg, fixed palette)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.calibration.plots import SERIES, STYLE, TEXT_2  # noqa: E402

ARM_STYLE = {"ppo_cancel": (SERIES[0], "PPO with cancel"), "ppo_no_cancel": (SERIES[1], "PPO no-cancel baseline")}


def plot_learning_curves(curves: pd.DataFrame, path: Path, window: int = 25) -> Path:
    """Rolling mean episode P&L and return per arm (averaged over training seeds and envs)."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
        for arm, g in curves.groupby("arm"):
            color, label = ARM_STYLE.get(arm, (TEXT_2, arm))
            mean = g.groupby("episode")[["pnl_cents", "return"]].mean()
            roll = mean.rolling(window, min_periods=1).mean()
            axes[0].plot(roll.index, roll["pnl_cents"] / 100, color=color, lw=2, label=label)
            axes[1].plot(roll.index, roll["return"], color=color, lw=2, label=label)
        axes[0].set_ylabel("Episode P&L ($, rolling mean)")
        axes[1].set_ylabel("Episode return (P&L - inventory penalty)")
        for ax in axes:
            ax.axhline(0, color=TEXT_2, lw=0.8)
            ax.set_xlabel("Training episode (per environment)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(path)
        plt.close(fig)
    return path

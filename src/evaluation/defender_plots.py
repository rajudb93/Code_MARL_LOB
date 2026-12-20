"""Static figures for the defender benchmark (matplotlib, Agg, fixed palette)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from src.calibration.plots import BLUE, SERIES, STYLE, TEXT_2  # noqa: E402

# Colour follows the model, never its rank; the ablation shares the GNN hue with a dashed line.
MODEL_STYLE = {
    "gnn": (SERIES[0], "-"),
    "gnn_static": (SERIES[0], "--"),
    "rules": (SERIES[1], "-"),
    "gbm": (SERIES[2], "-"),
    "logreg": (SERIES[3], "-"),
    "pnn": (SERIES[4], "-"),
}
SHORT = {"gnn": "Temporal GNN", "gnn_static": "GNN (static)", "rules": "Rules", "gbm": "GBM",
         "logreg": "Logistic reg.", "pnn": "Prob. NAM"}
SPLIT_TITLE = {"test": "Test: seen attacker types, unseen seeds",
               "test_heldout": "Held-out attacker types"}


def _shared_legend(fig: plt.Figure, ax: plt.Axes) -> None:
    """One legend below all panels, so it never covers a curve."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))


def plot_pr_curves(final: pd.DataFrame, models: list[str], splits: list[str], path: Path) -> Path:
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(splits), figsize=(5.2 * len(splits), 4.6), squeeze=False)
        for ax, split in zip(axes[0], splits):
            part = final[final["split"] == split]
            y = part["label"].to_numpy()
            for m in models:
                color, ls = MODEL_STYLE[m]
                p, r, _ = precision_recall_curve(y, part[m].to_numpy())
                ax.plot(r, p, color=color, ls=ls, lw=2, label=SHORT[m])
            ax.axhline(y.mean(), color=TEXT_2, lw=1, ls=":", label="Prevalence")
            ax.set_title(SPLIT_TITLE.get(split, split))
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.02)
        _shared_legend(fig, axes[0][0])
        fig.savefig(path)
        plt.close(fig)
    return path


def plot_auprc_over_time(over_time: pd.DataFrame, models: list[str], path: Path) -> Path:
    splits = list(dict.fromkeys(over_time["split"]))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(splits), figsize=(5.2 * len(splits), 4.2), squeeze=False)
        for ax, split in zip(axes[0], splits):
            part = over_time[over_time["split"] == split]
            minutes = part["t"].to_numpy() / 60.0
            for m in models:
                color, ls = MODEL_STYLE[m]
                ax.plot(minutes, part[m].to_numpy(), color=color, ls=ls, lw=2, label=SHORT[m])
            ax.set_title(SPLIT_TITLE.get(split, split))
            ax.set_xlabel("Snapshot time (simulated minutes)")
            ax.set_ylabel("AUPRC (accounts active so far)")
            ax.set_ylim(0, 1.02)
        _shared_legend(fig, axes[0][0])
        fig.savefig(path)
        plt.close(fig)
    return path


def plot_pnn_shapes(shapes: dict[str, pd.DataFrame], path: Path) -> Path:
    panels = [(name, feat) for name, df in shapes.items() for feat in dict.fromkeys(df["feature"])]
    titles = {"price": "Price model: logit(up) - logit(down)", "exec": "Execution model: logit(fill)"}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(panels), figsize=(2.6 * len(panels), 2.8), squeeze=False)
        for ax, (name, feat) in zip(axes[0], panels):
            df = shapes[name][shapes[name]["feature"] == feat]
            ax.plot(df["value"], df["contribution"], color=BLUE, lw=2)
            ax.axhline(0, color=TEXT_2, lw=0.8)
            ax.set_xlabel(feat)
            ax.set_ylabel("Contribution")
            ax.set_title(titles[name], fontsize=8)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
    return path


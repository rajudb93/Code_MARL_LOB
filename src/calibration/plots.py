"""Diagnostic plots for the stylised-fact calibration (static PNGs for the report)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from src.calibration.stylized_facts import acf  # noqa: E402

# Validated categorical palette (fixed order) and text inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
# Slots 4-6 of the same validated order (CVD/normal-vision checks pass for all six).
YELLOW, MAGENTA, GREEN = "#f2a600", "#ee7fac", "#008a17"
SERIES = (BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN)
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": TEXT_2,
    "axes.labelcolor": TEXT,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "lines.linewidth": 1.5,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
}


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_price_path(l1: pd.DataFrame, path: Path, warmup_s: float) -> Path:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 3.6))
        hours = l1["time"] / 3600.0
        ax.plot(hours, l1["fundamental"] / 100.0, color=ORANGE, lw=1.2, label="Fundamental value")
        ax.plot(hours, l1["mid"] / 100.0, color=BLUE, lw=1.0, label="Mid price")
        ax.axvspan(0, warmup_s / 3600.0, color=GRID, alpha=0.6, lw=0, label="Warm-up (excluded)")
        ax.set_xlabel("Simulated time (hours)")
        ax.set_ylabel("Price ($)")
        ax.set_title("Mid price tracks the fundamental value")
        ax.legend(loc="best")
        return _save(fig, path)


def plot_return_distribution(returns: np.ndarray, path: Path) -> Path:
    r = np.asarray(returns, dtype=float)
    z = (r - r.mean()) / r.std()
    with plt.rc_context(STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
        bins = np.linspace(-max(6, np.abs(z).max()), max(6, np.abs(z).max()), 81)
        ax1.hist(z, bins=bins, density=True, color=BLUE, alpha=0.75, edgecolor="white", lw=0.4,
                 label="Simulated returns")
        grid = np.linspace(bins[0], bins[-1], 400)
        ax1.plot(grid, stats.norm.pdf(grid), color=ORANGE, lw=1.6, label="Standard normal")
        ax1.set_yscale("log")
        ax1.set_ylim(bottom=1e-4)
        ax1.set_xlabel("Standardised log return")
        ax1.set_ylabel("Density (log scale)")
        ax1.set_title("Fatter tails than a Gaussian")
        ax1.legend()

        (osm, osr), (slope, intercept, _) = stats.probplot(z, dist="norm")
        ax2.scatter(osm, osr, s=8, color=BLUE, alpha=0.7, lw=0, label="Simulated quantiles")
        ax2.plot(osm, slope * osm + intercept, color=ORANGE, lw=1.4, label="Gaussian reference")
        ax2.set_xlabel("Theoretical normal quantile")
        ax2.set_ylabel("Sample quantile")
        ax2.set_title("Normal Q-Q plot")
        ax2.legend()
        fig.tight_layout()
        return _save(fig, path)


def plot_autocorrelations(returns: np.ndarray, path: Path, max_lag: int = 30) -> Path:
    r = np.asarray(returns, dtype=float)
    max_lag = min(max_lag, len(r) // 4)
    lags = np.arange(1, max_lag + 1)
    band = 1.96 / np.sqrt(len(r))
    rho_r, rho_a = acf(r, max_lag), acf(np.abs(r), max_lag)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
        for ax, rho, title in (
            (axes[0], rho_r, "Returns r: near-zero autocorrelation"),
            (axes[1], rho_a, "Absolute returns |r|: volatility clustering"),
        ):
            ax.axhspan(-band, band, color=GRID, lw=0, zorder=0, label="95% band (i.i.d.)")
            ax.bar(lags, rho, width=0.6, color=BLUE, zorder=2, label="Sample ACF")
            ax.axhline(0, color=TEXT_2, lw=0.8)
            ax.set_xlabel("Lag (bars)")
            ax.set_title(title)
        axes[0].set_ylabel("Autocorrelation")
        axes[0].legend(loc="upper right")
        fig.tight_layout()
        return _save(fig, path)


def plot_volume_volatility(bars: pd.DataFrame, path: Path) -> Path:
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6, 4))
        v = bars["volume"].to_numpy()
        a = bars["abs_return"].to_numpy() * 1e4
        ax.scatter(v, a, s=8, color=BLUE, alpha=0.35, lw=0, label="Bars")
        deciles = pd.qcut(v, 10, duplicates="drop")
        binned = pd.DataFrame({"v": v, "a": a, "d": deciles}).groupby("d", observed=True).mean()
        ax.plot(binned["v"], binned["a"], color=ORANGE, marker="o", ms=5, lw=1.6,
                label="Mean per volume decile")
        ax.set_xlabel("Bar volume (shares)")
        ax.set_ylabel("|Log return| (bps)")
        ax.set_title("Higher volume, larger price moves")
        ax.legend()
        return _save(fig, path)


def plot_activity_timeseries(bars: pd.DataFrame, path: Path, window: int = 10) -> Path:
    """Small multiples (shared time axis): rolling volatility and rolling volume."""
    hours = bars["end_time"] / 3600.0
    vol = bars["abs_return"].rolling(window, min_periods=1).mean() * 1e4
    volu = bars["volume"].rolling(window, min_periods=1).mean()
    with plt.rc_context(STYLE):
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
        ax1.plot(hours, vol, color=BLUE, lw=1.2)
        ax1.set_ylabel("Mean |r| (bps)")
        ax1.set_title(f"Volatility and volume move together (rolling {window}-bar means)")
        ax2.plot(hours, volu, color=AQUA, lw=1.2)
        ax2.set_ylabel("Volume per bar")
        ax2.set_xlabel("Simulated time (hours)")
        fig.tight_layout()
        return _save(fig, path)


def make_all_plots(l1: pd.DataFrame, bars: pd.DataFrame, out_dir: Path, warmup_s: float) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    r = bars["log_return"].to_numpy()
    return [
        plot_price_path(l1, out_dir / "price_path.png", warmup_s),
        plot_return_distribution(r, out_dir / "return_distribution.png"),
        plot_autocorrelations(r, out_dir / "autocorrelation.png"),
        plot_volume_volatility(bars, out_dir / "volume_volatility.png"),
        plot_activity_timeseries(bars, out_dir / "activity_timeseries.png"),
    ]

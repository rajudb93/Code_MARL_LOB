"""Aggregate simulator output into fixed-time bars for statistical testing."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_bars(
    l1: pd.DataFrame, trades: pd.DataFrame, bar_seconds: float, warmup_s: float = 0.0
) -> pd.DataFrame:
    """Build bars of mid-price log returns and traded volume.

    The mid price at each bar boundary is the last L1 snapshot at or before that
    boundary. Volume is the number of shares traded within (start, end]. Bars
    start at ``warmup_s`` so the initial transient is excluded.

    Returns a DataFrame with columns ``end_time, mid, log_return, abs_return,
    volume, num_trades`` (one row per bar).
    """
    if bar_seconds <= 0:
        raise ValueError("bar_seconds must be positive")
    snaps = l1[["time", "mid"]].dropna().sort_values("time")
    if snaps.empty:
        raise ValueError("no valid mid-price snapshots")
    end = snaps["time"].iloc[-1]
    edges = np.arange(warmup_s, end + 1e-9, bar_seconds)
    if len(edges) < 3:
        raise ValueError("simulation too short for the requested bar size")
    idx = np.searchsorted(snaps["time"].to_numpy(), edges, side="right") - 1
    valid = idx >= 0
    edges, idx = edges[valid], idx[valid]
    mid = snaps["mid"].to_numpy()[idx]
    log_ret = np.diff(np.log(mid))

    t = trades["time"].to_numpy() if len(trades) else np.empty(0)
    q = trades["quantity"].to_numpy() if len(trades) else np.empty(0)
    volume = np.histogram(t, bins=edges, weights=q)[0]
    count = np.histogram(t, bins=edges)[0]
    return pd.DataFrame({
        "end_time": edges[1:],
        "mid": mid[1:],
        "log_return": log_ret,
        "abs_return": np.abs(log_ret),
        "volume": volume.astype(np.int64),
        "num_trades": count.astype(np.int64),
    })

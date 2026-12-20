"""Per-account surveillance features at time t (causal: events with time <= t only).

These are the classic order-level surveillance statistics (order-to-trade
ratio, cancel ratios, cancel latency, large-order cancels, cancel-then-
opposite-fill, aggressive bursts, self-trades). The rule-based and supervised
tabular baselines both use them. They are computed from the same remapped
``EpisodeData`` as the graphs, so every detector sees the same information.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.defender.graph_builder import EpisodeData

FEATURES = (
    "log_submits", "log_cancels", "log_fills", "log_market_orders", "log_modifies", "log_volume",
    "otr", "cancel_ratio", "cancel_volume_ratio", "mean_log_size", "max_log_size", "max_depth_share",
    "large_cancels", "fast_cancel_frac", "median_log_cancel_latency", "mean_cancel_distance",
    "flip_after_cancel_rate", "flip_after_cancel_count", "market_burst_max", "self_trade_frac",
    "net_direction",
)
FLIP_WINDOW_S = 2.0
FAST_CANCEL_S = 5.0
BURST_WINDOW_S = 5.0
LARGE_DEPTH_SHARE = 0.5


def cancel_flip_flags(ep: EpisodeData, t: float, window_s: float = FLIP_WINDOW_S) -> pd.DataFrame:
    """Orders cancelled by t, flagged if the same account executed on the *opposite*
    side within ``window_s`` seconds of the cancel (executions up to t only).

    That pattern is the core of spoofing and layering: displayed interest on
    one side is withdrawn around a genuine trade on the other side.
    """
    o = ep.orders
    c = o[o["cancel_time"].to_numpy() <= t]
    canc = pd.DataFrame({
        "time": c["cancel_time"].to_numpy(),
        "key": c["account"].to_numpy().astype(np.int64) * 4 + (1 - c["side"].to_numpy()),  # opposite side
        "order_idx": c.index.to_numpy(),
    }).sort_values("time", kind="stable")
    ex = ep.executions
    ex = ex[ex["time"].to_numpy() <= t]
    exe = pd.DataFrame({
        "time": ex["time"].to_numpy(),
        "key": ex["account"].to_numpy().astype(np.int64) * 4 + (1 + ex["side"].to_numpy()),
        "hit": True,
    }).sort_values("time", kind="stable")
    if len(canc) == 0:
        return canc.assign(flip=np.zeros(0, dtype=bool))
    merged = pd.merge_asof(canc, exe, on="time", by="key", direction="nearest", tolerance=window_s)
    merged["flip"] = merged["hit"].notna().to_numpy()
    return merged[["order_idx", "time", "flip"]].sort_values("order_idx").reset_index(drop=True)


def _group_max(keys: np.ndarray, values: np.ndarray, size: int, fill: float = 0.0) -> np.ndarray:
    out = np.full(size, -np.inf)
    np.maximum.at(out, keys, values)
    out[~np.isfinite(out)] = fill
    return out


def _group_mean(keys: np.ndarray, values: np.ndarray, size: int, fill: float = 0.0) -> np.ndarray:
    s = np.bincount(keys, weights=values, minlength=size)
    n = np.bincount(keys, minlength=size)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), fill)


def account_features(ep: EpisodeData, t: float) -> pd.DataFrame:
    """One row per (remapped) account, columns ``FEATURES``."""
    n = ep.num_accounts
    o = ep.orders
    sub = o[o["submit_time"].to_numpy() <= t]
    acc = sub["account"].to_numpy()
    qty = sub["quantity"].to_numpy().astype(float)
    is_mkt = sub["is_market"].to_numpy()
    lim = ~is_mkt
    ex = ep.executions
    ex = ex[ex["time"].to_numpy() <= t]
    ex_acc = ex["account"].to_numpy()

    n_sub = np.bincount(acc, minlength=n)
    n_lim = np.bincount(acc[lim], minlength=n)
    n_mkt = np.bincount(acc[is_mkt], minlength=n)
    n_fill = np.bincount(ex_acc, minlength=n)
    vol = np.bincount(ex_acc, weights=ex["quantity"].to_numpy(), minlength=n)
    signed = np.bincount(ex_acc, weights=ex["side"].to_numpy() * ex["quantity"].to_numpy(), minlength=n)
    md = ep.modifies
    md = md[md["time"].to_numpy() <= t]
    n_mod = np.bincount(o["account"].to_numpy()[md["order_idx"].to_numpy()], minlength=n) if len(md) else np.zeros(n)

    filled_by_order = np.bincount(ex["order_idx"].to_numpy(), weights=ex["quantity"].to_numpy(), minlength=len(o))
    cmask = sub["cancel_time"].to_numpy() <= t
    c_idx = sub.index.to_numpy()[cmask]
    c_acc = acc[cmask]
    n_canc = np.bincount(c_acc, minlength=n)
    c_left = np.maximum(qty[cmask] - filled_by_order[c_idx], 0)
    canc_vol = np.bincount(c_acc, weights=c_left, minlength=n)
    lim_vol = np.bincount(acc[lim], weights=qty[lim], minlength=n)
    latency = sub["cancel_time"].to_numpy()[cmask] - sub["submit_time"].to_numpy()[cmask]
    depth_share = qty / np.maximum(np.nan_to_num(sub["depth_same"].to_numpy(), nan=0.0), 1.0)
    side = sub["side"].to_numpy()
    dist = np.where(side > 0, sub["bid_before"].to_numpy() - sub["price"].to_numpy(),
                    sub["price"].to_numpy() - sub["ask_before"].to_numpy()) / ep.tick
    dist = np.clip(np.nan_to_num(dist, nan=0.0), -5, 20)

    flips = cancel_flip_flags(ep, t)
    f_acc = o["account"].to_numpy()[flips["order_idx"].to_numpy()] if len(flips) else np.empty(0, dtype=np.int64)
    n_flip = np.bincount(f_acc[flips["flip"].to_numpy()], minlength=n) if len(flips) else np.zeros(n)

    # Max number of market orders by one account in any BURST_WINDOW_S window.
    m_t = sub["submit_time"].to_numpy()[is_mkt]
    m_a = acc[is_mkt]
    burst = np.zeros(n)
    if len(m_t):
        key = m_a * 1e7 + m_t  # episodes are far shorter than 1e7 s
        order = np.argsort(key, kind="stable")
        key = key[order]
        count = np.arange(len(key)) - np.searchsorted(key, key - BURST_WINDOW_S, side="right") + 1
        burst = _group_max(m_a[order], count.astype(float), n)

    tr = ep.trades
    tr = tr[tr["time"].to_numpy() <= t]
    self_fills = np.bincount(tr["maker_account"].to_numpy()[tr["self_trade"].to_numpy()], minlength=n) * 2

    def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.where(b > 0, a / np.maximum(b, 1e-12), 0.0)

    feats = {
        "log_submits": np.log1p(n_sub),
        "log_cancels": np.log1p(n_canc),
        "log_fills": np.log1p(n_fill),
        "log_market_orders": np.log1p(n_mkt),
        "log_modifies": np.log1p(n_mod),
        "log_volume": np.log1p(vol),
        "otr": n_sub / (n_fill + 1.0),
        "cancel_ratio": ratio(n_canc, n_lim),
        "cancel_volume_ratio": ratio(canc_vol, lim_vol),
        "mean_log_size": _group_mean(acc, np.log1p(qty), n),
        "max_log_size": _group_max(acc, np.log1p(qty), n),
        "max_depth_share": _group_max(acc[lim], np.log1p(depth_share[lim]), n),
        "large_cancels": np.log1p(np.bincount(c_acc[depth_share[cmask] > LARGE_DEPTH_SHARE], minlength=n)),
        "fast_cancel_frac": ratio(np.bincount(c_acc[latency < FAST_CANCEL_S], minlength=n), n_canc),
        "median_log_cancel_latency": _group_median(c_acc, np.log1p(latency), n),
        "mean_cancel_distance": _group_mean(c_acc, dist[cmask], n),
        "flip_after_cancel_rate": ratio(n_flip, n_canc),
        "flip_after_cancel_count": np.log1p(n_flip),
        "market_burst_max": burst,
        "self_trade_frac": ratio(self_fills, n_fill),
        "net_direction": ratio(np.abs(signed), vol),
    }
    return pd.DataFrame(feats, columns=list(FEATURES))


def _group_median(keys: np.ndarray, values: np.ndarray, size: int, fill: float = 0.0) -> np.ndarray:
    out = np.full(size, fill)
    if len(keys):
        s = pd.Series(values).groupby(keys).median()
        out[s.index.to_numpy()] = s.to_numpy()
    return out

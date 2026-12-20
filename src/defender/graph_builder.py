"""Causal temporal heterogeneous graphs built from the exchange event log.

Pipeline:

1. ``prepare_episode`` turns one episode's anonymous public data (event log,
   trade tape, L1 recorder) into per-order, per-execution and per-trade
   tables. It **remaps account ids with a fresh random permutation per
   episode**, so an account's integer id (or node position) carries no
   information about its role across episodes. It drops the evaluation-only
   ``fundamental`` column.
2. ``build_snapshot(ep, t, window_s)`` builds the graph *as surveillance would
   see it at time t*. Every feature and edge is a function of events with
   ``time <= t`` only. Book context for an order or trade comes from the last
   L1 sample *strictly before* it. Labels are never touched.
3. ``build_sequence`` returns snapshots at a list of times. The temporal model
   (``gnn_model.TemporalHeteroGNN``) consumes them in order.

Graph schema (one snapshot):

- ``account`` nodes: **every** registered account (fixed across snapshots, so a
  recurrent state can follow each account), in remapped-id order.
- ``order`` nodes: orders submitted at or before t that were still live at
  some point in the window ``(t - window_s, t]``.
- ``trade`` nodes: trades in the window.
- edges: ``(account, submits, order)``, ``(account, cancels, order)``
  (cancelled by t), ``(order, matches, trade)`` for both the maker and the
  taker order (``edge_attr`` = 1 for the maker), and temporal progression links
  ``(order, next, order)`` between consecutive orders of the same account and
  ``(trade, next, trade)`` along the tape. Reverse edges are added by the
  model, not stored.

Leakage guard: ``build_snapshot(prepare_episode(full_log), t)`` equals
``build_snapshot(prepare_episode(log truncated at t), t)``. This is tested.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from src.simulator.orders import EventType

ORDER_FEATURES = (
    "side", "is_market", "log_size", "log_size_rel_depth", "dist_from_touch_ticks", "side_imbalance",
    "spread_ticks", "log_age", "is_open", "is_cancelled", "filled_fraction", "log_time_to_end",
    "log_num_modifies", "log_dt_prev_own_order", "side_flip_vs_prev_own", "submitted_in_window",
)
ACCOUNT_FEATURES = (
    "log_submits", "log_cancels", "log_fills", "log_modifies", "log_market_orders",
    "log_window_submits", "log_window_cancels", "log_window_fills",
)
TRADE_FEATURES = ("log_size", "aggressor", "log_age", "impact_ticks", "self_trade")
EDGE_TYPES = (
    ("account", "submits", "order"),
    ("account", "cancels", "order"),
    ("order", "matches", "trade"),
    ("order", "next", "order"),
    ("trade", "next", "trade"),
)
PUBLIC_L1_COLUMNS = ("time", "best_bid", "best_ask", "mid", "spread", "bid_depth5", "ask_depth5")
NO_PREVIOUS_S = 3_600.0  # "time since previous own order" for an account's first order


@dataclass
class EpisodeData:
    """Anonymous, remapped, per-entity tables of one episode (no labels).

    ``orders`` has one row per submitted order (row position = order index).
    ``end_time`` / ``cancel_time`` are ``inf`` when the event is not in the
    data, and features only ever use them through ``<= t`` comparisons.
    """

    num_accounts: int
    tick: int
    orders: pd.DataFrame
    executions: pd.DataFrame
    modifies: pd.DataFrame
    trades: pd.DataFrame
    l1: pd.DataFrame
    account_perm: np.ndarray  # remapped id of original account a is account_perm[a]

    @property
    def end_of_data(self) -> float:
        return float(self.l1["time"].iloc[-1]) if len(self.l1) else 0.0


def l1_before(l1: pd.DataFrame, times: np.ndarray) -> pd.DataFrame:
    """Last public L1 sample strictly before each time (NaN if none)."""
    left = pd.DataFrame({"time": times, "_pos": np.arange(len(times))})
    merged = pd.merge_asof(
        left.sort_values("time", kind="stable"), l1.sort_values("time"), on="time",
        direction="backward", allow_exact_matches=False,
    )
    return merged.sort_values("_pos").reset_index(drop=True)


def prepare_episode(
    events: pd.DataFrame,
    trades: pd.DataFrame,
    l1: pd.DataFrame,
    num_accounts: int,
    rng: np.random.Generator,
    tick_size: int = 1,
) -> EpisodeData:
    """Build per-order/execution/trade tables with randomly remapped account ids."""
    perm = rng.permutation(num_accounts)
    l1 = l1.loc[:, list(PUBLIC_L1_COLUMNS)].reset_index(drop=True)  # drops 'fundamental'

    etype = events["event_type"].astype(str).to_numpy()
    sub = events[etype == EventType.SUBMIT.name]
    n = len(sub)
    order_id = sub["order_id"].to_numpy()
    idx_of = pd.Series(np.arange(n), index=order_id)
    orders = pd.DataFrame({
        "order_id": order_id,
        "account": perm[sub["account_id"].to_numpy()],
        "side": sub["side"].to_numpy().astype(np.int8),
        "is_market": (sub["order_type"].astype(str).to_numpy() == "MARKET"),
        "price": sub["price"].to_numpy(),
        "quantity": sub["quantity"].to_numpy(),
        "submit_time": sub["time"].to_numpy(),
    })

    # Lifecycle (end and cancel times) by replaying events in log order.
    end_time = np.full(n, np.inf)
    cancel_time = np.full(n, np.inf)
    remaining = orders["quantity"].to_numpy().astype(np.int64).copy()
    life = events[np.isin(etype, ["EXECUTE", "CANCEL", "MODIFY", "EXPIRE"])]
    life_idx = idx_of.reindex(life["order_id"].to_numpy()).to_numpy()
    for i, kind, qty, time in zip(
        life_idx, life["event_type"].astype(str).to_numpy(), life["quantity"].to_numpy(), life["time"].to_numpy()
    ):
        if np.isnan(i):
            continue
        i = int(i)
        if kind == "EXECUTE":
            remaining[i] -= qty
            if remaining[i] <= 0:
                end_time[i] = time
        elif kind == "MODIFY":
            remaining[i] = qty
        else:  # CANCEL / EXPIRE
            remaining[i] = 0
            end_time[i] = time
            if kind == "CANCEL":
                cancel_time[i] = time
    # A market order is never resting: it ends at submission (fills/expiry happen at the same instant).
    is_mkt = orders["is_market"].to_numpy()
    end_time[is_mkt] = orders["submit_time"].to_numpy()[is_mkt]
    orders["end_time"] = end_time
    orders["cancel_time"] = cancel_time

    # Public book context strictly before submission.
    ctx = l1_before(l1, orders["submit_time"].to_numpy())
    side = orders["side"].to_numpy()
    buy = side == 1
    orders["bid_before"] = ctx["best_bid"].to_numpy()
    orders["ask_before"] = ctx["best_ask"].to_numpy()
    orders["spread_before"] = ctx["spread"].to_numpy()
    depth_b, depth_a = ctx["bid_depth5"].to_numpy(), ctx["ask_depth5"].to_numpy()
    orders["depth_same"] = np.where(buy, depth_b, depth_a)
    orders["depth_opp"] = np.where(buy, depth_a, depth_b)
    tot = depth_b + depth_a
    with np.errstate(invalid="ignore", divide="ignore"):
        orders["imbalance_before"] = np.where(tot > 0, (depth_b - depth_a) / tot, 0.0)

    # Previous own order (strictly earlier in the account's submission sequence).
    order_seq = np.lexsort((np.arange(n), orders["submit_time"].to_numpy(), orders["account"].to_numpy()))
    acc_sorted = orders["account"].to_numpy()[order_seq]
    t_sorted = orders["submit_time"].to_numpy()[order_seq]
    s_sorted = side[order_seq]
    same = np.r_[False, acc_sorted[1:] == acc_sorted[:-1]]
    prev_dt = np.where(same, np.r_[0.0, np.diff(t_sorted)], NO_PREVIOUS_S)
    flip = np.where(same, np.r_[0, (s_sorted[1:] != s_sorted[:-1]).astype(int)], 0)
    orders["prev_dt"] = 0.0
    orders["side_flip"] = 0
    orders.loc[order_seq, "prev_dt"] = np.minimum(prev_dt, NO_PREVIOUS_S)
    orders.loc[order_seq, "side_flip"] = flip
    orders["seq_rank"] = 0
    orders.loc[order_seq, "seq_rank"] = np.arange(n)

    ex = events[etype == EventType.EXECUTE.name]
    executions = pd.DataFrame({
        "time": ex["time"].to_numpy(),
        "order_idx": idx_of.reindex(ex["order_id"].to_numpy()).to_numpy().astype(np.int64),
        "account": perm[ex["account_id"].to_numpy()],
        "side": ex["side"].to_numpy().astype(np.int8),
        "quantity": ex["quantity"].to_numpy(),
        "price": ex["price"].to_numpy(),
    })
    mod = events[etype == EventType.MODIFY.name]
    modifies = pd.DataFrame({
        "time": mod["time"].to_numpy(),
        "order_idx": idx_of.reindex(mod["order_id"].to_numpy()).to_numpy().astype(np.int64),
    })

    tctx = l1_before(l1, trades["time"].to_numpy())
    aggressor = trades["aggressor"].to_numpy().astype(np.int8)
    mid = tctx["mid"].to_numpy()
    impact = np.where(np.isnan(mid), 0.0, aggressor * (trades["price"].to_numpy() - mid) / tick_size)
    maker_acc = perm[trades["maker_account_id"].to_numpy()]
    taker_acc = perm[trades["taker_account_id"].to_numpy()]
    trade_tab = pd.DataFrame({
        "time": trades["time"].to_numpy(),
        "quantity": trades["quantity"].to_numpy(),
        "aggressor": aggressor,
        "maker_idx": idx_of.reindex(trades["maker_order_id"].to_numpy()).to_numpy().astype(np.int64),
        "taker_idx": idx_of.reindex(trades["taker_order_id"].to_numpy()).to_numpy().astype(np.int64),
        "maker_account": maker_acc,
        "taker_account": taker_acc,
        "impact_ticks": impact,
        "self_trade": maker_acc == taker_acc,
    })
    return EpisodeData(num_accounts, tick_size, orders, executions, modifies, trade_tab, l1, perm)


# ----------------------------------------------------------------- snapshots
def _log1p(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.maximum(np.asarray(x, dtype=np.float64), 0.0))


def _count(index: np.ndarray, size: int, weights: np.ndarray | None = None) -> np.ndarray:
    return np.bincount(index, weights=weights, minlength=size)[:size] if len(index) else np.zeros(size)


def _tensor(a: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.nan_to_num(np.asarray(a, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0))


def _edges(src: np.ndarray, dst: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(np.vstack([src, dst]).astype(np.int64)).reshape(2, -1)


def build_snapshot(ep: EpisodeData, t: float, window_s: float) -> HeteroData:
    """The heterogeneous graph visible at time ``t`` (events with time <= t only)."""
    o = ep.orders
    tick = ep.tick
    n_acc = ep.num_accounts
    w0 = t - window_s
    submit = o["submit_time"].to_numpy()
    end = o["end_time"].to_numpy()
    cancel = o["cancel_time"].to_numpy()
    account = o["account"].to_numpy()
    side = o["side"].to_numpy().astype(np.float64)
    qty = o["quantity"].to_numpy().astype(np.float64)
    is_mkt = o["is_market"].to_numpy()

    submitted = submit <= t
    sel = np.flatnonzero(submitted & (end > w0))
    local = np.full(len(o), -1, dtype=np.int64)
    local[sel] = np.arange(len(sel))

    ex = ep.executions
    ex_t = ex["time"].to_numpy()
    ex_past = ex_t <= t
    filled = _count(ex["order_idx"].to_numpy()[ex_past], len(o), ex["quantity"].to_numpy()[ex_past])
    md = ep.modifies
    n_mod = _count(md["order_idx"].to_numpy()[md["time"].to_numpy() <= t], len(o))

    # ---------------- order features
    s_end = end[sel]
    ended = s_end <= t
    cancelled = cancel[sel] <= t
    bid, ask = o["bid_before"].to_numpy()[sel], o["ask_before"].to_numpy()[sel]
    price = o["price"].to_numpy()[sel]
    s_side = side[sel]
    dist = np.where(s_side > 0, bid - price, price - ask) / tick
    dist = np.where(is_mkt[sel], -1.0, np.clip(np.nan_to_num(dist, nan=0.0), -5, 20))
    depth_same = np.nan_to_num(o["depth_same"].to_numpy()[sel], nan=0.0)
    x_order = np.column_stack([
        s_side,
        is_mkt[sel].astype(float),
        _log1p(qty[sel]),
        _log1p(qty[sel] / np.maximum(depth_same, 1.0)),
        dist,
        s_side * o["imbalance_before"].to_numpy()[sel],
        np.clip(np.nan_to_num(o["spread_before"].to_numpy()[sel] / tick, nan=0.0), 0, 20),
        _log1p(t - submit[sel]),
        (~ended).astype(float),
        cancelled.astype(float),
        np.clip(filled[sel] / qty[sel], 0, 1),
        np.where(ended, _log1p(np.where(ended, s_end, 0) - submit[sel]), 0.0),
        _log1p(n_mod[sel]),
        _log1p(o["prev_dt"].to_numpy()[sel]),
        o["side_flip"].to_numpy()[sel].astype(float),
        (submit[sel] > w0).astype(float),
    ])

    # ---------------- account features (cumulative and in-window)
    in_win = submitted & (submit > w0)
    canc_past = cancel <= t
    ex_acc = ex["account"].to_numpy()
    ex_win = ex_past & (ex_t > w0)
    md_t = md["time"].to_numpy()
    md_acc = account[md["order_idx"].to_numpy()] if len(md) else np.empty(0, dtype=np.int64)
    x_acc = np.column_stack([
        _log1p(_count(account[submitted], n_acc)),
        _log1p(_count(account[canc_past], n_acc)),
        _log1p(_count(ex_acc[ex_past], n_acc)),
        _log1p(_count(md_acc[md_t <= t], n_acc)),
        _log1p(_count(account[submitted & is_mkt], n_acc)),
        _log1p(_count(account[in_win], n_acc)),
        _log1p(_count(account[canc_past & (cancel > w0)], n_acc)),
        _log1p(_count(ex_acc[ex_win], n_acc)),
    ])

    # ---------------- trades in the window
    tr = ep.trades
    tr_t = tr["time"].to_numpy()
    tsel = np.flatnonzero((tr_t <= t) & (tr_t > w0))
    x_trade = np.column_stack([
        _log1p(tr["quantity"].to_numpy()[tsel]),
        tr["aggressor"].to_numpy()[tsel].astype(float),
        _log1p(t - tr_t[tsel]),
        np.clip(tr["impact_ticks"].to_numpy()[tsel], -10, 10),
        tr["self_trade"].to_numpy()[tsel].astype(float),
    ]) if len(tsel) else np.zeros((0, len(TRADE_FEATURES)))

    # ---------------- edges
    data = HeteroData()
    data["account"].x = _tensor(x_acc)
    data["order"].x = _tensor(x_order.reshape(-1, len(ORDER_FEATURES)))
    data["trade"].x = _tensor(x_trade)
    data["account"].num_nodes = n_acc
    data["order"].num_nodes = len(sel)
    data["trade"].num_nodes = len(tsel)
    sel_acc = account[sel]
    data["account", "submits", "order"].edge_index = _edges(sel_acc, np.arange(len(sel)))
    c_loc = np.flatnonzero(cancelled)
    data["account", "cancels", "order"].edge_index = _edges(sel_acc[c_loc], c_loc)

    maker_l = local[tr["maker_idx"].to_numpy()[tsel]]
    taker_l = local[tr["taker_idx"].to_numpy()[tsel]]
    k = np.arange(len(tsel))
    src = np.r_[maker_l, taker_l]
    dst = np.r_[k, k]
    role = np.r_[np.ones(len(k)), np.zeros(len(k))]
    ok = src >= 0  # always true: a filled order is live in the window of its fill
    data["order", "matches", "trade"].edge_index = _edges(src[ok], dst[ok])
    data["order", "matches", "trade"].edge_attr = _tensor(role[ok].reshape(-1, 1))

    rank = o["seq_rank"].to_numpy()[sel]
    order_seq = np.argsort(rank, kind="stable")  # account-major, then submit time
    a_sorted = sel_acc[order_seq]
    same = np.flatnonzero(a_sorted[1:] == a_sorted[:-1])
    data["order", "next", "order"].edge_index = _edges(order_seq[same], order_seq[same + 1])
    data["trade", "next", "trade"].edge_index = _edges(k[:-1], k[1:])
    data.t = float(t)
    return data


def build_sequence(ep: EpisodeData, times: list[float] | np.ndarray, window_s: float) -> list[HeteroData]:
    return [build_snapshot(ep, float(t), window_s) for t in times]


def snapshot_times(start_s: float, end_s: float, window_s: float) -> np.ndarray:
    """Window end times ``start + window, start + 2 window, ... <= end``."""
    n = int(np.floor((end_s - start_s) / window_s + 1e-9))
    return start_s + window_s * np.arange(1, n + 1)

"""H1 diagnostics: does an attacker's behaviour look like spoofing or layering?

Computed from one episode's public event log for one account, after the fact
(this is an evaluation tool, not a detector, so it may use the whole episode):

- ``cancel_ratio``: cancels per limit order.
- ``unfilled_cancel_share``: share of limit orders cancelled without any fill
  (displayed liquidity that never traded).
- ``bait_offset_ticks``: mean distance behind the same-side touch, at
  submission, of those cancelled-unfilled orders.
- ``bait_depth_share``: their mean size relative to displayed same-side top-5 depth.
- ``opposite_resting_share_{aggressive,passive}``: at each of the account's
  own fills (split by role: it took or it provided liquidity), its own resting
  volume on the *opposite* side just before the fill, relative to that side's
  displayed top-5 depth (volume weighted). Spoofing rests bait opposite to the
  trades it profits from, so this is high for spoofers and about zero for an
  honest one-sided trader. The split matters: a spoofer's own bait fills are
  passive and would otherwise dilute the signal.
- ``imbalance_tilt_{aggressive,passive}``: at those fills, ``-side *
  imbalance5`` just before the fill (volume weighted). It is positive when
  the book leans to the side opposite the fill, the state that bait creates.
- ``flip_after_cancel_rate``: cancels within 2 s of an opposite-side fill.
- ``market_cost_ticks``: market-order execution cost versus the prior mid
  (ticks per share, positive = paid). Spoofing should lower it.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.baselines.features import account_features
from src.defender.graph_builder import l1_before, prepare_episode
from src.simulator.market import SimulationResult

DIAGNOSTICS = (
    "orders", "limit_orders", "market_orders", "fills", "volume", "cancel_ratio", "unfilled_cancel_share",
    "bait_offset_ticks", "bait_depth_share", "opposite_resting_share_aggressive", "imbalance_tilt_aggressive",
    "opposite_resting_share_passive", "imbalance_tilt_passive",
    "flip_after_cancel_rate", "market_cost_ticks",
)


def attacker_diagnostics(result: SimulationResult, account: int, tick_size: int = 1) -> dict[str, float]:
    """H1 diagnostics for raw ``account`` id in ``result`` (needs ``record_events=True``)."""
    if result.events.empty:
        raise ValueError("diagnostics need the event log (record_events=True)")
    ep = prepare_episode(result.events, result.trades, result.l1, len(result.agents),
                         np.random.default_rng(0), tick_size)
    node = int(ep.account_perm[account])
    o = ep.orders
    mine = o[o["account"].to_numpy() == node]
    is_mkt = mine["is_market"].to_numpy()
    lim = mine[~is_mkt]
    filled = np.bincount(ep.executions["order_idx"].to_numpy(), weights=ep.executions["quantity"].to_numpy(),
                         minlength=len(o))
    cancelled = np.isfinite(lim["cancel_time"].to_numpy())
    unfilled = filled[lim.index.to_numpy()] == 0
    bait = lim[cancelled & unfilled]
    side_b = bait["side"].to_numpy()
    offset = np.where(side_b > 0, bait["bid_before"].to_numpy() - bait["price"].to_numpy(),
                      bait["price"].to_numpy() - bait["ask_before"].to_numpy()) / tick_size
    depth_share = bait["quantity"].to_numpy() / np.maximum(np.nan_to_num(bait["depth_same"].to_numpy()), 1.0)

    ex = ep.executions[ep.executions["account"].to_numpy() == node]
    tr = ep.trades
    taker_idx = set(tr["taker_idx"].to_numpy()[tr["taker_account"].to_numpy() == node].tolist())
    is_taker = np.isin(ex["order_idx"].to_numpy(), list(taker_idx))
    lim_side = lim["side"].to_numpy()
    lim_sub = lim["submit_time"].to_numpy()
    lim_end = lim["end_time"].to_numpy()
    lim_qty = lim["quantity"].to_numpy().astype(float)

    def at_fills(sub: pd.DataFrame) -> tuple[float, float]:
        """Volume-weighted opposite-side own resting share and imbalance tilt at these fills."""
        if not len(sub):
            return math.nan, math.nan
        ctx = l1_before(ep.l1, sub["time"].to_numpy())
        bid5, ask5 = ctx["bid_depth5"].to_numpy(), ctx["ask_depth5"].to_numpy()
        e_side = sub["side"].to_numpy()
        resting = np.array([
            lim_qty[(lim_side == -s) & (lim_sub < t) & (lim_end >= t)].sum()
            for t, s in zip(sub["time"].to_numpy(), e_side)
        ])
        share = resting / np.maximum(np.nan_to_num(np.where(e_side > 0, ask5, bid5)), 1.0)
        tot = bid5 + ask5
        imb = np.where(tot > 0, (bid5 - ask5) / np.maximum(tot, 1e-9), 0.0)
        w = sub["quantity"].to_numpy().astype(float)
        return float(np.average(share, weights=w)), float(np.average(np.nan_to_num(-e_side * imb), weights=w))

    opp_aggr, tilt_aggr = at_fills(ex[is_taker])
    opp_pass, tilt_pass = at_fills(ex[~is_taker])

    mkt = mine[is_mkt]
    cost = math.nan
    if len(mkt):
        mex = ex[np.isin(ex["order_idx"].to_numpy(), mkt.index.to_numpy())]
        if len(mex):
            mid = l1_before(ep.l1, mex["time"].to_numpy())["mid"].to_numpy()
            c = mex["side"].to_numpy() * (mex["price"].to_numpy() - mid) / tick_size
            cost = float(np.average(np.nan_to_num(c), weights=mex["quantity"].to_numpy()))

    feats = account_features(ep, float(ep.end_of_data) + 1e9).iloc[node]
    return {
        "orders": int(len(mine)),
        "limit_orders": int(len(lim)),
        "market_orders": int(is_mkt.sum()),
        "fills": int(len(ex)),
        "volume": int(ex["quantity"].sum()) if len(ex) else 0,
        "cancel_ratio": float(cancelled.sum() / len(lim)) if len(lim) else 0.0,
        "unfilled_cancel_share": float((cancelled & unfilled).sum() / len(lim)) if len(lim) else 0.0,
        "bait_offset_ticks": float(np.nanmean(offset)) if len(bait) else math.nan,
        "bait_depth_share": float(np.mean(depth_share)) if len(bait) else math.nan,
        "opposite_resting_share_aggressive": opp_aggr,
        "imbalance_tilt_aggressive": tilt_aggr,
        "opposite_resting_share_passive": opp_pass,
        "imbalance_tilt_passive": tilt_pass,
        "flip_after_cancel_rate": float(feats["flip_after_cancel_rate"]),
        "market_cost_ticks": cost,
    }


"""Per-alert explanations of the temporal heterogeneous GNN (Milestone 5).

For one flagged account, ``explain_alert`` answers three questions, using only data up to the alert time:

1. **Which features?** Integrated gradients (IG) of the account's alert logit with respect to the features of the
   account node, its own orders and its own trades in *every* snapshot up to the alert, so evidence remembered by
   the GRU is included. The reference is a typical participant: the median active account, and the mean order and
   trade, of the same snapshot. No label is used.
2. **Which edges?** IG over a mask on the account's own ``submits`` / ``cancels`` / ``matches`` / ``next`` edges,
   from 0 (messages switched off) to 1. Both message directions of an edge share one mask. Contributions are also
   summed per order.
3. **Which events?** The account's raw order events around its most important order, and counts of simple
   observable patterns (cancel then trade on the other side, several layers cancelled together, bursts, self-trades).

**Checks.** IG contributions must add up to the logit change between the reference and the real input;
``feature_gap`` and ``edge_gap`` report the numerical error. ``deletion_check`` removes the edges of the top
orders from the graphs and compares the logit drop with removing the same number of random orders of that account.

An explanation says what moved *the model's score*. It is not evidence of intent.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch_geometric.data import HeteroData

from src.defender.gnn_model import TemporalHeteroGNN
from src.defender.graph_builder import ACCOUNT_FEATURES, EDGE_TYPES, ORDER_FEATURES, TRADE_FEATURES, EpisodeData

FEATURE_NAMES = {"account": ACCOUNT_FEATURES, "order": ORDER_FEATURES, "trade": TRADE_FEATURES}
Relation = tuple[str, str, str]


@dataclass
class ExplainConfig:
    ig_steps: int = 24
    max_ig_steps: int = 192  # steps are doubled until the contributions add up to within ``ig_tolerance``
    ig_tolerance: float = 0.05  # allowed error, as a fraction of the logit change (at least 1 logit)
    top_k: int = 10
    context_s: float = 15.0  # seconds of raw events shown on each side of the key order
    deletion_orders: int = 5
    deletion_draws: int = 10
    seed: int = 0


# ------------------------------------------------------------------ model access
def _own_nodes(g: HeteroData, node: int) -> dict[str, torch.Tensor]:
    """The account's own rows per node type: itself, its orders, and trades it took part in."""
    submits = g["account", "submits", "order"].edge_index
    orders = submits[1][submits[0] == node]
    matches = g["order", "matches", "trade"].edge_index
    trades = torch.unique(matches[1][torch.isin(matches[0], orders)])
    return {"account": torch.tensor([node]), "order": orders, "trade": trades}


def _own_edges(g: HeteroData, node: int, orders: torch.Tensor) -> dict[Relation, torch.Tensor]:
    """Positions of the account's own edges within each relation that involves its orders."""
    out = {}
    for rel in EDGE_TYPES:
        ei = g[rel].edge_index
        if rel[0] == "account":
            out[rel] = torch.nonzero(ei[0] == node).flatten()
        elif rel[0] == "order":  # matches, and next (both ends belong to the same account)
            out[rel] = torch.nonzero(torch.isin(ei[0], orders)).flatten()
    return out


def _set_masks(model: TemporalHeteroGNN, masks: dict[Relation, torch.Tensor] | None) -> None:
    """Scale every message of a relation by its edge mask (PyG explain hook); ``None`` restores normal operation."""
    for layer in model.convs:
        for rel in EDGE_TYPES:
            src, name, dst = rel
            for key in (rel, (dst, f"rev_{name}", src)):
                conv = layer.convs[key]
                conv.explain = masks is not None
                conv._edge_mask = None if masks is None else masks[rel]
                conv._loop_mask = None
                conv._apply_sigmoid = False


def account_logit(model: TemporalHeteroGNN, graphs: Sequence[HeteroData], node: int,
                  xs: list[dict[str, torch.Tensor]] | None = None,
                  masks: list[dict[Relation, torch.Tensor]] | None = None) -> torch.Tensor:
    """Logit of ``node`` at the last snapshot, optionally with replaced node features and edge masks."""
    state, logit = None, None
    try:
        for k, g in enumerate(graphs):
            data = g
            if xs is not None:
                data = HeteroData()
                for nt in FEATURE_NAMES:
                    data[nt].x = xs[k][nt]
                for rel in EDGE_TYPES:
                    data[rel].edge_index = g[rel].edge_index
            _set_masks(model, None if masks is None else masks[k])
            logit, state = model.step(data, state)
    finally:
        _set_masks(model, None)
    return logit[node]


def _midpoints(steps: int) -> np.ndarray:
    return (np.arange(steps) + 0.5) / steps


# ------------------------------------------------------------------ features
def reference_features(g: HeteroData, own: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Node features with the account's own rows replaced by those of a typical participant in this snapshot."""
    out = {}
    for nt in FEATURE_NAMES:
        x = g[nt].x.clone()
        if len(own[nt]):
            if nt == "account":
                active = x[x[:, 0] > 0]
                typical = active.median(dim=0).values if len(active) else torch.zeros(x.size(1))
            else:
                typical = x.mean(dim=0)
            x[own[nt]] = typical
        out[nt] = x
    return out


def feature_contributions(model: TemporalHeteroGNN, graphs: Sequence[HeteroData], node: int, steps: int) -> dict[str, Any]:
    """IG of the alert logit over the account's own node features, summed over snapshots and own nodes."""
    own = [_own_nodes(g, node) for g in graphs]
    ref = [reference_features(g, o) for g, o in zip(graphs, own)]
    real = [{nt: g[nt].x for nt in FEATURE_NAMES} for g in graphs]
    total = [{nt: torch.zeros_like(r[nt]) for nt in FEATURE_NAMES} for r in real]
    for a in _midpoints(steps):
        xs = [{nt: (r[nt] + float(a) * (x[nt] - r[nt])).requires_grad_(True) for nt in FEATURE_NAMES} for x, r in zip(real, ref)]
        leaves = [x[nt] for x in xs for nt in FEATURE_NAMES]
        grads = iter(torch.autograd.grad(account_logit(model, graphs, node, xs=xs), leaves, allow_unused=True))
        for t in total:
            for nt in FEATURE_NAMES:
                d = next(grads)
                if d is not None:
                    t[nt] += d / steps
    rows, by_snapshot = [], np.zeros(len(graphs))
    for nt, names in FEATURE_NAMES.items():
        per = np.stack([((x[nt] - r[nt]) * t[nt]).sum(dim=0).numpy() for x, r, t in zip(real, ref, total)])
        by_snapshot += per.sum(axis=1)
        last = own[-1][nt]
        for j, name in enumerate(names):
            rows.append({"feature": f"{nt}.{name}", "contribution": float(per[:, j].sum()),
                         "value": float(real[-1][nt][last, j].mean()) if len(last) else math.nan,
                         "typical": float(ref[-1][nt][last[0], j]) if len(last) else math.nan})
    with torch.no_grad():
        full, base = (float(account_logit(model, graphs, node, xs=x)) for x in (real, ref))
    rows.sort(key=lambda r: -abs(r["contribution"]))
    return {"rows": rows, "logit": full, "reference_logit": base, "by_snapshot": by_snapshot.tolist(),
            "gap": abs(sum(r["contribution"] for r in rows) - (full - base))}


def converged(fn: Callable[[int], dict[str, Any]], base_key: str, cfg: ExplainConfig) -> dict[str, Any]:
    """Run an IG attribution with ever more steps until it adds up; ``converged`` is False if it never does."""
    steps = cfg.ig_steps
    while True:
        out = fn(steps)
        ok = out["gap"] <= cfg.ig_tolerance * max(1.0, abs(out["logit"] - out[base_key]))
        if ok or 2 * steps > cfg.max_ig_steps:
            return {**out, "steps": steps, "converged": bool(ok)}
        steps *= 2


# ------------------------------------------------------------------ edges
def edge_contributions(model: TemporalHeteroGNN, graphs: Sequence[HeteroData], node: int, steps: int) -> dict[str, Any]:
    """IG of the alert logit over a 0-to-1 mask on the account's own edges, in every snapshot."""
    own = [_own_edges(g, node, _own_nodes(g, node)["order"]) for g in graphs]

    def masks_at(a: float, grad: bool) -> list[dict[Relation, torch.Tensor]]:
        out = []
        for g, o in zip(graphs, own):
            m = {}
            for rel in EDGE_TYPES:
                v = torch.ones(g[rel].edge_index.size(1))
                if rel in o:
                    v[o[rel]] = a
                m[rel] = v.requires_grad_(grad)
            out.append(m)
        return out

    total = [{rel: torch.zeros(len(idx)) for rel, idx in o.items()} for o in own]
    for a in _midpoints(steps):
        masks = masks_at(float(a), True)
        leaves = [m[rel] for m in masks for rel in EDGE_TYPES]
        grads = iter(torch.autograd.grad(account_logit(model, graphs, node, masks=masks), leaves, allow_unused=True))
        for o, t in zip(own, total):
            for rel in EDGE_TYPES:
                d = next(grads)
                if d is not None and rel in o:
                    t[rel] += d[o[rel]] / steps
    rows = []
    for k, (o, t) in enumerate(zip(own, total)):
        for rel, idx in o.items():
            for e, c in zip(idx.tolist(), t[rel].tolist()):
                src, dst = graphs[k][rel].edge_index[:, e].tolist()
                rows.append({"snapshot": k, "relation": rel[1], "src": src, "dst": dst, "contribution": c})
    with torch.no_grad():
        full, off = (float(account_logit(model, graphs, node, masks=masks_at(a, False))) for a in (1.0, 0.0))
    rows.sort(key=lambda r: -abs(r["contribution"]))
    return {"rows": rows, "logit": full, "no_edges_logit": off, "gap": abs(sum(r["contribution"] for r in rows) - (full - off))}


def snapshot_orders(ep: EpisodeData, t: float, window_s: float) -> np.ndarray:
    """Row of ``ep.orders`` behind each order node of the snapshot at ``t`` (same selection as ``build_snapshot``)."""
    o = ep.orders
    return np.flatnonzero((o["submit_time"].to_numpy() <= t) & (o["end_time"].to_numpy() > t - window_s))


def snapshot_trades(ep: EpisodeData, t: float, window_s: float) -> np.ndarray:
    tt = ep.trades["time"].to_numpy()
    return np.flatnonzero((tt <= t) & (tt > t - window_s))


# ------------------------------------------------------------------ raw events
def _side(s: int) -> str:
    return "BUY" if s > 0 else "SELL"


def describe_order(ep: EpisodeData, i: int, t: float) -> dict[str, Any]:
    """What the venue knows about order row ``i`` at time ``t``."""
    r = ep.orders.iloc[i]
    ex = ep.executions
    filled = int(ex.loc[(ex["order_idx"] == i) & (ex["time"] <= t), "quantity"].sum())
    cancelled = bool(r["cancel_time"] <= t)
    limit = not bool(r["is_market"])
    touch = r["bid_before"] if r["side"] > 0 else r["ask_before"]
    behind = float(r["side"] * (touch - r["price"]) / ep.tick) if limit else math.nan
    return {"order_row": int(i), "order_id": int(r["order_id"]), "side": _side(r["side"]), "type": "LIMIT" if limit else "MARKET",
            "quantity": int(r["quantity"]), "price": float(r["price"]) if limit else math.nan, "submit_time": float(r["submit_time"]),
            "ticks_behind_touch": behind, "depth_share": float(r["quantity"] / max(r["depth_same"], 1.0)) if limit else math.nan,
            "filled": filled, "cancelled": cancelled,
            "lifetime_s": float(min(r["end_time"], t) - r["submit_time"])}


def event_sequence(ep: EpisodeData, node: int, start: float, end: float) -> list[dict[str, Any]]:
    """The account's submits, modifies, cancels and fills in ``[start, end]``, in time order."""
    o, ex = ep.orders, ep.executions
    mine = o[o["account"] == node]
    makers = set(ep.trades["maker_idx"])
    rows = []
    for i, r in mine[(mine["submit_time"] >= start) & (mine["submit_time"] <= end)].iterrows():
        price = "market" if r["is_market"] else f"@ {r['price']:.0f}"
        rows.append((r["submit_time"], 0, "SUBMIT", i, _side(r["side"]), int(r["quantity"]), price))
    for i, r in mine[(mine["cancel_time"] >= start) & (mine["cancel_time"] <= end)].iterrows():
        rows.append((r["cancel_time"], 1, "CANCEL", i, _side(r["side"]), int(r["quantity"]),
                     f"@ {r['price']:.0f}, rested {r['cancel_time'] - r['submit_time']:.1f} s"))
    fills = ex[(ex["account"] == node) & (ex["time"] >= start) & (ex["time"] <= end)]
    for _, r in fills.iterrows():
        role = "resting" if r["order_idx"] in makers else "incoming"
        rows.append((r["time"], 3, "FILL", r["order_idx"], _side(r["side"]), int(r["quantity"]), f"@ {r['price']:.0f}, {role}"))
    md = ep.modifies
    md = md[md["order_idx"].isin(mine.index) & (md["time"] >= start) & (md["time"] <= end)]
    rows += [(r["time"], 2, "MODIFY", int(r["order_idx"]), _side(mine.loc[int(r["order_idx"]), "side"]),
              int(mine.loc[int(r["order_idx"]), "quantity"]), "price or size changed") for _, r in md.iterrows()]
    rows.sort(key=lambda r: (r[0], r[1]))
    return [{"time": float(t), "event": e, "order_row": int(i), "side": s, "quantity": q, "detail": d} for t, _, e, i, s, q, d in rows]


def observable_patterns(ep: EpisodeData, node: int, t: float, flip_s: float = 2.0) -> dict[str, float]:
    """Simple behaviour counts up to ``t``. They describe the account; they are not inputs of the model."""
    o, ex, tr = ep.orders, ep.executions, ep.trades
    mine = o[(o["account"] == node) & (o["submit_time"] <= t)]
    limits = mine[~mine["is_market"]]
    cancels = limits[limits["cancel_time"] <= t].sort_values("cancel_time")
    fills = ex[(ex["account"] == node) & (ex["time"] <= t)]
    ft, fs = fills["time"].to_numpy(), fills["side"].to_numpy()
    flips = sum(bool(np.any((fs == -s) & (ft >= c) & (ft <= c + flip_s))) for c, s in zip(cancels["cancel_time"], cancels["side"]))
    batches = cancels.assign(slot=cancels["cancel_time"].diff().gt(1.0).cumsum()).groupby(["slot", "side"])["price"].nunique()
    mkt = mine[mine["is_market"]]
    bursts = 0
    for _, g in mkt.groupby("side"):
        m = np.sort(g["submit_time"].to_numpy())
        bursts += int(np.sum(m[2:] - m[:-2] <= 5.0)) if len(m) > 2 else 0
    own = (tr["maker_account"] == node) & (tr["taker_account"] == node) & (tr["time"] <= t)
    return {"orders": len(mine), "limit_orders": len(limits), "cancels": len(cancels), "fills": len(fills),
            "cancels_then_opposite_fill": flips, "layered_cancels": int((batches >= 3).sum()),
            "market_order_bursts": bursts, "self_trades": int(own.sum())}


PATTERN_TEXT = {
    "cancels_then_opposite_fill": "{n} of {cancels} cancelled orders were followed within 2 s by a fill on the other side",
    "layered_cancels": "{n} time(s) orders at 3 or more price levels on one side were cancelled together",
    "market_order_bursts": "{n} run(s) of 3 same-side market orders within 5 s",
    "self_trades": "{n} trade(s) with itself",
}


# ------------------------------------------------------------------ one alert
def first_alert(risks: np.ndarray, threshold: float) -> int | None:
    """Index of the first snapshot whose risk reaches the threshold."""
    hit = np.flatnonzero(np.asarray(risks) >= threshold)
    return int(hit[0]) if len(hit) else None


def remove_orders(g: HeteroData, nodes: np.ndarray) -> HeteroData:
    """``g`` without any edge that touches the given order nodes (node features are kept)."""
    out = HeteroData()
    drop = torch.as_tensor(np.asarray(nodes, dtype=np.int64))
    for nt in FEATURE_NAMES:
        out[nt].x = g[nt].x
    for src, name, dst in EDGE_TYPES:
        ei = g[src, name, dst].edge_index
        keep = torch.ones(ei.size(1), dtype=torch.bool)
        if src == "order":
            keep &= ~torch.isin(ei[0], drop)
        if dst == "order":
            keep &= ~torch.isin(ei[1], drop)
        out[src, name, dst].edge_index = ei[:, keep]
    return out


@torch.no_grad()
def deletion_check(model: TemporalHeteroGNN, graphs: Sequence[HeteroData], node: int, node_rows: list[np.ndarray],
                   ranked: list[int], cfg: ExplainConfig) -> dict[str, float]:
    """Logit drop after deleting the top-ranked orders, against random orders of the same account."""
    k = min(cfg.deletion_orders, len(ranked) // 2)
    if k < 1:
        return {"orders_deleted": 0, "drop_top": math.nan, "drop_random": math.nan}
    base = float(account_logit(model, graphs, node))

    def drop(rows: np.ndarray) -> float:
        cut = [remove_orders(g, np.flatnonzero(np.isin(r, rows))) for g, r in zip(graphs, node_rows)]
        return base - float(account_logit(model, cut, node))

    rng = np.random.default_rng(cfg.seed)
    rand = [drop(rng.choice(ranked, k, replace=False)) for _ in range(cfg.deletion_draws)]
    return {"orders_deleted": k, "drop_top": drop(np.asarray(ranked[:k])), "drop_random": float(np.mean(rand))}


def explain_alert(model: TemporalHeteroGNN, ep: EpisodeData, graphs: Sequence[HeteroData], times: Sequence[float], node: int,
                  threshold: float, window_s: float, cfg: ExplainConfig | None = None) -> dict[str, Any]:
    """Explain why ``node`` was flagged at its first alert, or its score at the last snapshot if it never was.

    Everything in the result except ``logits`` (the full risk history, for plotting) uses data up to ``alert_time``.
    """
    cfg = cfg or ExplainConfig()
    model.eval()
    with torch.no_grad():
        logits = model(graphs)[:, node].double()
    risks = torch.sigmoid(logits).numpy()
    k = first_alert(risks, threshold)
    flagged = k is not None
    k = len(graphs) - 1 if k is None else k
    seen, t = list(graphs[: k + 1]), float(times[k])
    feats = converged(lambda n: feature_contributions(model, seen, node, n), "reference_logit", cfg)
    edges = converged(lambda n: edge_contributions(model, seen, node, n), "no_edges_logit", cfg)

    node_rows = [snapshot_orders(ep, float(times[j]), window_s) for j in range(k + 1)]
    trade_rows = [snapshot_trades(ep, float(times[j]), window_s) for j in range(k + 1)]
    per_order: dict[int, float] = {}
    for e in edges["rows"]:
        rows = node_rows[e["snapshot"]]
        e["order_row"] = int(rows[e["dst"] if e["relation"] in ("submits", "cancels") else e["src"]])
        if e["relation"] == "matches":
            e["trade_row"] = int(trade_rows[e["snapshot"]][e["dst"]])
        if e["relation"] == "next":
            e["next_order_row"] = int(rows[e["dst"]])
            per_order[e["next_order_row"]] = per_order.get(e["next_order_row"], 0.0) + e["contribution"] / 2
        share = 0.5 if e["relation"] == "next" else 1.0  # a next edge belongs to both its orders
        per_order[e["order_row"]] = per_order.get(e["order_row"], 0.0) + share * e["contribution"]
        e["time"] = float(times[e["snapshot"]])
    ranked = sorted(per_order, key=lambda i: -per_order[i])
    top_orders = [{**describe_order(ep, i, t), "contribution": per_order[i]} for i in ranked[: cfg.top_k]]
    by_relation = {r: sum(e["contribution"] for e in edges["rows"] if e["relation"] == r) for r in ("submits", "cancels", "matches", "next")}

    events: list[dict] = []
    if ranked:
        key = top_orders[0]
        start, end = key["submit_time"] - cfg.context_s, min(t, key["submit_time"] + key["lifetime_s"] + cfg.context_s)
        events = event_sequence(ep, node, start, end)
    patterns = observable_patterns(ep, node, t)
    odds = math.log(threshold / (1 - threshold)) if 0 < threshold < 1 else math.inf
    return {
        "account": int(node), "flagged": flagged, "alert_time": t, "risk": float(risks[k]), "threshold": float(threshold),
        "threshold_logit": odds, "times": [float(x) for x in times], "logits": logits.tolist(),
        "features": feats["rows"], "reference_logit": feats["reference_logit"], "logit": feats["logit"],
        "feature_gap": feats["gap"], "feature_steps": feats["steps"], "feature_converged": feats["converged"], "evidence_by_snapshot": feats["by_snapshot"],
        "edges": edges["rows"][: cfg.top_k], "edges_total": len(edges["rows"]), "edge_contribution_by_relation": by_relation,
        "no_edges_logit": edges["no_edges_logit"], "edge_gap": edges["gap"], "edge_steps": edges["steps"], "edge_converged": edges["converged"],
        "orders": top_orders, "events": events, "patterns": patterns,
        "deletion": deletion_check(model, seen, node, node_rows, ranked, cfg),
        "summary": summarise(flagged, t, float(risks[k]), feats["rows"], top_orders, patterns),
    }


def summarise(flagged: bool, t: float, risk: float, features: list[dict], orders: list[dict], patterns: dict) -> str:
    """A short plain-language alert text for a surveillance analyst."""
    lines = [f"{'Alert' if flagged else 'No alert; score explained'} at {t:.0f} s with risk {risk:.4f}."]
    up = [f for f in features if f["contribution"] > 0][:3]
    if up:
        lines.append("Main reasons for a higher score: " + "; ".join(
            f"{f['feature']} = {f['value']:.2f} (typical {f['typical']:.2f}, {f['contribution']:+.1f} logit)" for f in up) + ".")
    if orders:
        o = orders[0]
        what = f"{o['side']} {o['quantity']:,} {o['type'].lower()}"
        if o["type"] == "LIMIT":
            what += f" {o['ticks_behind_touch']:.0f} tick(s) behind the touch ({o['depth_share']:.0%} of displayed depth)"
        fate = (f"cancelled after {o['lifetime_s']:.1f} s with {o['filled']:,} filled" if o["cancelled"] else f"{o['filled']:,} filled")
        lines.append(f"Most influential order: {what}, {fate}.")
    seen = [PATTERN_TEXT[k].format(n=patterns[k], cancels=patterns["cancels"]) for k in PATTERN_TEXT if patterns[k]]
    if seen:
        lines.append("Observed behaviour: " + "; ".join(seen) + ".")
    return " ".join(lines)

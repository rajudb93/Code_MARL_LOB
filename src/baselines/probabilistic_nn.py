"""Interpretable probabilistic neural baseline, inspired by Fabre & Challet (2025).

Fabre and Challet learn, with interpretable probabilistic neural networks, how
the state of the book shifts the distribution of the next price move, and use
it to ask when an order makes the book *spoofable*: when displayed volume
moves the predicted price a lot while being unlikely to execute. This baseline
follows that idea, simplified to the public data our recorder produces:

1. **Price-move model** ``P(mid down / flat / up over horizon_s | book)``
   from top-5 depth imbalance, log top-5 depth and spread.
2. **Execution model** ``P(limit order is ever filled | order, book)`` from
   distance to the touch, size relative to displayed depth, side-adjusted
   imbalance and spread.

Both are *neural additive models* (NAMs): the logit is a sum of one small
network per input feature, so each feature's effect is a plottable shape
function. Neither model sees manipulation labels; they are fitted to public
market outcomes (price moves, fills) of the training episodes.

**Order spoofability score.** For a limit order of side ``s`` and size ``q``
submitted at book state ``x``, let ``x'`` be the book with the order added to
its side's top-5 depth (if within ``in_book_ticks`` of the touch). With
``m(x) = P(up) - P(down)``, the order's induced move is
``delta = s * (m(x') - m(x))``, and its score is
``max(delta, 0) * (1 - P(fill))``: it pushes the predicted price towards its
own side but is unlikely to trade.

**Account score at t.** The sum of the scores of the account's orders that
were cancelled by t *and* followed (or preceded) within 2 s by the same
account's opposite-side execution, divided by (cancels by t + ``prior_count``).
Labels are used only to pick the alert threshold on validation data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.baselines.features import cancel_flip_flags
from src.defender.graph_builder import EpisodeData

PRICE_FEATURES = ("imbalance5", "log_depth5", "spread_ticks")
EXEC_FEATURES = ("dist_ticks", "log_size_rel_depth", "side_imbalance", "spread_ticks")


@dataclass
class PNNConfig:
    horizon_s: float = 5.0
    hidden: int = 16
    epochs: int = 8
    batch_size: int = 4_096
    lr: float = 3e-3
    max_orders_per_episode: int = 20_000
    in_book_ticks: int = 4
    prior_count: float = 3.0
    seed: int = 0


class NeuralAdditiveModel(nn.Module):
    """logits = bias + sum_j f_j(x_j), with one small MLP f_j per feature."""

    def __init__(self, num_features: int, num_outputs: int, hidden: int = 16) -> None:
        super().__init__()
        self.shapes = nn.ModuleList([
            nn.Sequential(nn.Linear(1, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                          nn.Linear(hidden, num_outputs))
            for _ in range(num_features)
        ])
        self.bias = nn.Parameter(torch.zeros(num_outputs))

    def contributions(self, x: torch.Tensor) -> torch.Tensor:
        """Per-feature logit contributions, shape (n, num_features, num_outputs)."""
        return torch.stack([f(x[:, j: j + 1]) for j, f in enumerate(self.shapes)], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bias + self.contributions(x).sum(dim=1)


def _book_features(bid_depth: np.ndarray, ask_depth: np.ndarray, spread_ticks: np.ndarray) -> np.ndarray:
    b = np.nan_to_num(bid_depth, nan=0.0)
    a = np.nan_to_num(ask_depth, nan=0.0)
    tot = b + a
    imb = np.where(tot > 0, (b - a) / np.maximum(tot, 1e-9), 0.0)
    return np.column_stack([imb, np.log1p(tot), np.clip(np.nan_to_num(spread_ticks, nan=0.0), 0, 20)])


def price_move_data(ep: EpisodeData, horizon_s: float) -> tuple[np.ndarray, np.ndarray]:
    """(X, y) with y in {0: down, 1: flat, 2: up} of the mid over ``horizon_s``."""
    l1 = ep.l1.dropna(subset=["mid"]).sort_values("time")
    fut = pd.merge_asof(
        pd.DataFrame({"time": l1["time"].to_numpy() + horizon_s}), l1[["time", "mid"]], on="time",
        direction="backward",
    )["mid"].to_numpy()
    keep = l1["time"].to_numpy() + horizon_s <= l1["time"].iloc[-1] if len(l1) else np.zeros(0, bool)
    X = _book_features(l1["bid_depth5"].to_numpy(), l1["ask_depth5"].to_numpy(),
                       l1["spread"].to_numpy() / ep.tick)
    y = np.sign(fut - l1["mid"].to_numpy()).astype(int) + 1
    return X[keep], y[keep]


def _order_exec_features(ep: EpisodeData, idx: np.ndarray) -> np.ndarray:
    o = ep.orders
    side = o["side"].to_numpy()[idx]
    price = o["price"].to_numpy()[idx]
    dist = np.where(side > 0, o["bid_before"].to_numpy()[idx] - price, price - o["ask_before"].to_numpy()[idx])
    dist = np.clip(np.nan_to_num(dist / ep.tick, nan=0.0), -5, 20)
    rel = np.log1p(o["quantity"].to_numpy()[idx] / np.maximum(np.nan_to_num(o["depth_same"].to_numpy()[idx]), 1.0))
    imb = side * np.nan_to_num(o["imbalance_before"].to_numpy()[idx])
    spread = np.clip(np.nan_to_num(o["spread_before"].to_numpy()[idx] / ep.tick, nan=0.0), 0, 20)
    return np.column_stack([dist, rel, imb, spread])


def execution_data(ep: EpisodeData, max_orders: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Limit orders of a *training* episode with their realised outcome (ever filled)."""
    o = ep.orders
    idx = np.flatnonzero(~o["is_market"].to_numpy())
    if len(idx) > max_orders:
        idx = np.sort(rng.choice(idx, max_orders, replace=False))
    filled = np.bincount(ep.executions["order_idx"].to_numpy(), minlength=len(o))[idx] > 0
    return _order_exec_features(ep, idx), filled.astype(int)


def _fit_nam(model: NeuralAdditiveModel, X: np.ndarray, y: np.ndarray, cfg: PNNConfig, binary: bool) -> None:
    gen = torch.Generator().manual_seed(cfg.seed)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32 if binary else torch.long)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.BCEWithLogitsLoss() if binary else nn.CrossEntropyLoss()
    model.train()
    for _ in range(cfg.epochs):
        perm = torch.randperm(len(Xt), generator=gen)
        for start in range(0, len(Xt), cfg.batch_size):
            b = perm[start: start + cfg.batch_size]
            out = model(Xt[b])
            loss = loss_fn(out.squeeze(-1), yt[b]) if binary else loss_fn(out, yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()


class SpoofabilityPNN:
    def __init__(self, cfg: PNNConfig | None = None) -> None:
        self.cfg = cfg or PNNConfig()
        torch.manual_seed(self.cfg.seed)
        self.price_model = NeuralAdditiveModel(len(PRICE_FEATURES), 3, self.cfg.hidden)
        self.exec_model = NeuralAdditiveModel(len(EXEC_FEATURES), 1, self.cfg.hidden)
        self.price_mean = np.zeros(len(PRICE_FEATURES))
        self.price_std = np.ones(len(PRICE_FEATURES))
        self.exec_mean = np.zeros(len(EXEC_FEATURES))
        self.exec_std = np.ones(len(EXEC_FEATURES))

    # ------------------------------------------------------------- training
    def fit(self, episodes: list[EpisodeData]) -> SpoofabilityPNN:
        rng = np.random.default_rng(self.cfg.seed)
        px, py, ex, ey = [], [], [], []
        for ep in episodes:
            X, y = price_move_data(ep, self.cfg.horizon_s)
            px.append(X), py.append(y)
            X, y = execution_data(ep, self.cfg.max_orders_per_episode, rng)
            ex.append(X), ey.append(y)
        self.fit_arrays(np.vstack(px), np.concatenate(py), np.vstack(ex), np.concatenate(ey))
        return self

    def fit_arrays(self, px: np.ndarray, py: np.ndarray, ex: np.ndarray, ey: np.ndarray) -> SpoofabilityPNN:
        self.price_mean, self.price_std = px.mean(0), px.std(0) + 1e-6
        self.exec_mean, self.exec_std = ex.mean(0), ex.std(0) + 1e-6
        _fit_nam(self.price_model, (px - self.price_mean) / self.price_std, py, self.cfg, binary=False)
        _fit_nam(self.exec_model, (ex - self.exec_mean) / self.exec_std, ey, self.cfg, binary=True)
        return self

    # ------------------------------------------------------------ inference
    @torch.no_grad()
    def expected_move(self, X: np.ndarray) -> np.ndarray:
        """P(up) - P(down) for raw book features X (``PRICE_FEATURES``)."""
        z = torch.as_tensor((X - self.price_mean) / self.price_std, dtype=torch.float32)
        p = torch.softmax(self.price_model(z), dim=-1).numpy()
        return p[:, 2] - p[:, 0]

    @torch.no_grad()
    def fill_probability(self, X: np.ndarray) -> np.ndarray:
        z = torch.as_tensor((X - self.exec_mean) / self.exec_std, dtype=torch.float32)
        return torch.sigmoid(self.exec_model(z).squeeze(-1)).numpy()

    def order_scores(self, ep: EpisodeData) -> np.ndarray:
        """Spoofability score of every order (0 for market orders). Uses only submit-time data."""
        o = ep.orders
        scores = np.zeros(len(o))
        idx = np.flatnonzero(~o["is_market"].to_numpy())
        if not len(idx):
            return scores
        side = o["side"].to_numpy()[idx]
        q = o["quantity"].to_numpy()[idx].astype(float)
        b = np.nan_to_num(np.where(side > 0, o["depth_same"].to_numpy()[idx], o["depth_opp"].to_numpy()[idx]))
        a = np.nan_to_num(np.where(side > 0, o["depth_opp"].to_numpy()[idx], o["depth_same"].to_numpy()[idx]))
        spread = o["spread_before"].to_numpy()[idx] / ep.tick
        x_exec = _order_exec_features(ep, idx)
        in_book = x_exec[:, 0] <= self.cfg.in_book_ticks
        b2 = b + np.where(in_book & (side > 0), q, 0.0)
        a2 = a + np.where(in_book & (side < 0), q, 0.0)
        delta = side * (self.expected_move(_book_features(b2, a2, spread)) - self.expected_move(_book_features(b, a, spread)))
        scores[idx] = np.maximum(delta, 0.0) * (1.0 - self.fill_probability(x_exec))
        return scores

    def account_scores(self, ep: EpisodeData, t: float, order_scores: np.ndarray) -> np.ndarray:
        flips = cancel_flip_flags(ep, t)
        n = ep.num_accounts
        if not len(flips):
            return np.zeros(n)
        acc = ep.orders["account"].to_numpy()[flips["order_idx"].to_numpy()]
        s = order_scores[flips["order_idx"].to_numpy()] * flips["flip"].to_numpy()
        return np.bincount(acc, weights=s, minlength=n) / (np.bincount(acc, minlength=n) + self.cfg.prior_count)

    # --------------------------------------------------------- interpretation
    @torch.no_grad()
    def shape_functions(self, num_points: int = 100) -> dict[str, pd.DataFrame]:
        """Each feature's contribution over its observed (standardised +-3 sd) range."""
        out = {}
        for name, model, mean, std, feats in (
            ("price", self.price_model, self.price_mean, self.price_std, PRICE_FEATURES),
            ("exec", self.exec_model, self.exec_mean, self.exec_std, EXEC_FEATURES),
        ):
            rows = []
            z = torch.linspace(-3, 3, num_points).reshape(-1, 1)
            for j, f in enumerate(model.shapes):
                c = f(z).numpy()
                raw = z.numpy()[:, 0] * std[j] + mean[j]
                contrib = c[:, 2] - c[:, 0] if c.shape[1] == 3 else c[:, 0]
                rows.append(pd.DataFrame({"feature": feats[j], "value": raw, "contribution": contrib}))
            out[name] = pd.concat(rows, ignore_index=True)
        return out

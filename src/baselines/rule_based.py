"""Rule-based surveillance baseline: threshold alerts on classic per-account statistics.

Each rule compares one ``account_features`` column with a threshold:

- ``high_otr``: order-to-trade ratio (quote stuffing / non-bona-fide orders);
- ``high_cancel_ratio``: share of limit orders cancelled;
- ``large_order_cancels``: cancelled orders that were a large share of the
  displayed same-side depth (imbalance manipulation);
- ``cancel_then_opposite_fill``: cancels within 2 s of an opposite-side fill
  by the same account (spoofing/layering signature);
- ``aggressive_burst``: market orders inside a 5 s window (momentum ignition);
- ``self_trading``: share of fills against the account's own orders (wash).

Cancel-ratio rules only fire for accounts with at least ``min_cancels`` cancels.
The risk score is the number of rules fired, plus a tie-break below 1 (the
mean margin by which the rules exceed their thresholds), so precision-recall
curves are well defined. With ``tune=True`` each threshold is chosen on the
training data to maximise that rule's own F1 (the usual way a surveillance
team calibrates thresholds on past alerts).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

RULE_FEATURES = {
    "high_otr": "otr",
    "high_cancel_ratio": "cancel_ratio",
    "large_order_cancels": "large_cancels",
    "cancel_then_opposite_fill": "flip_after_cancel_rate",
    "aggressive_burst": "market_burst_max",
    "self_trading": "self_trade_frac",
}
CANCEL_RULES = ("high_cancel_ratio", "cancel_then_opposite_fill")


@dataclass
class RuleConfig:
    tune: bool = True
    min_cancels: int = 5
    thresholds: dict[str, float] = field(default_factory=lambda: {
        "high_otr": 5.0,
        "high_cancel_ratio": 0.8,
        "large_order_cancels": float(np.log1p(3)),
        "cancel_then_opposite_fill": 0.5,
        "aggressive_burst": 4.0,
        "self_trading": 0.5,
    })


def _f1(y: np.ndarray, pred: np.ndarray) -> float:
    tp = float(np.sum(pred & y))
    fp = float(np.sum(pred & ~y))
    fn = float(np.sum(~pred & y))
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


class RuleBasedSurveillance:
    def __init__(self, cfg: RuleConfig | None = None) -> None:
        self.cfg = cfg or RuleConfig()
        unknown = set(self.cfg.thresholds) - set(RULE_FEATURES)
        if unknown:
            raise KeyError(f"unknown rules {sorted(unknown)}")
        self.thresholds = dict(self.cfg.thresholds)

    def _eligible(self, X: pd.DataFrame, rule: str) -> np.ndarray:
        if rule in CANCEL_RULES:
            return X["log_cancels"].to_numpy() >= np.log1p(self.cfg.min_cancels)
        return np.ones(len(X), dtype=bool)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> RuleBasedSurveillance:
        if not self.cfg.tune:
            return self
        y = np.asarray(y, dtype=bool)
        for rule, feat in RULE_FEATURES.items():
            values = X[feat].to_numpy()
            ok = self._eligible(X, rule)
            grid = np.unique(np.quantile(values[ok], np.linspace(0.5, 0.999, 120))) if ok.any() else []
            best, best_f1 = self.thresholds[rule], -1.0
            for thr in grid:
                f1 = _f1(y, ok & (values > thr))
                if f1 > best_f1:
                    best, best_f1 = float(thr), f1
            self.thresholds[rule] = best
        return self

    def fired(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            rule: self._eligible(X, rule) & (X[feat].to_numpy() > self.thresholds[rule])
            for rule, feat in RULE_FEATURES.items()
        }, index=X.index)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        fired = self.fired(X)
        margins = []
        for rule, feat in RULE_FEATURES.items():
            thr = self.thresholds[rule]
            rel = (X[feat].to_numpy() - thr) / (abs(thr) + 1e-6)
            margins.append(np.where(self._eligible(X, rule), np.tanh(np.maximum(rel, -1.0)), -1.0))
        tie = (np.mean(margins, axis=0) + 1.0) / 2.0  # in [0, 1)
        return fired.sum(axis=1).to_numpy() + 0.999 * tie

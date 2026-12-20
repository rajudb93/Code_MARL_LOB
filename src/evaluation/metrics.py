"""Detection metrics for per-account risk scores.

The evaluation unit is one (episode, account) pair. Thresholds are chosen on
the validation split (maximum F1) and then applied unchanged to the test
splits. Confidence intervals resample whole episodes (cluster bootstrap),
because accounts in the same episode share one market path.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Score threshold (alert if score >= threshold) that maximises F1."""
    y = np.asarray(y, dtype=bool)
    if not y.any():
        return float("inf")
    precision, recall, thr = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thr[int(np.argmax(f1[:-1]))])


def detection_metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict[str, float]:
    y = np.asarray(y, dtype=bool)
    score = np.asarray(score, dtype=float)
    pred = score >= threshold
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    fn = int(np.sum(~pred & y))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else math.nan
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    both = y.any() and (~y).any()
    return {
        "auprc": float(average_precision_score(y, score)) if y.any() else math.nan,
        "roc_auc": float(roc_auc_score(y, score)) if both else math.nan,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "alerts": int(pred.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "positives": int(y.sum()),
        "n": int(len(y)),
        "prevalence": float(y.mean()) if len(y) else math.nan,
    }


def bootstrap_auprc(
    frame: pd.DataFrame, score_col: str, n_boot: int = 1_000, seed: int = 0, label_col: str = "label",
    episode_col: str = "episode",
) -> tuple[float, float]:
    """95% cluster-bootstrap interval of AUPRC, resampling episodes."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in frame.groupby(episode_col)]
    ys = [g[label_col].to_numpy(dtype=bool) for g in groups]
    ss = [g[score_col].to_numpy(dtype=float) for g in groups]
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        y = np.concatenate([ys[i] for i in pick])
        if y.any():
            vals.append(average_precision_score(y, np.concatenate([ss[i] for i in pick])))
    if not vals:
        return math.nan, math.nan
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return float(lo), float(hi)


def recall_by_type(frame: pd.DataFrame, score_col: str, threshold: float, type_col: str = "agent_type") -> pd.Series:
    """Alert rate per agent type: recall for manipulator types, false-alert rate for benign types."""
    flagged = frame[score_col].to_numpy() >= threshold
    return pd.Series(flagged, index=frame.index).groupby(frame[type_col]).mean()


def paired_bootstrap_diff(
    frame: pd.DataFrame, col_a: str, col_b: str, n_boot: int = 1_000, seed: int = 0, label_col: str = "label",
    episode_col: str = "episode",
) -> tuple[float, float, float]:
    """AUPRC(a) - AUPRC(b) with a 95% *paired* cluster-bootstrap interval.

    Both scores are evaluated on the same resampled episodes in every replicate, so the market-path
    noise shared by the two models cancels in the difference.
    """
    groups = [g for _, g in frame.groupby(episode_col)]
    ys = [g[label_col].to_numpy(dtype=bool) for g in groups]
    sa = [g[col_a].to_numpy(dtype=float) for g in groups]
    sb = [g[col_b].to_numpy(dtype=float) for g in groups]
    y_all = np.concatenate(ys)
    if not y_all.any():
        return math.nan, math.nan, math.nan
    point = float(average_precision_score(y_all, np.concatenate(sa)) - average_precision_score(y_all, np.concatenate(sb)))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        y = np.concatenate([ys[i] for i in pick])
        if y.any():
            vals.append(average_precision_score(y, np.concatenate([sa[i] for i in pick]))
                        - average_precision_score(y, np.concatenate([sb[i] for i in pick])))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return point, float(lo), float(hi)

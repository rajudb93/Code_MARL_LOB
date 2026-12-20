"""Supervised tabular baselines (scikit-learn) on per-account surveillance features.

- ``gbm``: histogram gradient boosting with balanced class weights (the usual
  strong tabular baseline);
- ``logreg``: standardised logistic regression with balanced class weights.

They learn from labelled examples of the attacker types in the training split,
which is exactly the weakness H2 is about: they can only learn the blind spots
of the training labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.baselines.features import FEATURES


@dataclass
class SupervisedConfig:
    kind: str = "gbm"
    max_iter: int = 300
    learning_rate: float = 0.05
    max_leaf_nodes: int = 15
    l2_regularization: float = 1.0
    C: float = 1.0
    seed: int = 0


class SupervisedDetector:
    def __init__(self, cfg: SupervisedConfig | None = None) -> None:
        self.cfg = cfg or SupervisedConfig()
        c = self.cfg
        if c.kind == "gbm":
            self.model = HistGradientBoostingClassifier(
                max_iter=c.max_iter, learning_rate=c.learning_rate, max_leaf_nodes=c.max_leaf_nodes,
                l2_regularization=c.l2_regularization, class_weight="balanced", random_state=c.seed,
            )
        elif c.kind == "logreg":
            self.model = make_pipeline(
                StandardScaler(), LogisticRegression(C=c.C, class_weight="balanced", max_iter=2_000)
            )
        else:
            raise ValueError(f"unknown supervised kind {c.kind!r}")

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> SupervisedDetector:
        self.model.fit(X.loc[:, list(FEATURES)].to_numpy(), np.asarray(y, dtype=int))
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X.loc[:, list(FEATURES)].to_numpy())[:, 1]

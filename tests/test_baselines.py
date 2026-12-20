"""Baselines and features on a hand-built episode with known answers, plus metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.baselines.features import FEATURES, account_features, cancel_flip_flags
from src.baselines.probabilistic_nn import NeuralAdditiveModel, PNNConfig, SpoofabilityPNN
from src.baselines.rule_based import RULE_FEATURES, RuleBasedSurveillance, RuleConfig
from src.baselines.supervised import SupervisedConfig, SupervisedDetector
from src.defender.graph_builder import build_snapshot, prepare_episode
from src.evaluation.metrics import best_f1_threshold, bootstrap_auprc, detection_metrics, recall_by_type

COLS = ["time", "event_type", "order_id", "account_id", "side", "price", "quantity", "order_type",
        "counterparty_order_id", "reason"]


def synthetic_episode(seed: int = 0):
    """Account 0 spoofs (big bid, cancel, sell at once); 1 rests a bid; 2 posts and cancels late.

    Raw account ids 0..3 (3 is idle). Returns the prepared episode and the raw->node map.
    """
    ev = [
        (0.5, "SUBMIT", 1, 1, 1, 100.0, 200, "LIMIT", -1, ""),
        (1.5, "SUBMIT", 2, 0, 1, 99.0, 1000, "LIMIT", -1, ""),
        (1.6, "SUBMIT", 3, 2, -1, 102.0, 50, "LIMIT", -1, ""),
        (3.0, "CANCEL", 2, 0, 1, 99.0, 1000, "LIMIT", -1, ""),
        (3.0, "SUBMIT", 4, 0, -1, np.nan, 100, "MARKET", -1, ""),
        (3.0, "EXECUTE", 1, 1, 1, 100.0, 100, "LIMIT", 4, ""),
        (3.0, "EXECUTE", 4, 0, -1, 100.0, 100, "MARKET", 1, ""),
        (10.0, "CANCEL", 3, 2, -1, 102.0, 50, "LIMIT", -1, ""),
        (20.0, "SUBMIT", 5, 0, 1, np.nan, 10, "MARKET", -1, ""),
        (20.0, "EXPIRE", 5, 0, 1, np.nan, 10, "MARKET", -1, ""),
        (25.0, "SUBMIT", 6, 2, 1, 98.0, 30, "LIMIT", -1, ""),
        (26.0, "MODIFY", 6, 2, 1, 97.0, 30, "LIMIT", -1, ""),
    ]
    events = pd.DataFrame(ev, columns=COLS)
    trades = pd.DataFrame({
        "time": [3.0], "price": [100], "quantity": [100], "aggressor": [-1], "maker_order_id": [1],
        "taker_order_id": [4], "maker_account_id": [1], "taker_account_id": [0],
    })
    t = np.arange(0.0, 31.0)
    l1 = pd.DataFrame({
        "time": t, "best_bid": 100.0, "best_ask": 101.0, "mid": 100.5, "spread": 1.0,
        "bid_depth5": 200.0, "ask_depth5": 100.0, "last_trade": 100.0, "cum_volume": 0.0,
        "fundamental": 123.0,
    })
    ep = prepare_episode(events, trades, l1, 4, np.random.default_rng(seed))
    return ep, ep.account_perm


def test_order_lifecycle_from_events():
    ep, _ = synthetic_episode()
    o = ep.orders.set_index("order_id")
    assert o.loc[2, "cancel_time"] == 3.0 and o.loc[2, "end_time"] == 3.0
    assert np.isinf(o.loc[1, "end_time"])  # partially filled, still resting
    assert o.loc[4, "end_time"] == 3.0 and o.loc[5, "end_time"] == 20.0  # market orders end at once
    assert np.isinf(o.loc[6, "end_time"])  # modified, still resting
    assert o.loc[2, "bid_before"] == 100.0  # L1 strictly before 1.5 s
    assert o.loc[2, "prev_dt"] == pytest.approx(3_600.0) and o.loc[4, "prev_dt"] == pytest.approx(1.5)
    assert o.loc[4, "side_flip"] == 1 and o.loc[5, "side_flip"] == 1


def test_account_features_known_values():
    ep, node = synthetic_episode()
    f = account_features(ep, 30.0)
    assert list(f.columns) == list(FEATURES)
    spoof, rester, poster, idle = (f.iloc[node[i]] for i in range(4))
    assert spoof["cancel_ratio"] == 1.0 and spoof["flip_after_cancel_rate"] == 1.0
    assert spoof["max_depth_share"] == pytest.approx(np.log1p(1000 / 200))
    assert spoof["fast_cancel_frac"] == 1.0 and spoof["log_market_orders"] == pytest.approx(np.log1p(2))
    assert spoof["mean_cancel_distance"] == pytest.approx(1.0)  # 1 tick behind the bid
    assert poster["flip_after_cancel_rate"] == 0.0 and poster["fast_cancel_frac"] == 0.0
    assert poster["log_modifies"] == pytest.approx(np.log1p(1))
    assert rester["log_fills"] == pytest.approx(np.log1p(1)) and rester["cancel_ratio"] == 0.0
    assert (idle == 0).all()


def test_account_features_are_causal():
    ep, node = synthetic_episode()
    early = account_features(ep, 2.9).iloc[node[0]]
    assert early["log_cancels"] == 0 and early["flip_after_cancel_rate"] == 0
    flips = cancel_flip_flags(ep, 30.0)
    assert flips["flip"].sum() == 1


def test_synthetic_snapshot_edges():
    ep, node = synthetic_episode()
    g = build_snapshot(ep, 30.0, 60.0)
    assert g["order"].num_nodes == 6 and g["trade"].num_nodes == 1
    cancels = g["account", "cancels", "order"].edge_index
    assert sorted(cancels[0].tolist()) == sorted([int(node[0]), int(node[2])])
    src, dst = g["order", "matches", "trade"].edge_index
    assert sorted(src.tolist()) == [0, 3] and dst.tolist() == [0, 0]  # resting bid (maker) + market sell


# --------------------------------------------------------------- rules
def _toy_table(n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(0, 1, (n, len(FEATURES))), columns=list(FEATURES)).abs()
    y = np.zeros(n, dtype=bool)
    y[: n // 10] = True
    X.loc[y, "flip_after_cancel_rate"] += 3.0  # the informative feature
    X["log_cancels"] = np.log1p(10)
    return X, y


def test_rule_tuning_finds_informative_threshold():
    X, y = _toy_table()
    rules = RuleBasedSurveillance(RuleConfig()).fit(X, y)
    fired = rules.fired(X)
    assert list(fired.columns) == list(RULE_FEATURES)
    flip = fired["cancel_then_opposite_fill"].to_numpy()
    assert flip[y].mean() > 0.9 and flip[~y].mean() < 0.1
    s = rules.score(X)
    assert s[y].mean() > s[~y].mean()
    assert np.all(s >= 0) and np.all(s < len(RULE_FEATURES) + 1)


def test_cancel_rules_need_minimum_activity():
    X, y = _toy_table()
    X["log_cancels"] = 0.0
    rules = RuleBasedSurveillance(RuleConfig(tune=False))
    assert not rules.fired(X)["cancel_then_opposite_fill"].any()


@pytest.mark.parametrize("kind", ["gbm", "logreg"])
def test_supervised_baselines_learn(kind):
    X, y = _toy_table()
    model = SupervisedDetector(SupervisedConfig(kind=kind)).fit(X, y)
    Xt, yt = _toy_table(seed=1)
    s = model.score(Xt)
    assert s.shape == (len(Xt),) and ((0 <= s) & (s <= 1)).all()
    assert detection_metrics(yt, s, 0.5)["auprc"] > 0.9


# ----------------------------------------------------------------- PNN
def test_nam_is_additive():
    torch = pytest.importorskip("torch")
    nam = NeuralAdditiveModel(3, 2)
    x = torch.randn(5, 3)
    assert torch.allclose(nam(x), nam.bias + nam.contributions(x).sum(1))
    x2 = x.clone()
    x2[:, 1] += 1.0  # changing one feature changes only that feature's contribution
    assert torch.allclose(nam.contributions(x)[:, [0, 2]], nam.contributions(x2)[:, [0, 2]])


def test_pnn_learns_imbalance_direction_and_scores_spoof_order():
    rng = np.random.default_rng(0)
    n = 6_000
    imb = rng.uniform(-1, 1, n)
    px = np.column_stack([imb, rng.uniform(5, 8, n), rng.integers(1, 4, n)])
    py = np.where(rng.random(n) < 0.5 + 0.4 * imb, 2, 0)  # bid-heavy books tick up
    dist = rng.integers(-1, 8, n).astype(float)
    ex = np.column_stack([dist, rng.uniform(0, 2, n), rng.uniform(-1, 1, n), rng.integers(1, 4, n)])
    ey = (rng.random(n) < 1 / (1 + np.exp(dist - 1))).astype(int)  # far orders rarely fill
    pnn = SpoofabilityPNN(PNNConfig(epochs=15)).fit_arrays(px, py, ex, ey)
    grid = np.column_stack([np.linspace(-0.9, 0.9, 7), np.full(7, 6.5), np.full(7, 2)])
    assert np.all(np.diff(pnn.expected_move(grid)) > 0)
    assert pnn.fill_probability(np.array([[0, 1, 0, 2.0]]))[0] > pnn.fill_probability(np.array([[6, 1, 0, 2.0]]))[0]

    ep, node = synthetic_episode()
    scores = pnn.order_scores(ep)
    o = ep.orders.set_index("order_id")
    pos = {oid: i for i, oid in enumerate(ep.orders["order_id"])}
    assert scores[pos[2]] > 0  # the large bid pushes the predicted price up
    assert scores[pos[4]] == 0 and scores[pos[5]] == 0  # market orders are not scored
    acc = pnn.account_scores(ep, 30.0, scores)
    assert acc[node[0]] > 0 and acc[node[2]] == 0 and acc[node[1]] == 0
    assert pnn.account_scores(ep, 2.9, scores)[node[0]] == 0  # causal
    assert o.loc[2, "quantity"] == 1000
    shapes = pnn.shape_functions(num_points=10)
    assert set(shapes) == {"price", "exec"} and len(shapes["exec"]) == 40


# -------------------------------------------------------------- metrics
def test_metrics_on_known_scores():
    y = np.array([1, 1, 0, 0, 0, 0], dtype=bool)
    s = np.array([0.9, 0.4, 0.5, 0.1, 0.2, 0.3])
    thr = best_f1_threshold(y, s)
    m = detection_metrics(y, s, thr)
    assert m["tp"] + m["fn"] == 2 and m["f1"] >= 2 / 3
    perfect = detection_metrics(y, y.astype(float), 0.5)
    assert perfect["auprc"] == 1.0 and perfect["f1"] == 1.0 and perfect["fp"] == 0
    frame = pd.DataFrame({"episode": [0, 0, 0, 1, 1, 1], "label": y, "s": s,
                          "agent_type": ["a", "a", "b", "b", "b", "b"]})
    lo, hi = bootstrap_auprc(frame, "s", n_boot=200)
    assert 0 <= lo <= hi <= 1
    rates = recall_by_type(frame, "s", 0.45)
    assert rates["a"] == 0.5 and rates["b"] == 0.25

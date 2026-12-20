"""Evasion pilot: score observation, widened warm start, success rule, config."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
import torch

from src.attackers.rl_env import OBS_NAMES, AttackerEnvConfig, LOBAttackerEnv
from src.defender.gnn_model import GNNConfig, TemporalHeteroGNN
from src.defender.streaming import DetectorSpec, StreamingGNNDetector
from src.evaluation.h2_evaluation import load_config
from src.simulator.config import SimulationConfig, from_dict
from src.training.evasion_pilot import PilotConfig, pilot_verdict, run_pilot, training_trend
from src.training.ppo_attacker import ArmConfig, PPOConfig, train_policy, warm_start_widened
from src.utils.io import load_yaml

GNN_CFG = {"hidden": 16, "num_layers": 1, "dropout": 0.0, "temporal": True}
SHORT = AttackerEnvConfig(warmup_s=60.0, episode_s=60.0, market_seeds=[7], record_events=True, detector_weight=10.0)
WATCHED = dataclasses.replace(SHORT, observe_detector_score=True)


@pytest.fixture(scope="module")
def spec(tmp_path_factory) -> DetectorSpec:
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("gnn") / "gnn.pt"
    torch.save(TemporalHeteroGNN(GNNConfig(**GNN_CFG)).state_dict(), path)
    return DetectorSpec(str(path), GNN_CFG, window_s=20.0, first_snapshot_s=80.0)


def test_observed_score_is_the_attackers_own_last_score(spec):
    det = StreamingGNNDetector(spec)
    env = LOBAttackerEnv(WATCHED, detector=det)
    plain = LOBAttackerEnv(SHORT, detector=StreamingGNNDetector(spec))
    obs, _ = env.reset()
    base, _ = plain.reset()
    assert env.observation_space.shape == (len(OBS_NAMES) + 1,) and obs[-1] == 0.0
    done, changed = False, set()
    while not done:
        obs, _, done, _, _ = env.step([3, 0, 0])
        base, *_ = plain.step([3, 0, 0])
        np.testing.assert_array_equal(obs[:-1], base)  # nothing else changes
        assert obs.dtype == np.float32
        assert obs[-1] == pytest.approx(det.scores[-1] if det.scores else 0.0, abs=1e-6)
        changed.add(float(obs[-1]))
    assert len(changed) > 1


def test_observing_the_score_needs_a_detector():
    with pytest.raises(ValueError):
        LOBAttackerEnv(WATCHED)


def test_widened_warm_start_behaves_like_the_parent(spec, tmp_path):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    old = PPO("MlpPolicy", LOBAttackerEnv(SHORT), n_steps=64, batch_size=32, seed=3, device="cpu")
    old.save(tmp_path / "old.zip")
    vec = DummyVecEnv([lambda: LOBAttackerEnv(WATCHED, detector=StreamingGNNDetector(spec))])
    new = warm_start_widened(str(tmp_path / "old.zip"), vec, {"n_steps": 64, "batch_size": 32, "device": "cpu"})
    x = np.random.default_rng(0).normal(size=(20, len(OBS_NAMES))).astype(np.float32)
    wide = torch.as_tensor(np.hstack([x, np.full((20, 1), 0.8, dtype=np.float32)]))
    acts = torch.zeros((20, 3), dtype=torch.long)
    with torch.no_grad():
        for a, b in zip(old.policy.evaluate_actions(torch.as_tensor(x), acts), new.policy.evaluate_actions(wide, acts)):
            torch.testing.assert_close(a, b)
    with pytest.raises(ValueError):  # features can only be appended
        warm_start_widened(str(tmp_path / "old.zip"), DummyVecEnv([lambda: LOBAttackerEnv(SHORT)]), {})


def test_train_policy_accepts_a_narrower_parent(spec, tmp_path):
    from stable_baselines3 import PPO

    PPO("MlpPolicy", LOBAttackerEnv(SHORT), n_steps=64, batch_size=32, device="cpu").save(tmp_path / "old.zip")
    ppo = PPOConfig(total_timesteps=64, n_envs=1, n_steps=64, batch_size=32, n_epochs=1, gamma=0.999)
    out = train_policy(ArmConfig("a", True), 0, WATCHED, ppo, SimulationConfig(), tmp_path, str(tmp_path / "old.zip"), spec)
    model = PPO.load(out["model"])
    assert model.observation_space.shape == (len(OBS_NAMES) + 1,) and model.gamma == 0.999


def _frame(score: np.ndarray, pnl: float) -> pd.DataFrame:
    parent = np.full(8, 0.7)
    return pd.concat([pd.DataFrame({"policy": p, "seed": range(8), "detector_score": s, "pnl_cents": c, "return": 0.0})
                      for p, s, c in (("parent", parent, 100.0), ("arm", score, pnl))])


@pytest.mark.parametrize("score, pnl, expected", [
    (np.full(8, 0.5), 100.0, True),
    (np.full(8, 0.65), 100.0, False),  # drop too small
    (np.full(8, 0.5), 0.0, False),  # stopped trading
    (np.array([0.0, 0.0, 0.8, 0.8, 0.8, 0.8, 0.8, 0.8]), 100.0, False),  # driven by two markets
    (np.full(8, 0.9), 100.0, False),
])
def test_success_rule(score, pnl, expected):
    v = pilot_verdict(_frame(score, pnl), ["arm"], min_score_drop=0.10, n_boot=500)
    assert bool(v["evades"].iloc[0]) is expected


def test_training_trend_splits_each_arm_evenly():
    cols = ["detector_risk", "pnl_cents", "return", "fills", "cancels"]
    df = pd.DataFrame({"arm": "a", "wall_s": np.arange(10)[::-1], "detector_score": np.arange(10.0)[::-1], **{c: 0.0 for c in cols}})
    assert training_trend(df)["detector_score"].tolist() == [0.5, 2.5, 4.5, 6.5, 8.5]


def test_pilot_config_loads_and_refuses_training_seeds():
    raw = load_yaml("configs/evasion_pilot.yaml")
    sim, coevo, _ = load_config(load_yaml(raw["coevolution_config"]))
    pilot = from_dict(PilotConfig, raw["pilot"])
    for arm in pilot.arms:
        dataclasses.replace(coevo.ppo, **arm.ppo)  # overrides are valid PPO fields
    with pytest.raises(ValueError):
        run_pilot(dataclasses.replace(pilot, eval_seeds=[coevo.env.market_seeds[0]]), sim, coevo)
    with pytest.raises(ValueError):
        PilotConfig(arms=[{"name": "parent"}])

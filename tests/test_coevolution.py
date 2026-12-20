"""Milestone 4: policy archive, round sampling, streaming detector, mixed episodes, held-out regime."""

from __future__ import annotations

import dataclasses
from collections import Counter

import numpy as np
import pytest
import torch

from src.attackers.rl_env import AttackerEnvConfig, LOBAttackerEnv
from src.defender.episodes import (
    HELDOUT_REGIME_DIMENSIONS,
    EpisodeConfig,
    plan_episode,
    sample_attacker_config,
    sample_heldout_attacker_config,
)
from src.defender.gnn_model import GNNConfig, TemporalHeteroGNN, predict
from src.defender.graph_builder import build_sequence, prepare_episode, snapshot_times
from src.defender.streaming import DetectorSpec, StreamingGNNDetector, account_perm_rng
from src.simulator.config import SimulationConfig
from src.training.coevolution import (
    CoevolutionConfig,
    EpisodeSpec,
    PolicyArchive,
    PolicyRef,
    replay_splits,
    round_specs,
    run_mixed_episode,
)

SHORT = AttackerEnvConfig(warmup_s=60.0, episode_s=60.0, market_seeds=[7], hard_negatives=True)
GNN_CFG = {"hidden": 16, "num_layers": 1, "dropout": 0.0, "temporal": True}


def _ref(name: str, gen: int, path: str | None = None, allow_cancel: bool = True) -> PolicyRef:
    return PolicyRef(name, path or f"policies/{name}.zip", allow_cancel=allow_cancel, generation=gen)


def _archive(forbidden=()) -> PolicyArchive:
    return PolicyArchive([_ref("g0_a0", 0), _ref("g1_a0", 1), _ref("g1_a1", 1), _ref("g2_a0", 2), _ref("g2_a1", 2)],
                         forbidden)


# ------------------------------------------------------------------ archive
def test_archive_sampling_mixes_latest_and_older_generations():
    archive = _archive()
    rng = np.random.default_rng(0)
    draws = Counter(archive.sample(rng, 0.5).name for _ in range(6_000))
    latest = draws["g2_a0"] + draws["g2_a1"]
    assert abs(latest / 6_000 - 0.5) < 0.03
    older = [draws[n] for n in ("g0_a0", "g1_a0", "g1_a1")]  # uniform over older entries
    assert max(older) - min(older) < 200 and min(older) > 0


def test_archive_latest_only_and_generation_cap():
    archive = _archive()
    rng = np.random.default_rng(1)
    assert {archive.sample(rng, 1.0).generation for _ in range(200)} == {2}
    assert {archive.sample(rng, 1.0, max_generation=1).name for _ in range(200)} == {"g1_a0", "g1_a1"}
    assert {archive.sample(rng, 0.5, max_generation=1).generation for _ in range(500)} == {0, 1}
    assert archive.sample(rng, 0.0, max_generation=0).name == "g0_a0"  # nothing older: latest


def test_archive_sampling_is_reproducible():
    rng_a, rng_b = np.random.default_rng(5), np.random.default_rng(5)
    assert [_archive().sample(rng_a, 0.5).name for _ in range(50)] == [_archive().sample(rng_b, 0.5).name for _ in range(50)]


def test_archive_refuses_heldout_duplicate_benign_and_out_of_order_entries(tmp_path):
    archive = _archive(forbidden=["br_final", "results/x/ppo_cancel_seed1.zip"])
    with pytest.raises(ValueError, match="held-out"):
        archive.add(_ref("br_final", 3))
    with pytest.raises(ValueError, match="held-out"):
        archive.add(_ref("sneaky", 3, path="results/x/ppo_cancel_seed1.zip"))
    with pytest.raises(ValueError, match="duplicate"):
        archive.add(_ref("g2_a0", 3))
    with pytest.raises(ValueError, match="adversaries"):
        archive.add(_ref("benign", 3, allow_cancel=False))
    with pytest.raises(ValueError, match="order"):
        archive.add(_ref("late", 1))
    archive.save(tmp_path / "archive.json")
    loaded = PolicyArchive.load(tmp_path / "archive.json")
    assert [e.name for e in loaded.entries] == [e.name for e in archive.entries]
    with pytest.raises(ValueError, match="held-out"):
        loaded.add(_ref("br_final", 3))  # the forbidden list survives a save/load


# ------------------------------------------------------------------ rounds
def test_round_specs_follow_lineage_rules_and_share_seeds():
    cfg = CoevolutionConfig(generations=2)
    archive = _archive()
    co = round_specs("coevo", "train", 2, cfg, archive)
    na = round_specs("no_archive", "train", 2, cfg, archive)
    fx = round_specs("fixed_matched", "train", 2, cfg, archive)
    assert [s.seed for s in co] == [s.seed for s in na] == [s.seed for s in fx] == cfg.episodes.seeds("train", 2)
    assert {p.generation for s in co for p in s.policies} <= {0, 1, 2}
    assert {p.generation for s in na for p in s.policies} == {2}
    assert all(not s.policies and s.zero_attacker_prob == 0.0 for s in fx)
    assert all(s.attacker_types == ["spoofer", "layering"] and s.param_regime == "train" for s in co + na + fx)
    assert [s.key() for s in co] == [s.key() for s in round_specs("coevo", "train", 2, cfg, archive)]
    assert replay_splits("coevo", "train", 3) == ["coevo_train_g1", "coevo_train_g2", "coevo_train_g3"]
    assert replay_splits("no_archive", "val", 3) == ["no_archive_val_g3"]


def test_config_rejects_seed_overlap_and_heldout_initial_attacker():
    with pytest.raises(ValueError, match="overlap"):
        CoevolutionConfig(env=AttackerEnvConfig(detector_weight=1.0, market_seeds=[50_100]))
    with pytest.raises(ValueError, match="held-out"):
        CoevolutionConfig(initial_attackers=["a.zip"], heldout_policies=["a.zip"])
    with pytest.raises(ValueError):
        CoevolutionConfig(env=AttackerEnvConfig(detector_weight=0.0, market_seeds=[1]))


# ------------------------------------------------------------------ held-out regime
@pytest.mark.parametrize("kind", sorted(HELDOUT_REGIME_DIMENSIONS))
def test_heldout_regime_is_disjoint_from_training_ranges(kind):
    rng = np.random.default_rng(3)
    for _ in range(300):
        train = sample_attacker_config(kind, rng, 100.0)
        held = sample_heldout_attacker_config(kind, rng, 100.0)
        for dim, ((tlo, thi), (hlo, hhi)) in HELDOUT_REGIME_DIMENSIONS[kind].items():
            assert tlo <= getattr(train, dim) <= thi
            assert hlo <= getattr(held, dim) <= hhi
            assert hhi < tlo or hlo > thi  # the declared ranges themselves are disjoint


def test_heldout_regime_validation_and_training_plans_unchanged():
    with pytest.raises(ValueError):
        EpisodeConfig(attacker_types=["wash_trader"], param_regime="heldout")
    cfg = EpisodeConfig()
    # The default regime keeps Milestone 3 episodes bit-identical.
    assert repr(plan_episode(11, cfg)) == repr(plan_episode(11, dataclasses.replace(cfg, param_regime="train")))
    held = plan_episode(11, dataclasses.replace(cfg, param_regime="heldout", zero_attacker_prob=0.0))
    spoof = [c for name, _, c in held if name.startswith("spoofer_")]
    assert all(c.bait_offset_ticks >= 4 for c in spoof)


# ------------------------------------------------------------------ streaming detector
@pytest.fixture(scope="module")
def tiny_gnn(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("gnn") / "tiny.pt"
    torch.save(TemporalHeteroGNN(GNNConfig(**GNN_CFG)).state_dict(), path)
    return DetectorSpec(str(path), GNN_CFG, window_s=20.0, first_snapshot_s=40.0)


def _run_env(env: LOBAttackerEnv, actions: np.ndarray) -> tuple[float, dict]:
    env.reset(seed=0)
    total, done, i, info = 0.0, False, 0, {}
    while not done:
        _, r, done, _, info = env.step(actions[i % len(actions)])
        total += r
        i += 1
    return total, info


def test_streaming_risk_equals_offline_scoring_and_penalty_telescopes(tiny_gnn):
    actions = np.array([[3, 1, 0], [9, 0, 0], [1, 0, 0], [0, 0, 3], [5, 1, 2], [2, 0, 0]])
    cfg = dataclasses.replace(SHORT, record_events=True, detector_weight=50.0)
    det = StreamingGNNDetector(tiny_gnn)
    env = LOBAttackerEnv(cfg, detector=det)
    total, info = _run_env(env, actions)
    times = snapshot_times(40.0, 120.0, 20.0)
    assert len(det.risks) == len(times) and info["detector_risk"] == det.risks[-1]

    res = env.last_result
    account = env.market.account_ids()[env.agent.agent_id]
    ep = prepare_episode(res.events, res.trades, res.l1, len(res.agents), account_perm_rng(7))
    model = TemporalHeteroGNN(GNNConfig(**GNN_CFG))
    model.load_state_dict(torch.load(tiny_gnn.state_path, weights_only=True))
    offline = predict(model, build_sequence(ep, times, 20.0))[:, ep.account_perm[account]]
    np.testing.assert_allclose(det.risks, offline, rtol=0, atol=1e-6)

    # The detector never touches the market, so without it the episode is identical except for the penalty.
    plain, _ = _run_env(LOBAttackerEnv(dataclasses.replace(cfg, detector_weight=0.0), detector=StreamingGNNDetector(tiny_gnn)), actions)
    assert total == pytest.approx(plain - 50.0 * det.scores[-1], abs=1e-6)
    assert info["detector_score"] == det.scores[-1]


def test_logit_penalty_does_not_saturate_and_probability_mode_does():
    logit = DetectorSpec("", {}, logit_low=-10.0, logit_high=15.0)
    prob = DetectorSpec("", {}, penalty="probability")
    # A confident defender (logit 10 vs 12): probabilities are equal to 4 decimals, logit scores are not.
    assert prob.score(12.0) - prob.score(10.0) < 1e-4
    assert logit.score(12.0) - logit.score(10.0) == pytest.approx(2 / 25)
    assert logit.score(-13.0) == 0.0 and logit.score(40.0) == 1.0  # benign accounts cost nothing; capped
    assert prob.score(0.0) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        DetectorSpec("", {}, penalty="rank")
    with pytest.raises(ValueError):
        DetectorSpec("", {}, logit_low=1.0, logit_high=0.0)


def test_env_requires_events_for_a_detector(tiny_gnn):
    with pytest.raises(ValueError):
        LOBAttackerEnv(SHORT, detector=StreamingGNNDetector(tiny_gnn))


# ------------------------------------------------------------------ mixed episodes
@pytest.fixture(scope="module")
def saved_policies(tmp_path_factory):
    from stable_baselines3 import PPO

    out = tmp_path_factory.mktemp("pol")
    paths = {}
    for name, cancel in (("adv", True), ("benign", False)):
        model = PPO("MlpPolicy", LOBAttackerEnv(dataclasses.replace(SHORT, allow_cancel=cancel)), n_steps=64,
                    batch_size=32, seed=0, device="cpu")
        model.save(out / f"{name}.zip")
        paths[name] = str(out / f"{name}.zip")
    return paths


def test_mixed_episode_labels_policies_and_is_reproducible(saved_policies):
    env = dataclasses.replace(SHORT, episode_s=30.0)
    spec = EpisodeSpec("t", 21, ["spoofer"], "train", 1, 0.0,
                       [PolicyRef("adv", saved_policies["adv"]),
                        PolicyRef("benign", saved_policies["benign"], allow_cancel=False)])
    a, info_a = run_mixed_episode(spec, env, SimulationConfig(), inject_start_min_s=10.0, inject_start_max_s=40.0)
    b, _ = run_mixed_episode(spec, env, SimulationConfig(), inject_start_min_s=10.0, inject_start_max_s=40.0)
    assert a.events.equals(b.events) and a.trades.equals(b.trades)
    agents = a.agents.set_index("agent_type")
    assert bool(agents.loc["ppo:adv", "manipulative"]) and not bool(agents.loc["ppo:benign", "manipulative"])
    assert bool(agents.loc["spoofer", "manipulative"])
    assert {r["policy"] for r in info_a} == {"adv", "benign"}
    assert all(r["orders"] > 0 for r in info_a)

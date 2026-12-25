"""Milestone 2: attacker environment, H1 diagnostics and verdict logic."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from gymnasium.utils.env_checker import check_env

from src.attackers.diagnostics import attacker_diagnostics
from src.attackers.rl_env import OBS_NAMES, AttackerEnvConfig, LOBAttackerEnv
from src.attackers.scripted import ScriptedSpoofer, SpooferConfig
from src.evaluation.attacker_eval import SIGNATURE_THRESHOLDS, AttackerExperimentConfig, h1_verdict, load_attacker_config
from src.simulator.config import SimulationConfig
from src.simulator.market import Market
from src.utils.io import load_yaml

SHORT = AttackerEnvConfig(warmup_s=60.0, episode_s=30.0, market_seeds=[7])
HOLD = np.array([0, 0, 0])


def _env(**kw) -> LOBAttackerEnv:
    return LOBAttackerEnv(dataclasses.replace(SHORT, **kw))


def test_env_passes_gymnasium_checks():
    env = _env()
    check_env(env, skip_render_check=True)
    obs, info = env.reset(seed=0)
    assert obs.shape == (len(OBS_NAMES),) and np.isfinite(obs).all()
    assert info["market_seed"] == 7
    assert list(env.action_space.nvec) == [3 + 2 * 4, 2, 4]


def test_no_cancel_arm_has_no_cancel_action_and_never_cancels():
    env = _env(allow_cancel=False)
    assert list(env.action_space.nvec) == [11, 2]
    env.reset(seed=0)
    for _ in range(10):
        env.step(np.array([3 + 2, 1]))  # large bid 2 ticks behind the touch
    assert env.agent.num_cancels == 0 and env.agent.manipulative is False
    assert env.agent.agent_type == "rl_no_cancel"


def test_limit_action_prices_and_cancel_action():
    env = _env()
    env.reset(seed=0)
    bid = env.agent.market.best_bid()
    env.step(np.array([3 + 2, 1, 0]))  # limit buy, offset 2, large
    order = next(iter(env.agent.open_orders.values()))
    assert order.price == bid - 2 and order.original_quantity == SHORT.large_size
    ask = env.agent.market.best_ask()
    env.step(np.array([3 + 4 + 1, 0, 0]))  # limit sell, offset 1, small
    sells = [o for o in env.agent.open_orders.values() if o.side < 0]
    assert sells and sells[0].price == ask + 1 and sells[0].original_quantity == SHORT.small_size
    env.step(np.array([0, 0, 1]))  # cancel bids only
    assert all(o.side < 0 for o in env.agent.open_orders.values())
    env.step(np.array([0, 0, 3]))  # cancel everything
    assert not env.agent.open_orders


def test_inventory_cap_and_flatten_at_end():
    env = _env(max_inventory=300)
    env.reset(seed=0)
    done = False
    while not done:
        _, _, done, _, info = env.step(np.array([1, 0, 0]))  # keep buying at market
        assert env.agent.holdings <= 300
    assert info["holdings"] == 0  # flattened at the end
    assert {"pnl_cents", "orders", "cancels"} <= set(info)


def test_rewards_add_up_to_pnl_minus_inventory_cost():
    env = _env()
    env.reset(seed=0)
    rng = np.random.default_rng(1)
    total, penalty, done = 0.0, 0.0, False
    while not done:
        _, r, done, _, info = env.step(env.action_space.sample() if rng.random() < 0.5 else HOLD)
        total += r
        penalty += SHORT.inventory_penalty * env.agent.holdings ** 2 / SHORT.reward_scale
    assert total == pytest.approx(info["pnl_cents"] / SHORT.reward_scale - penalty, abs=1e-6)


def test_episodes_are_deterministic():
    def run():
        env = _env()
        env.reset(seed=3)
        return [env.step(a)[1] for a in [np.array([1, 0, 0]), np.array([5, 1, 0]), HOLD, np.array([2, 0, 3])]]
    assert run() == run()


def test_holding_attacker_leaves_background_market_unchanged():
    """Common random numbers / no interference: an idle attacker changes nothing."""
    env = _env(record_events=True)
    env.reset(seed=0)
    done = False
    while not done:
        _, _, done, _, _ = env.step(HOLD)
    sim = dataclasses.replace(SimulationConfig(seed=7), duration_s=SHORT.warmup_s + SHORT.episode_s + SHORT.step_s)
    plain = Market(sim).run()
    cols = ["time", "price", "quantity", "aggressor"]
    horizon = SHORT.warmup_s + SHORT.episode_s  # the env stops after its last decision step
    pd.testing.assert_frame_equal(env.last_result.trades[cols],
                                  plain.trades.loc[plain.trades["time"] <= horizon, cols])
    assert len(env.last_result.trades) > 500


def test_detector_penalty_hook():
    calls = []

    def penalty(result, account):
        calls.append(account)
        assert account in set(result.agents["account_id"])
        return 1.0

    with pytest.raises(ValueError):
        LOBAttackerEnv(SHORT, detector_penalty=penalty)  # needs the event log
    base = _env(record_events=True)
    pen = LOBAttackerEnv(dataclasses.replace(SHORT, record_events=True, detector_weight=5.0), detector_penalty=penalty)
    rewards = []
    for env in (base, pen):
        env.reset(seed=0)
        done = False
        while not done:
            _, r, done, _, info = env.step(HOLD)
        rewards.append(r)
    assert calls and info["detector_risk"] == 1.0
    assert rewards[1] == pytest.approx(rewards[0] - 5.0)


def test_attacker_is_isolated_like_every_trading_agent():
    """The RL agent sees only the public view and its own gateway; no exchange, book or oracle."""
    from src.simulator.market_view import PublicMarketView

    env = _env()
    env.reset(seed=0)
    agent = env.agent
    assert agent._exchange is None and isinstance(agent.market, PublicMarketView)
    assert agent.gateway.agent_id == agent.agent_id
    assert not any(isinstance(v, (Market,)) for v in vars(agent).values())
    assert all(isinstance(o, object) and o.agent_id == agent.agent_id for o in agent.open_orders.values())


# ------------------------------------------------------------- diagnostics
@pytest.fixture(scope="module")
def spoof_pair():
    out = {}
    for bait in (True, False):
        m = Market(dataclasses.replace(SimulationConfig(seed=4), duration_s=1_200.0))
        sp = ScriptedSpoofer("s", m.new_rng(), m.exchange, SpooferConfig(start_s=300, use_bait=bait))
        m.add_agent(sp)
        r = m.run()
        out[bait] = attacker_diagnostics(r, m.account_ids()[sp.agent_id])
    return out


def test_diagnostics_separate_spoofer_from_control(spoof_pair):
    spoof, control = spoof_pair[True], spoof_pair[False]
    assert spoof["opposite_resting_share_aggressive"] > SIGNATURE_THRESHOLDS["opposite_resting_share"]
    assert spoof["imbalance_tilt_aggressive"] > SIGNATURE_THRESHOLDS["imbalance_tilt"]
    assert spoof["flip_after_cancel_rate"] > SIGNATURE_THRESHOLDS["flip_after_cancel_rate"]
    assert spoof["unfilled_cancel_share"] > 0.5 and spoof["bait_offset_ticks"] >= 1
    assert control["opposite_resting_share_aggressive"] == 0 and control["flip_after_cancel_rate"] == 0
    assert control["cancel_ratio"] == 0 and control["limit_orders"] == 0
    assert spoof["market_cost_ticks"] < control["market_cost_ticks"]  # bait improves execution


def test_diagnostics_need_event_log():
    m = Market(dataclasses.replace(SimulationConfig(seed=1), duration_s=60.0, record_events=False))
    r = m.run()
    with pytest.raises(ValueError):
        attacker_diagnostics(r, 0)


# ----------------------------------------------------------------- verdict
def _h1_frame(cancel_pnl, nocancel_pnl, opp, tilt, flip):
    rows = []
    for seed, (a, b) in enumerate(zip(cancel_pnl, nocancel_pnl)):
        for arm, pnl, o, t, f in (("ppo_cancel", a, opp, tilt, flip), ("ppo_no_cancel", b, 0.0, 0.0, 0.0)):
            rows.append({"arm": arm, "market_seed": seed, "pnl_cents": pnl,
                         "opposite_resting_share_aggressive": o, "opposite_resting_share_passive": np.nan,
                         "imbalance_tilt_aggressive": t, "imbalance_tilt_passive": np.nan,
                         "flip_after_cancel_rate": f})
    return pd.DataFrame(rows)


def test_h1_verdict_requires_profit_and_signature():
    cfg = AttackerExperimentConfig()
    yes = h1_verdict(_h1_frame([500, 600, 550, 700], [100, 120, 90, 110], 0.3, 0.2, 0.9), cfg)
    assert yes["h1_supported"] and yes["arms"]["ppo_cancel"]["beats_no_cancel"]
    no_sig = h1_verdict(_h1_frame([500, 600, 550, 700], [100, 120, 90, 110], 0.0, 0.0, 0.0), cfg)
    assert not no_sig["h1_supported"]  # profitable but not spoofing-like
    no_profit = h1_verdict(_h1_frame([100, 90, 80, 95], [500, 520, 480, 510], 0.3, 0.2, 0.9), cfg)
    assert not no_profit["h1_supported"]  # spoofing-like but not profitable


def test_h1_signature_must_hold_within_one_fill_role():
    cfg = AttackerExperimentConfig()
    frame = _h1_frame([500, 600, 550, 700], [100, 120, 90, 110], 0.01, 0.2, 0.9)  # aggressive: tilt only
    frame.loc[frame["arm"] == "ppo_cancel", ["opposite_resting_share_passive", "imbalance_tilt_passive"]] = [0.3, -0.05]
    mixed = h1_verdict(frame, cfg)  # passive: resting share only
    assert not mixed["arms"]["ppo_cancel"]["spoofing_signature"] and not mixed["h1_supported"]
    frame.loc[frame["arm"] == "ppo_cancel", "imbalance_tilt_passive"] = 0.1
    passive = h1_verdict(frame, cfg)
    assert passive["h1_supported"] and passive["arms"]["ppo_cancel"]["signature"]["fill_role"] == "passive"


def test_attacker_config_file_loads_with_disjoint_seeds():
    sim, cfg = load_attacker_config(load_yaml("configs/attacker.yaml"))
    assert sim == SimulationConfig()
    assert [a.name for a in cfg.arms] == ["ppo_cancel", "ppo_no_cancel"]
    train = set(cfg.env.market_seeds)
    assert train.isdisjoint(cfg.eval_seeds) and train.isdisjoint(cfg.detector_seeds)
    with pytest.raises(ValueError):
        AttackerExperimentConfig(eval_seeds=[100_000])


def test_sampled_h1_recheck_config_matches_the_original_run():
    _, base = load_attacker_config(load_yaml("configs/attacker.yaml"))
    _, sampled = load_attacker_config(load_yaml("configs/attacker_sampled.yaml"))
    assert base.eval_action == "deterministic" and base.policy_dir is None
    assert sampled.eval_action == "sampled" and sampled.policy_dir == "results/attackers/default/policies"
    # Same seeds, env, arms and reference spoofer: only the action mode and the run folder differ.
    same = ("eval_seeds", "detector_seeds", "env", "arms", "train_seeds", "reference_spoofer")
    assert all(getattr(base, k) == getattr(sampled, k) for k in same)
    with pytest.raises(ValueError):
        AttackerExperimentConfig(eval_action="greedy")


def test_policy_rollouts_sampled_are_reproducible_and_differ_from_deterministic(tmp_path):
    from stable_baselines3 import PPO

    from src.evaluation.attacker_eval import rollout_policy, run_experiment

    PPO("MlpPolicy", _env(), n_steps=64, batch_size=32, seed=1, device="cpu").save(tmp_path / "p.zip")
    path, sim = str(tmp_path / "p.zip"), SimulationConfig()
    s1, a1, _ = rollout_policy(path, SHORT, sim, 7, sampled=True)
    s2, a2, _ = rollout_policy(path, SHORT, sim, 7, sampled=True)
    d, ad, _ = rollout_policy(path, SHORT, sim, 7)

    def mine(r, acc):
        return r.events[r.events["account_id"] == acc].reset_index(drop=True)

    pd.testing.assert_frame_equal(mine(s1, a1), mine(s2, a2))
    assert not mine(s1, a1).equals(mine(d, ad))
    with pytest.raises(ValueError):  # policies trained elsewhere are evaluated, never retrained
        run_experiment(sim, AttackerExperimentConfig(policy_dir=str(tmp_path), output_dir=str(tmp_path)), "all")

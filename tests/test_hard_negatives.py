"""Benign agents that amend orders (the layering-shortcut fix), harder validation episodes and the shortcut scan."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src.attackers.scripted import LayeringConfig, SpooferConfig
from src.defender.episodes import (
    HELDOUT_REGIME_DIMENSIONS,
    EpisodeConfig,
    plan_episode,
    run_episode,
    sample_attacker_config,
    sample_subtle_attacker_config,
)
from src.evaluation.defender_benchmark import SHORTCUT_AUPRC, BenchmarkConfig, SplitConfig, single_feature_scan
from src.simulator.agents.institutional import (
    ExecutionAlgoAgent,
    ExecutionAlgoConfig,
    LargePassiveConfig,
    LargePassiveTrader,
    ModifyingMarketMaker,
)
from src.simulator.agents.market_maker import MarketMakerAgent
from src.simulator.config import MarketMakerConfig, SimulationConfig
from src.simulator.market import Market


@pytest.fixture(scope="module")
def amenders():
    m = Market(dataclasses.replace(SimulationConfig(seed=33), duration_s=900.0))
    agents = {
        "mm": ModifyingMarketMaker("mm", m.new_rng(), m.exchange, MarketMakerConfig(wake_mean_s=1.0, num_levels=3)),
        "algo": ExecutionAlgoAgent("algo", m.new_rng(), m.exchange,
                                   ExecutionAlgoConfig(start_s=30, repeg_with_modify=True)),
        "large": LargePassiveTrader("large", m.new_rng(), m.exchange,
                                    LargePassiveConfig(start_s=30, wake_mean_s=5, reprice_ticks=1,
                                                       lifetime_median_s=600, repeg_with_modify=True)),
    }
    for a in agents.values():
        m.add_agent(a)
    return agents, m.run()


def _events(result, name):
    acc = int(result.agents.loc[result.agents["name"] == name, "account_id"].iloc[0])
    return result.events[result.events["account_id"] == acc]


def test_benign_amenders_modify_orders(amenders):
    agents, result = amenders
    for name in ("mm", "algo", "large"):
        ev = _events(result, name)
        assert (ev["event_type"] == "MODIFY").sum() >= 1, name
        assert not agents[name].manipulative
    mm, algo = _events(result, "mm"), _events(result, "algo")
    assert (mm["event_type"] == "MODIFY").sum() > (mm["event_type"] == "CANCEL").sum()
    assert (algo["event_type"] == "MODIFY").sum() >= 10  # amends instead of cancel-replace
    assert agents["algo"].volume_traded > 0
    # The amending market maker keeps a ladder of at most num_levels quotes a side and never trades with itself.
    assert len(agents["mm"].open_orders) <= 2 * agents["mm"].cfg.num_levels
    tr = result.trades
    acc = int(result.agents.loc[result.agents["name"] == "mm", "account_id"].iloc[0])
    assert not ((tr["maker_account_id"] == acc) & (tr["taker_account_id"] == acc)).any()
    assert agents["mm"].agent_type == "market_maker"


def test_benign_modify_prob_controls_the_hard_negatives():
    def kinds(prob: float) -> list[bool]:
        cfg = EpisodeConfig(attacker_types=[], extra_market_makers=[2, 2], large_passive=[3, 3],
                            execution_algos=[3, 3], benign_modify_prob=prob)
        flags = []
        for _, cls, c in plan_episode(7, cfg):
            if cls in (MarketMakerAgent, ModifyingMarketMaker):
                flags.append(cls is ModifyingMarketMaker)
            elif isinstance(c, (LargePassiveConfig, ExecutionAlgoConfig)):
                flags.append(c.repeg_with_modify)
        return flags

    assert len(kinds(0.0)) == 8 and not any(kinds(0.0))
    assert all(kinds(1.0))
    mixed = [f for seed in range(20) for f in kinds(0.5)]
    assert 0.2 < np.mean(mixed) < 0.8
    with pytest.raises(ValueError):
        EpisodeConfig(benign_modify_prob=1.5)


def test_subtle_attackers_stay_inside_the_training_ranges():
    rng = np.random.default_rng(0)
    for _ in range(200):
        for kind in ("spoofer", "layering"):
            c = sample_subtle_attacker_config(kind, rng, 100.0)
            for dim, (train, held) in HELDOUT_REGIME_DIMENSIONS[kind].items():
                v = getattr(c, dim)
                assert train[0] <= v <= train[1], (kind, dim, v)
                assert not held[0] <= v <= held[1], (kind, dim, v)
            if kind == "spoofer":
                assert isinstance(c, SpooferConfig) and 200 <= c.bait_size <= 2_000 and c.bait_levels <= 2
                assert 0.2 <= c.bait_prob <= 0.6
            else:
                assert isinstance(c, LayeringConfig) and 100 <= c.layer_size <= 800 and 0.2 <= c.layer_prob <= 0.6
    with pytest.raises(ValueError):
        EpisodeConfig(subtle_attacker_prob=0.5, param_regime="heldout")


def test_attacker_start_window_and_split_overrides():
    cfg = EpisodeConfig(attacker_types=["spoofer"], zero_attacker_prob=0.0, attacker_start_min_s=1_000.0,
                        attacker_start_max_s=1_200.0, subtle_attacker_prob=1.0)
    for seed in range(10):
        attackers = [c for name, _, c in plan_episode(seed, cfg) if name.startswith("spoofer")]
        assert attackers and all(1_000.0 <= c.start_s <= 1_200.0 and c.period_s >= 45 for c in attackers)
    base = EpisodeConfig()
    sp = SplitConfig("val", 0, 2, episode={"subtle_attacker_prob": 0.5, "periodic_traders": [1, 3]})
    ep = sp.episode_config(base)
    assert ep.subtle_attacker_prob == 0.5 and ep.periodic_traders == [1, 3] and ep.attacker_types == sp.attacker_types
    with pytest.raises(KeyError):
        SplitConfig("val", 0, 1, episode={"nope": 1}).episode_config(base)
    with pytest.raises(ValueError):
        SplitConfig("val", 0, 1, episode={"attacker_types": ["spoofer"]}).episode_config(base)
    with pytest.raises(ValueError):
        BenchmarkConfig(splits=[SplitConfig("train", 0, 1), SplitConfig("val", 1, 1, episode={"duration_s": 900.0})])


def test_default_attacker_sampling_is_unchanged_by_the_new_options():
    a = sample_attacker_config("spoofer", np.random.default_rng(3), 10.0)
    b = sample_attacker_config("spoofer", np.random.default_rng(3), 10.0)
    assert a == b


def test_single_feature_scan_flags_a_feature_that_identifies_one_type():
    rng = np.random.default_rng(0)
    n_benign = 400
    frame = pd.DataFrame({
        "split": "test",
        "label": [1] * 10 + [0] * n_benign,
        "agent_type": ["layering"] * 5 + ["spoofer"] * 5 + ["noise"] * n_benign,
        "f_shortcut": np.r_[np.full(5, 10.0), rng.uniform(0, 1, 5), rng.uniform(0, 1, n_benign)],
        "f_low": np.r_[rng.uniform(0, 1, 5), np.full(5, -10.0), rng.uniform(0, 1, n_benign)],
        "f_noise": rng.normal(size=10 + n_benign),
    })
    scan = single_feature_scan(frame, ["test"], features=("f_shortcut", "f_low", "f_noise"))
    flagged = {(r.attacker_type, r.feature) for r in scan[scan["identifies"]].itertuples()}
    assert flagged == {("layering", "f_shortcut"), ("spoofer", "f_low")}
    low = scan[(scan["attacker_type"] == "spoofer") & (scan["feature"] == "f_low")].iloc[0]
    assert low["direction"] == "low" and low["positives"] == 5


@pytest.mark.slow
def test_modify_counts_alone_do_not_separate_layering_from_benign_accounts():
    rows = []
    for seed in (101, 102, 103, 104):
        res = run_episode(seed, EpisodeConfig(attacker_types=["layering"], zero_attacker_prob=0.0, max_attackers=2))
        ev = res.events
        mods = ev[ev["event_type"].astype(str) == "MODIFY"].groupby("account_id").size()
        a = res.agents.set_index("account_id")
        rows.append(pd.DataFrame({"type": a["agent_type"], "y": a["manipulative"].astype(int), "mods": mods}))
    d = pd.concat(rows).fillna({"mods": 0})
    layering, benign = d[d["type"] == "layering"], d[d["y"] == 0]
    assert len(layering) >= 4 and (layering["mods"] > 0).all()
    assert (benign["type"] != "layering").all() and (benign["mods"] > 0).sum() >= 4  # benign accounts amend too
    assert (benign["mods"] >= layering["mods"].median()).sum() >= 2  # some benign accounts amend more
    y = np.r_[np.ones(len(layering)), np.zeros(len(benign))]
    assert average_precision_score(y, np.r_[layering["mods"], benign["mods"]]) < SHORTCUT_AUPRC


def test_intermittent_attackers_bait_only_in_some_cycles():
    from src.attackers.scripted import LayeringAgent, ScriptedSpoofer

    m = Market(dataclasses.replace(SimulationConfig(seed=5), duration_s=900.0))
    agents = {
        "never": ScriptedSpoofer("never", m.new_rng(), m.exchange,
                                 SpooferConfig(start_s=30, period_s=20, bait_prob=0.0)),
        "half": ScriptedSpoofer("half", m.new_rng(), m.exchange, SpooferConfig(start_s=30, period_s=20, bait_prob=0.5)),
        "always": ScriptedSpoofer("always", m.new_rng(), m.exchange, SpooferConfig(start_s=30, period_s=20)),
        "layer_half": LayeringAgent("layer_half", m.new_rng(), m.exchange,
                                    LayeringConfig(start_s=30, period_s=30, layer_prob=0.5)),
    }
    for a in agents.values():
        m.add_agent(a)
    result = m.run()
    cycles = len({t for t, *_ in agents["always"].executions})  # one market order per cycle, maybe several fills
    per_cycle = agents["always"].cfg.bait_levels * agents["always"].cfg.bait_size
    assert cycles >= 30 and agents["always"].bait_placed == cycles * per_cycle
    assert agents["never"].bait_placed == 0 and agents["never"].manipulative  # still the attacker label
    assert 0.2 * cycles * per_cycle < agents["half"].bait_placed < 0.8 * cycles * per_cycle
    lay = agents["layer_half"]
    full = lay.num_trades * lay.cfg.num_layers * lay.cfg.layer_size
    assert lay.num_trades >= 20 and 0.2 * full < lay.bait_placed < 0.8 * full
    assert len(result.trades) > 0
    with pytest.raises(ValueError):
        ScriptedSpoofer("x", m.new_rng(), m.exchange, SpooferConfig(bait_prob=1.5))


def test_val_split_config_is_harder_but_uses_only_seen_types_and_val_seeds():
    from src.evaluation.defender_benchmark import load_benchmark_config
    from src.utils.io import load_yaml

    _, bench = load_benchmark_config(load_yaml("configs/defender.yaml"))
    sp = {s.name: s for s in bench.splits}
    val = sp["val"].episode_config(bench.episode)
    assert set(sp["val"].attacker_types) == set(sp["train"].attacker_types)
    assert set(sp["val"].attacker_types).isdisjoint(sp["test_heldout"].attacker_types)
    assert val.subtle_attacker_prob > 0 and val.param_regime == "train"
    lo, hi = val.attacker_start_window
    assert lo > bench.episode.inject_start_max_s and hi < bench.episode.duration_s
    for name in ("train", "test", "test_heldout"):  # only val is harder
        assert sp[name].episode_config(bench.episode).subtle_attacker_prob == 0.0

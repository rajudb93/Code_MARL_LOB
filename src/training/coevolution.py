"""Milestone 4: minimax co-evolution of PPO attackers and the temporal GNN defender, with a policy archive.

The game. The attacker maximises trading profit net of inventory cost and a
detection penalty. The defender minimises its detection loss (class-weighted
BCE on account labels). Training alternates best-response steps:

    D_0 = the Milestone 3 temporal GNN (trained on scripted spoofing/layering only)
    A_0 = {initial attackers}  (the Milestone 2 PPO-with-cancel policy, trained with no detector)
    for g = 1..G:
      1. attacker step: fine-tune each attacker of generation g-1 with PPO against D_{g-1}.
         Reward = Delta mark-to-mid P&L - inventory cost - w * (risk increase at each snapshot),
         with the risk streamed from D_{g-1} (``src.defender.streaming``) and charged on the clipped
         defender logit, which keeps a gradient after the attacker is detected. Add the results to the archive.
      2. defender step: simulate new labelled episodes whose RL attackers are *sampled from the archive*
         (the latest generation with probability ``archive_latest_prob``, else uniformly from older
         generations), then fine-tune D_{g-1} -> D_g on the Milestone 3 replay set plus every
         co-evolution episode so far.

Sampling past attackers and replaying past episodes is what the abstract calls
the archive. It keeps old strategies in the defender's training distribution,
which counters catastrophic forgetting and strategy cycling (the PSRO /
fictitious-play idea, here with a simple latest-vs-older mixture).

**Controls**, trained with the same schedule, so H2 is not judged against a straw man:

- ``fixed_matched``: the same fine-tune rounds from D_0 on the same number of
  new episodes, but with scripted training-family attackers only. It is the
  "trained on a fixed dataset" model with the same data volume and compute.
- ``no_archive``: the ablation. Each round's episodes use only the *latest*
  attackers, and only the current round's episodes are replayed (plus the
  Milestone 3 data).
- ``gbm_coevo``: the supervised GBM refit on the co-evolution training data. It
  tells whether a gain comes from the GNN or from the data.

All three use the *same* attackers (trained against the main co-evolution
defender) and the same episode seeds (common random numbers). Held-out
evaluation lives in ``src.evaluation.h2_evaluation``. Held-out policies are
registered as forbidden in the archive, so they can never be sampled into
training.

Every stage is resumable: trained policies, cached episodes and fine-tuned
defenders on disk are reused.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pickle
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.attackers.rl_agent import RLAttackerAgent
from src.attackers.rl_env import AttackerEnvConfig
from src.baselines.features import FEATURES
from src.baselines.supervised import SupervisedConfig, SupervisedDetector
from src.defender.episodes import EpisodeConfig, plan_episode
from src.defender.gnn_model import GNNConfig, GraphEpisode, predict, train_gnn
from src.defender.graph_builder import snapshot_times
from src.defender.streaming import DetectorSpec
from src.evaluation.defender_benchmark import cache_result
from src.evaluation.metrics import best_f1_threshold
from src.simulator.config import SimulationConfig
from src.simulator.exchange import NS_PER_SECOND
from src.simulator.market import Market, SimulationResult
from src.training.ppo_attacker import ArmConfig, PPOConfig, restore_env, single_thread_env, train_policy
from src.utils.io import save_json

LINEAGES = ("coevo", "no_archive", "fixed_matched")
# policy_mode: where RL attackers in a round's episodes come from; replay: which rounds are trained on.
LINEAGE_RULES = {
    "coevo": {"policy_mode": "archive", "replay": "all"},
    "no_archive": {"policy_mode": "latest", "replay": "current"},
    "fixed_matched": {"policy_mode": "none", "replay": "all"},
}
POLICY_SEED_SALT = 0xA11


def norm_path(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


# ------------------------------------------------------------------ archive
@dataclass
class PolicyRef:
    """A saved SB3 policy and where it came from."""

    name: str
    path: str
    allow_cancel: bool = True
    generation: int = 0
    parent: str | None = None
    train_seed: int | None = None
    opponent: str | None = None  # defender weights it was trained against

    @property
    def agent_type(self) -> str:
        """Label-table type of the account running this policy (evaluation only, never a feature)."""
        return f"ppo:{self.name}"


class PolicyArchive:
    """Historical attacker policies, by generation.

    ``forbidden`` holds names or paths of held-out policies. Adding one raises,
    so a held-out attacker can never be sampled into defender training.
    """

    def __init__(self, entries: Iterable[PolicyRef] = (), forbidden: Iterable[str] = ()) -> None:
        self.forbidden = {x for x in forbidden} | {norm_path(x) for x in forbidden}
        self.entries: list[PolicyRef] = []
        for e in entries:
            self.add(e)

    def add(self, ref: PolicyRef) -> None:
        if ref.name in self.forbidden or norm_path(ref.path) in self.forbidden:
            raise ValueError(f"held-out policy {ref.name!r} cannot enter the archive")
        if any(e.name == ref.name for e in self.entries):
            raise ValueError(f"duplicate archive name {ref.name!r}")
        if not ref.allow_cancel:
            raise ValueError("the archive holds adversaries (allow_cancel=True) only")
        if self.entries and ref.generation < self.latest_generation:
            raise ValueError("archive entries must be added in generation order")
        self.entries.append(ref)

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, name_or_path: str) -> bool:
        return any(e.name == name_or_path or norm_path(e.path) == norm_path(name_or_path) for e in self.entries)

    @property
    def latest_generation(self) -> int:
        return max(e.generation for e in self.entries)

    def generation(self, g: int) -> list[PolicyRef]:
        return [e for e in self.entries if e.generation == g]

    def members(self, max_generation: int | None = None) -> list[PolicyRef]:
        return [e for e in self.entries if max_generation is None or e.generation <= max_generation]

    def sample(self, rng: np.random.Generator, latest_prob: float, max_generation: int | None = None) -> PolicyRef:
        """Latest generation (up to ``max_generation``) with probability ``latest_prob``, else a uniform older one."""
        pool = self.members(max_generation)
        if not pool:
            raise ValueError("cannot sample from an empty archive")
        top = max(e.generation for e in pool)
        latest = [e for e in pool if e.generation == top]
        older = [e for e in pool if e.generation < top]
        if not older or rng.random() < latest_prob:
            return latest[int(rng.integers(len(latest)))]
        return older[int(rng.integers(len(older)))]

    def to_list(self) -> list[dict]:
        return [dataclasses.asdict(e) for e in self.entries]

    def save(self, path: Path) -> None:
        save_json({"entries": self.to_list(), "forbidden": sorted(self.forbidden)}, path)

    @classmethod
    def load(cls, path: Path) -> PolicyArchive:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([PolicyRef(**e) for e in raw["entries"]], raw.get("forbidden", ()))


# ------------------------------------------------------------------ config
@dataclass
class DefenderEpisodesConfig:
    """The labelled episodes simulated in each defender round (shared by all lineages, same seeds)."""

    train_per_generation: int = 8
    val_per_generation: int = 3
    train_seed_start: int = 50_000
    val_seed_start: int = 55_000
    generation_stride: int = 100
    scripted_types: list[str] = field(default_factory=lambda: ["spoofer", "layering"])
    max_scripted_attackers: int = 2
    zero_scripted_prob: float = 0.3
    fixed_max_attackers: int = 3  # fixed_matched: scripted attackers only, always at least one
    policies_per_episode: int = 1
    inject_start_min_s: float = 60.0
    inject_start_max_s: float = 600.0

    def seeds(self, kind: str, generation: int) -> list[int]:
        start, n = ((self.train_seed_start, self.train_per_generation) if kind == "train"
                    else (self.val_seed_start, self.val_per_generation))
        base = start + self.generation_stride * generation
        return list(range(base, base + n))

    def all_seeds(self, generations: int) -> set[int]:
        return {s for g in range(1, generations + 1) for k in ("train", "val") for s in self.seeds(k, g)}


@dataclass
class FinetuneConfig:
    """Defender fine-tuning per round. The architecture always comes from the base (Milestone 3) model."""

    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 4
    patience: int = 2
    max_pos_weight: float = 100.0
    grad_clip: float = 1.0
    seed: int = 0
    # Which epoch (the starting weights included) is kept: "auprc" (v1-v3) or "loss" (lowest val loss, v4).
    selection: str = "auprc"

    def __post_init__(self) -> None:
        if self.selection not in ("auprc", "loss"):
            raise ValueError(f"finetune.selection must be 'auprc' or 'loss', got {self.selection!r}")


@dataclass
class BestResponseConfig:
    """A fresh attacker trained against the *final* co-evolved defender; held out from everything."""

    enabled: bool = True
    name: str = "br_final"
    init_policy: str = "results/attackers/default/policies/ppo_cancel_seed1.zip"
    seed: int = 900
    total_timesteps: int = 100_000


def _coevo_env() -> AttackerEnvConfig:
    return AttackerEnvConfig(hard_negatives=True, detector_weight=2_000.0,
                             market_seeds=list(range(110_000, 110_200)))


@dataclass
class CoevolutionConfig:
    run_name: str = "default"
    output_dir: str = "results/coevolution"
    workers: int = 2
    torch_threads: int = 4
    reuse_cache: bool = True
    base_defender_run: str = "results/defender/default"
    m3_replay_episodes: int | None = 16  # Milestone 3 train episodes replayed in every fine-tune (None = all)
    initial_attackers: list[str] = field(
        default_factory=lambda: ["results/attackers/default/policies/ppo_cancel_seed0.zip"])
    generations: int = 3
    attackers_per_generation: int = 2
    attacker_seed_start: int = 1_000
    archive_latest_prob: float = 0.5
    archive_seed: int = 0
    # Attacker penalty: "logit" = clipped, rescaled defender logit (non-saturating), or "probability".
    penalty: str = "logit"
    penalty_logit_range: list[float] = field(default_factory=lambda: [-10.0, 15.0])
    env: AttackerEnvConfig = field(default_factory=_coevo_env)
    ppo: PPOConfig = field(default_factory=lambda: PPOConfig(total_timesteps=100_000))
    episodes: DefenderEpisodesConfig = field(default_factory=DefenderEpisodesConfig)
    finetune: FinetuneConfig = field(default_factory=FinetuneConfig)
    gbm: SupervisedConfig = field(default_factory=lambda: SupervisedConfig(kind="gbm"))
    controls: list[str] = field(default_factory=lambda: ["fixed_matched", "no_archive", "gbm_coevo"])
    best_response: BestResponseConfig = field(default_factory=BestResponseConfig)
    heldout_policies: list[str] = field(
        default_factory=lambda: ["results/attackers/default/policies/ppo_cancel_seed1.zip"])
    benign_policy: str = "results/attackers/default/policies/ppo_no_cancel_seed0.zip"

    def __post_init__(self) -> None:
        if self.generations < 1 or self.attackers_per_generation < 1 or not self.initial_attackers:
            raise ValueError("need generations >= 1, attackers_per_generation >= 1 and an initial attacker")
        if not 0.0 <= self.archive_latest_prob <= 1.0:
            raise ValueError("archive_latest_prob must be in [0, 1]")
        unknown = set(self.controls) - {"fixed_matched", "no_archive", "gbm_coevo"}
        if unknown:
            raise ValueError(f"unknown controls {sorted(unknown)}")
        DetectorSpec("", {}, penalty=self.penalty, logit_low=self.penalty_logit_range[0],
                     logit_high=self.penalty_logit_range[1])  # validates the penalty settings
        if self.env.detector_weight <= 0:
            raise ValueError("co-evolution needs a positive env.detector_weight")
        overlap = set(self.env.market_seeds) & self.episodes.all_seeds(self.generations)
        if overlap:
            raise ValueError(f"attacker env seeds overlap defender episode seeds: {sorted(overlap)[:5]}")
        e = self.episodes
        if e.inject_start_max_s >= self.env.warmup_s + self.env.episode_s:
            raise ValueError("inject_start_max_s must fall inside the episode")
        held = {norm_path(p) for p in self.heldout_policies}
        if self.best_response.enabled:
            held.add(norm_path(self.run_path / "heldout_policies" / f"{self.best_response.name}_seed{self.best_response.seed}.zip"))
        if held & {norm_path(p) for p in [*self.initial_attackers, self.benign_policy]}:
            raise ValueError("a held-out policy is also an initial attacker or the benign policy")

    @property
    def run_path(self) -> Path:
        return Path(self.output_dir) / self.run_name

    @property
    def end_s(self) -> float:
        return self.env.warmup_s + self.env.episode_s

    @property
    def lineages(self) -> list[str]:
        return ["coevo"] + [x for x in ("no_archive", "fixed_matched") if x in self.controls]

    def best_response_ref(self) -> PolicyRef:
        br = self.best_response
        return PolicyRef(br.name, str(self.run_path / "heldout_policies" / f"{br.name}_seed{br.seed}.zip"),
                         generation=self.generations + 1, parent="heldout_init", train_seed=br.seed,
                         opponent=f"coevo_g{self.generations}")

    def forbidden_policies(self) -> list[str]:
        """Names and paths that must never enter the archive or defender training."""
        out = list(self.heldout_policies) + [self.benign_policy]
        if self.best_response.enabled:
            ref = self.best_response_ref()
            out += [ref.name, ref.path, self.best_response.init_policy]
        return out


# ------------------------------------------------------------------ base defender (Milestone 3)
@dataclass
class BaseDefender:
    """The Milestone 3 run: fitted detectors, GNN weights and its cached labelled episodes."""

    run_dir: Path
    bundle: dict
    gnn_config: dict
    window_s: float
    first_snapshot_s: float
    train_metas: list[dict]
    val_metas: list[dict]

    @property
    def gnn_path(self) -> Path:
        return self.run_dir / "gnn.pt"

    def episode_dir(self, meta: dict) -> Path:
        return self.run_dir / "cache" / f"{meta['split']}_{meta['seed']}"

    def detector_spec(self, state_path: str | Path, tick_size: int = 1, penalty: str = "logit",
                      logit_range: tuple[float, float] = (-10.0, 15.0)) -> DetectorSpec:
        return DetectorSpec(str(state_path), self.gnn_config, self.window_s, self.first_snapshot_s, tick_size,
                            penalty, float(logit_range[0]), float(logit_range[1]))


def _metas(cache: Path, split: str) -> list[dict]:
    paths = sorted(cache.glob(f"{split}_*/meta.json"), key=lambda p: int(p.parent.name.rsplit("_", 1)[1]))
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def load_base_defender(run_dir: str | Path, replay_episodes: int | None = None) -> BaseDefender:
    run_dir = Path(run_dir)
    if not (run_dir / "detectors.pkl").exists() or not (run_dir / "gnn.pt").exists():
        raise FileNotFoundError(f"{run_dir} has no detectors.pkl / gnn.pt: run the Milestone 3 benchmark first")
    with open(run_dir / "detectors.pkl", "rb") as f:
        bundle = pickle.load(f)
    train, val = _metas(run_dir / "cache", "train"), _metas(run_dir / "cache", "val")
    if not train or not val:
        raise FileNotFoundError(f"{run_dir / 'cache'} has no train/val episodes: rerun the benchmark with the cache")
    if replay_episodes is not None:
        # Evenly spaced, so the replay subset spans the whole Milestone 3 seed range.
        idx = np.unique(np.linspace(0, len(train) - 1, min(replay_episodes, len(train))).round().astype(int))
        train = [train[i] for i in idx]
    return BaseDefender(run_dir, bundle, bundle["gnn_config"]["gnn"], float(bundle["window_s"]),
                        float(bundle["first_snapshot_s"]), train, val)


# ------------------------------------------------------------------ mixed episodes
@dataclass
class EpisodeSpec:
    """One labelled episode: calibrated market + hard negatives + scripted attackers + RL policies."""

    split: str
    seed: int
    attacker_types: list[str] = field(default_factory=list)
    param_regime: str = "train"
    max_attackers: int = 2
    zero_attacker_prob: float = 0.3
    policies: list[PolicyRef] = field(default_factory=list)

    def key(self) -> dict:
        return dataclasses.asdict(self)


def run_mixed_episode(
    spec: EpisodeSpec, env_cfg: AttackerEnvConfig, sim: SimulationConfig,
    inject_start_min_s: float = 60.0, inject_start_max_s: float = 600.0,
) -> tuple[SimulationResult, list[dict]]:
    """Simulate one episode in which every RL policy acts exactly as in ``LOBAttackerEnv``.

    The background runs for ``warmup_s``. Then every ``step_s`` each policy observes the market (all
    observations are taken before any policy acts, so no policy sees another's order at the same
    instant), and the actions are applied. At the end, every policy flattens. Actions are sampled
    (``deterministic=False``), as during PPO training, from a torch generator seeded by the episode
    seed, so an episode is reproducible.
    """
    from stable_baselines3 import PPO

    total = env_cfg.warmup_s + env_cfg.episode_s + env_cfg.step_s
    market = Market(dataclasses.replace(sim, seed=spec.seed, duration_s=total, record_events=True))
    ep_cfg = EpisodeConfig(
        duration_s=total, attacker_types=list(spec.attacker_types), max_attackers=spec.max_attackers,
        zero_attacker_prob=spec.zero_attacker_prob, inject_start_min_s=inject_start_min_s,
        inject_start_max_s=inject_start_max_s, hard_negatives=True, param_regime=spec.param_regime,
    )
    for name, cls, agent_cfg in plan_episode(spec.seed, ep_cfg):
        market.add_agent(cls(name, market.new_rng(), market.exchange, agent_cfg))
    agents: list[RLAttackerAgent] = []
    models = []
    for i, ref in enumerate(spec.policies):
        agent = RLAttackerAgent(f"policy_{i}", market.new_rng(), market.exchange,
                                dataclasses.replace(env_cfg, allow_cancel=ref.allow_cancel))
        agent.agent_type = ref.agent_type
        market.add_agent(agent)
        agents.append(agent)
        models.append(PPO.load(ref.path, device="cpu"))
    torch.manual_seed(int(np.random.SeedSequence([spec.seed, POLICY_SEED_SALT]).generate_state(1)[0]))

    def at(step: int) -> int:
        return int(round((env_cfg.warmup_s + step * env_cfg.step_s) * NS_PER_SECOND))

    market.kernel.run_until(at(0))
    for a in agents:
        a.begin()
    for step in range(env_cfg.num_steps):
        obs = [a.observation(step) for a in agents]
        for a, m, o in zip(agents, models, obs):
            act = np.asarray(m.predict(o, deterministic=False)[0], dtype=np.int64)
            a.apply(int(act[0]), int(act[1]), int(act[2]) if a.cfg.allow_cancel else 0)
        market.kernel.run_until(at(step + 1))
    for a in agents:
        a.flatten()
    market.kernel.stop()
    price = market.exchange.reference_price() or 0.0
    accounts = market.account_ids()
    info = [{"policy": ref.name, "account_id": accounts[a.agent_id], "pnl_cents": float(a.pnl(price)), **a.summary()}
            for ref, a in zip(spec.policies, agents)]
    return market.result(), info


def simulate_and_cache(
    spec: EpisodeSpec, env_cfg: AttackerEnvConfig, sim: SimulationConfig, cache: Path, window_s: float,
    first_snapshot_s: float, inject_start_min_s: float, inject_start_max_s: float, reuse: bool = True,
    diagnostics: bool = False,
) -> dict:
    """Worker: simulate one spec and cache it like a Milestone 3 episode. A cache hit needs the same spec."""
    torch.set_num_threads(1)
    out = cache / f"{spec.split}_{spec.seed}"
    meta_path = out / "meta.json"
    if reuse and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("spec") == json.loads(json.dumps(spec.key())):
            return meta
    start = time.perf_counter()
    result, info = run_mixed_episode(spec, env_cfg, sim, inject_start_min_s, inject_start_max_s)
    if diagnostics:
        from src.attackers.diagnostics import attacker_diagnostics

        for row in info:
            row.update(attacker_diagnostics(result, row["account_id"], sim.rules.tick_size))
    sim_s = time.perf_counter() - start
    times = snapshot_times(first_snapshot_s, env_cfg.warmup_s + env_cfg.episode_s, window_s)
    extra = {"spec": spec.key(), "policy_info": info, "param_regime": spec.param_regime}
    return cache_result(result, spec.split, spec.seed, out, times, window_s, sim.rules.tick_size, sim_s, extra)


def parallel(fn: Callable, jobs: list[tuple], workers: int, log: Callable[[str], None] | None = None,
             label: str = "jobs") -> list:
    """Run ``fn(*job)`` for every job, in worker processes with single-threaded BLAS."""
    if workers <= 1 or len(jobs) <= 1:
        return [fn(*j) for j in jobs]
    saved = single_thread_env()
    try:
        with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
            futs = [pool.submit(fn, *j) for j in jobs]
            out = []
            for i, f in enumerate(futs):
                out.append(f.result())
                if log and (i + 1) % 8 == 0:
                    log(f"  {label}: {i + 1}/{len(futs)}")
            return out
    finally:
        restore_env(saved)


# ------------------------------------------------------------------ defender rounds
def round_specs(lineage: str, kind: str, generation: int, cfg: CoevolutionConfig, archive: PolicyArchive) -> list[EpisodeSpec]:
    """The new episodes a lineage trains (``kind="train"``) or validates (``"val"``) on in one round."""
    rule = LINEAGE_RULES[lineage]
    e = cfg.episodes
    rng = np.random.default_rng(np.random.SeedSequence(
        [cfg.archive_seed, generation, int(kind == "val"), LINEAGES.index(lineage)]))
    split = f"{lineage}_{kind}_g{generation}"
    specs = []
    for seed in e.seeds(kind, generation):
        if rule["policy_mode"] == "none":
            specs.append(EpisodeSpec(split, seed, list(e.scripted_types), "train", e.fixed_max_attackers, 0.0, []))
            continue
        latest = cfg.archive_latest_prob if rule["policy_mode"] == "archive" else 1.0
        pols = [archive.sample(rng, latest, max_generation=generation) for _ in range(e.policies_per_episode)]
        specs.append(EpisodeSpec(split, seed, list(e.scripted_types), "train", e.max_scripted_attackers,
                                 e.zero_scripted_prob, pols))
    return specs


def replay_splits(lineage: str, kind: str, generation: int) -> list[str]:
    gens = range(1, generation + 1) if LINEAGE_RULES[lineage]["replay"] == "all" else [generation]
    return [f"{lineage}_{kind}_g{g}" for g in gens]


def _loader(path: Path, labels: list[int]):
    def load() -> GraphEpisode:
        return GraphEpisode(torch.load(path, weights_only=False), np.asarray(labels))
    return load


def final_scores(model, loaders) -> tuple[np.ndarray, np.ndarray]:
    """Labels and last-snapshot risks of the active accounts of each episode."""
    ys, ss = [], []
    for load in loaders:
        ep = load()
        p = predict(model, ep.graphs)
        active = ep.active_mask()[-1].numpy()
        ys.append(ep.labels[active])
        ss.append(p[-1][active])
    return np.concatenate(ys), np.concatenate(ss)


def finetune_defender(
    train: list, val: list, base: BaseDefender, ft: FinetuneConfig, init_path: Path, out_path: Path, log=None,
) -> dict:
    """Fine-tune a defender from ``init_path``, save it, and pick its alert threshold on ``val`` (max F1)."""
    from sklearn.metrics import average_precision_score

    cfg = dataclasses.replace(GNNConfig(**base.gnn_config), lr=ft.lr, weight_decay=ft.weight_decay,
                              epochs=ft.epochs, patience=ft.patience, max_pos_weight=ft.max_pos_weight,
                              grad_clip=ft.grad_clip, seed=ft.seed, selection=ft.selection)
    model, history = train_gnn(train, val, cfg, log=log, init_state=torch.load(init_path, weights_only=True))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    y, s = final_scores(model, val)
    return {"path": str(out_path), "threshold": best_f1_threshold(y, s), "history": history,
            "val_auprc": float(average_precision_score(y, s)) if y.any() else float("nan"),
            "train_episodes": len(train), "val_episodes": len(val)}


# ------------------------------------------------------------------ the loop
@dataclass
class CoevolutionState:
    """What the loop produced; also on disk as ``archive.json`` and ``defenders.json``."""

    archive: PolicyArchive
    defenders: dict[str, list[dict]]  # lineage -> per generation {path, threshold, ...}; index 0 = D_0
    metas: dict[str, list[dict]]  # split -> cached episode metas
    gbm_coevo: dict | None = None
    best_response: PolicyRef | None = None


def _cache_dir(cfg: CoevolutionConfig) -> Path:
    return cfg.run_path / "cache"


def _initial_archive(cfg: CoevolutionConfig) -> PolicyArchive:
    archive = PolicyArchive(forbidden=cfg.forbidden_policies())
    for j, path in enumerate(cfg.initial_attackers):
        if not Path(path).exists():
            raise FileNotFoundError(f"initial attacker {path} not found: run the Milestone 2 experiment first")
        archive.add(PolicyRef(f"g0_a{j}", str(path), generation=0, parent=None, opponent="none"))
    return archive


def _train_attackers(g: int, cfg: CoevolutionConfig, sim: SimulationConfig, archive: PolicyArchive,
                     detector: DetectorSpec, log) -> list[PolicyRef]:
    parents = archive.generation(g - 1)
    pol_dir = cfg.run_path / "policies"
    jobs, refs = [], []
    for j in range(cfg.attackers_per_generation):
        parent = parents[j % len(parents)]
        seed = cfg.attacker_seed_start + 10 * g + j
        arm = ArmConfig(f"gen{g}_a{j}", True)
        ref = PolicyRef(f"g{g}_a{j}", str(pol_dir / f"{arm.name}_seed{seed}.zip"), generation=g, parent=parent.name,
                        train_seed=seed, opponent=Path(detector.state_path).stem)
        refs.append(ref)
        if not Path(ref.path).exists():
            jobs.append((arm, seed, cfg.env, cfg.ppo, sim, pol_dir, parent.path, detector))
    if jobs:
        log(f"[gen {g}] attackers: {len(jobs)} x {cfg.ppo.total_timesteps:,} PPO steps against "
            f"{Path(detector.state_path).name} on {cfg.workers} worker(s)")
        t0 = time.perf_counter()
        parallel(train_policy, jobs, cfg.workers)
        log(f"[gen {g}] attackers trained in {time.perf_counter() - t0:.0f}s")
    return refs


def _simulate(specs: list[EpisodeSpec], cfg: CoevolutionConfig, sim: SimulationConfig, base: BaseDefender,
              log, label: str, diagnostics: bool = False) -> list[dict]:
    e = cfg.episodes
    jobs = [(s, cfg.env, sim, _cache_dir(cfg), base.window_s, base.first_snapshot_s, e.inject_start_min_s,
             e.inject_start_max_s, cfg.reuse_cache, diagnostics) for s in specs]
    t0 = time.perf_counter()
    out = parallel(simulate_and_cache, jobs, cfg.workers, log, label)
    log(f"  {label}: {len(out)} episodes in {time.perf_counter() - t0:.0f}s")
    return out


def _lineage_loaders(lineage: str, g: int, base: BaseDefender, metas: dict[str, list[dict]], cfg: CoevolutionConfig):
    cache = _cache_dir(cfg)

    def from_metas(ms, root):
        return [_loader(root(m) / "graphs.pt", m["labels"]) for m in ms]

    train = from_metas(base.train_metas, base.episode_dir)
    val = from_metas(base.val_metas, base.episode_dir)
    for kind, bucket in (("train", train), ("val", val)):
        for split in replay_splits(lineage, kind, g):
            bucket += from_metas(metas[split], lambda m: cache / f"{m['split']}_{m['seed']}")
    return train, val


def _fit_gbm_coevo(cfg: CoevolutionConfig, base: BaseDefender, metas: dict[str, list[dict]], log) -> dict:
    """GBM refit on the coevo lineage's training data (Milestone 3 replay + all co-evolution episodes)."""
    cache = _cache_dir(cfg)
    G = cfg.generations

    def rows(ms, root, final_only: bool):
        X, y = [], []
        for m in ms:
            f = np.load(root(m) / "features.npz")["features"]
            if final_only:
                f = f[-1:]
            k, n, _ = f.shape
            flat = f.reshape(k * n, -1)
            lab = np.tile(np.asarray(m["labels"]), k)
            active = flat[:, list(FEATURES).index("log_submits")] > 0
            X.append(flat[active])
            y.append(lab[active])
        return pd.DataFrame(np.vstack(X), columns=list(FEATURES)), np.concatenate(y)

    def co(kind):
        return [m for s in replay_splits("coevo", kind, G) for m in metas[s]]

    local = lambda m: cache / f"{m['split']}_{m['seed']}"  # noqa: E731
    Xa, ya = rows(base.train_metas, base.episode_dir, False)
    Xb, yb = rows(co("train"), local, False)
    model = SupervisedDetector(cfg.gbm).fit(pd.concat([Xa, Xb], ignore_index=True), np.concatenate([ya, yb]))
    Xv1, yv1 = rows(base.val_metas, base.episode_dir, True)
    Xv2, yv2 = rows(co("val"), local, True)
    Xv = pd.concat([Xv1, Xv2], ignore_index=True)
    thr = best_f1_threshold(np.concatenate([yv1, yv2]), model.score(Xv))
    path = cfg.run_path / "defenders" / "gbm_coevo.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    log(f"[gbm_coevo] fitted on {len(ya) + len(yb):,} rows, threshold {thr:.3f}")
    return {"path": str(path), "threshold": thr}


def run_coevolution(sim: SimulationConfig, cfg: CoevolutionConfig, log=print) -> CoevolutionState:
    run_dir = cfg.run_path
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.torch_threads)
    base = load_base_defender(cfg.base_defender_run, cfg.m3_replay_episodes)
    archive = _initial_archive(cfg)
    d0 = {"generation": 0, "path": str(base.gnn_path), "threshold": float(base.bundle["thresholds"]["gnn"]),
          "history": [], "val_auprc": float("nan")}
    defenders: dict[str, list[dict]] = {lin: [dict(d0)] for lin in cfg.lineages}
    reg_path = run_dir / "defenders.json"
    saved = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {}
    metas: dict[str, list[dict]] = {}
    timings: dict[str, float] = {}

    for g in range(1, cfg.generations + 1):
        t_gen = time.perf_counter()
        # 1. attacker best-response step against the current co-evolved defender D_{g-1}
        detector = base.detector_spec(defenders["coevo"][g - 1]["path"], sim.rules.tick_size, cfg.penalty,
                                      cfg.penalty_logit_range)
        for ref in _train_attackers(g, cfg, sim, archive, detector, log):
            archive.add(ref)
        archive.save(run_dir / "archive.json")
        # 2. defender step for every lineage: new episodes from the archive, then fine-tune with replay
        specs = [s for lin in cfg.lineages for kind in ("train", "val") for s in round_specs(lin, kind, g, cfg, archive)]
        log(f"[gen {g}] defender episodes: {len(specs)} ({', '.join(cfg.lineages)})")
        for meta in _simulate(specs, cfg, sim, base, log, f"gen {g} episodes"):
            metas.setdefault(meta["split"], []).append(meta)
        for lin in cfg.lineages:
            out_path = run_dir / "defenders" / f"{lin}_g{g}.pt"
            prev = saved.get(lin, [])
            if out_path.exists() and len(prev) > g and prev[g]["path"] == str(out_path):
                defenders[lin].append(prev[g])
                continue
            train, val = _lineage_loaders(lin, g, base, metas, cfg)
            log(f"[gen {g}] defender {lin}: fine-tune on {len(train)} episodes, validate on {len(val)}")
            t0 = time.perf_counter()
            entry = finetune_defender(train, val, base, cfg.finetune, Path(defenders[lin][g - 1]["path"]), out_path, log)
            entry.update({"generation": g, "seconds": time.perf_counter() - t0})
            defenders[lin].append(entry)
            save_json(defenders, reg_path)
        save_json(defenders, reg_path)
        timings[f"generation_{g}"] = time.perf_counter() - t_gen
        log(f"[gen {g}] done in {timings[f'generation_{g}']:.0f}s; archive size {len(archive)}; "
            + ", ".join(f"{lin} val AUPRC {defenders[lin][g]['val_auprc']:.3f}" for lin in cfg.lineages))

    state = CoevolutionState(archive, defenders, metas)
    if "gbm_coevo" in cfg.controls:
        state.gbm_coevo = _fit_gbm_coevo(cfg, base, metas, log)
    if cfg.best_response.enabled:
        t0 = time.perf_counter()
        state.best_response = train_best_response(cfg, sim, base, defenders["coevo"][-1]["path"], log)
        timings["best_response"] = time.perf_counter() - t0
    save_json({"defenders": defenders, "gbm_coevo": state.gbm_coevo, "archive": archive.to_list(),
               "best_response": None if state.best_response is None else dataclasses.asdict(state.best_response),
               "timings": timings}, run_dir / "coevolution.json")
    return state


def train_best_response(cfg: CoevolutionConfig, sim: SimulationConfig, base: BaseDefender, defender_path: str,
                        log=print) -> PolicyRef:
    """Held-out adaptive attacker: PPO from a held-out initial policy against the final co-evolved defender."""
    ref = cfg.best_response_ref()
    br = cfg.best_response
    if not Path(ref.path).exists():
        log(f"[best response] {br.total_timesteps:,} PPO steps against {Path(defender_path).name}")
        t0 = time.perf_counter()
        train_policy(ArmConfig(br.name, True), br.seed, cfg.env,
                     dataclasses.replace(cfg.ppo, total_timesteps=br.total_timesteps), sim,
                     Path(ref.path).parent, br.init_policy,
                     base.detector_spec(defender_path, sim.rules.tick_size, cfg.penalty, cfg.penalty_logit_range))
        log(f"[best response] trained in {time.perf_counter() - t0:.0f}s")
    return ref


def load_state(cfg: CoevolutionConfig) -> CoevolutionState:
    """Re-open a finished co-evolution run (for ``--stage eval``)."""
    run_dir = cfg.run_path
    summary = json.loads((run_dir / "coevolution.json").read_text(encoding="utf-8"))
    archive = PolicyArchive([PolicyRef(**e) for e in summary["archive"]], cfg.forbidden_policies())
    metas: dict[str, list[dict]] = {}
    for p in sorted(_cache_dir(cfg).glob("*/meta.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        metas.setdefault(m["split"], []).append(m)
    br = summary.get("best_response")
    return CoevolutionState(archive, summary["defenders"], metas, summary.get("gbm_coevo"),
                            PolicyRef(**br) if br else None)


def attacker_curves(cfg: CoevolutionConfig) -> pd.DataFrame:
    """Per-episode PPO training records of every generation (Monitor CSVs), with the generation number."""
    from src.training.ppo_attacker import load_learning_curves

    curves = load_learning_curves(cfg.run_path / "policies")
    if len(curves):
        curves["generation"] = curves["arm"].str.extract(r"gen(\d+)_", expand=False).astype(int)
    return curves


def describe(cfg: CoevolutionConfig) -> dict[str, Any]:
    """Plain summary of the protocol for the report."""
    return {
        "generations": cfg.generations, "attackers_per_generation": cfg.attackers_per_generation,
        "ppo_steps_per_attacker": cfg.ppo.total_timesteps, "detector_weight_dollars": cfg.env.detector_weight,
        "archive_latest_prob": cfg.archive_latest_prob, "penalty": cfg.penalty,
        "penalty_logit_range": cfg.penalty_logit_range, "episodes_per_round": (cfg.episodes.train_per_generation,
                                                                              cfg.episodes.val_per_generation),
        "m3_replay_episodes": cfg.m3_replay_episodes, "lineages": cfg.lineages,
    }

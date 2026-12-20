"""PPO training of attacker policies (Stable-Baselines3) in ``LOBAttackerEnv``.

Two arms share everything except the cancel action:

- ``ppo_cancel``: the full attacker. It may place, cancel and trade, so it
  *could* learn to spoof or layer.
- ``ppo_no_cancel``: the non-manipulative baseline. It can trade and post
  liquidity but never withdraw an order, so any profit it finds is ordinary
  short-horizon alpha or liquidity provision.

H1 asks whether the full attacker earns more than the baseline *through* the
spoofing signatures in ``src.attackers.diagnostics``.

Each (arm, training seed) run is independent and can go to its own worker
process. Each process steps ``n_envs`` environments sequentially
(``DummyVecEnv``) with single-threaded torch, which keeps memory low.
"""

from __future__ import annotations

import dataclasses
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.attackers.rl_env import AttackerEnvConfig, LOBAttackerEnv
from src.simulator.config import SimulationConfig


@dataclass
class PPOConfig:
    total_timesteps: int = 300_000
    n_envs: int = 4
    n_steps: int = 1_024
    batch_size: int = 256
    n_epochs: int = 10
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ent_coef: float = 0.01
    clip_range: float = 0.2
    net_arch: list[int] = field(default_factory=lambda: [64, 64])


@dataclass
class ArmConfig:
    name: str
    allow_cancel: bool


def default_arms() -> list[ArmConfig]:
    return [ArmConfig("ppo_cancel", True), ArmConfig("ppo_no_cancel", False)]


def train_policy(
    arm: ArmConfig, seed: int, env_cfg: AttackerEnvConfig, ppo: PPOConfig, sim: SimulationConfig, out_dir: Path,
    init_model: str | None = None, detector=None,
) -> dict:
    """Train one policy and save ``<arm>_seed<seed>.zip`` plus its per-episode monitor CSV.

    ``init_model`` warm-starts from a saved policy (co-evolution fine-tunes the previous generation).
    ``detector`` is a ``src.defender.streaming.DetectorSpec``: each env then gets its own streaming
    defender, and the reward pays ``env_cfg.detector_weight`` times the attacker's risk increments.
    """
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{arm.name}_seed{seed}"
    cfg = dataclasses.replace(env_cfg, allow_cancel=arm.allow_cancel, record_events=detector is not None)
    keywords = ("pnl_cents", "orders", "cancels", "fills") + (("detector_risk", "detector_score") if detector is not None else ())

    def make(i: int):
        def thunk():
            mon = None
            if detector is not None:
                from src.defender.streaming import StreamingGNNDetector

                mon = StreamingGNNDetector(detector)
            env = LOBAttackerEnv(cfg, sim, detector=mon)
            return Monitor(env, str(out_dir / f"{tag}_env{i}"), info_keywords=keywords)
        return thunk

    vec = DummyVecEnv([make(i) for i in range(ppo.n_envs)])
    vec.seed(seed)
    hyper = dict(n_steps=ppo.n_steps, batch_size=ppo.batch_size, n_epochs=ppo.n_epochs,
                 learning_rate=ppo.learning_rate, gamma=ppo.gamma, gae_lambda=ppo.gae_lambda, ent_coef=ppo.ent_coef,
                 clip_range=ppo.clip_range, seed=seed, verbose=0, device="cpu")
    if init_model is not None and PPO.load(init_model, device="cpu").observation_space.shape != vec.observation_space.shape:
        model = warm_start_widened(init_model, vec, hyper)
    elif init_model is not None:
        # Same network, fresh optimiser schedule. Hyper-parameters come from this run's PPOConfig.
        model = PPO.load(init_model, env=vec, custom_objects={"learning_rate": ppo.learning_rate,
                                                               "clip_range": ppo.clip_range}, **hyper)
    else:
        model = PPO("MlpPolicy", vec, policy_kwargs={"net_arch": list(ppo.net_arch)}, **hyper)
    start = time.perf_counter()
    model.learn(total_timesteps=ppo.total_timesteps)
    model.save(out_dir / f"{tag}.zip")
    vec.close()
    return {"arm": arm.name, "seed": seed, "wall_s": time.perf_counter() - start, "model": str(out_dir / f"{tag}.zip"),
            "init_model": init_model, "detector": None if detector is None else detector.state_path}


def warm_start_widened(init_model: str, vec, hyper: dict):
    """Warm start in an env whose observation *appends* features to the saved policy's observation.

    The input weights of the new features start at zero, so the new policy behaves exactly like the old one.
    """
    import torch
    from stable_baselines3 import PPO

    old = PPO.load(init_model, device="cpu")
    n_old, n_new = old.observation_space.shape[0], vec.observation_space.shape[0]
    if n_new <= n_old:
        raise ValueError(f"can only append observation features ({n_old} -> {n_new})")
    model = PPO("MlpPolicy", vec, policy_kwargs=old.policy_kwargs, **hyper)
    state, target = old.policy.state_dict(), model.policy.state_dict()
    for name, weight in state.items():
        if weight.shape != target[name].shape:
            wide = torch.zeros_like(target[name])
            wide[:, :n_old] = weight
            state[name] = wide
    model.policy.load_state_dict(state)
    return model


def load_learning_curves(out_dir: Path) -> pd.DataFrame:
    """All Monitor episode records: arm, seed, env, episode index, return, pnl."""
    rows = []
    for path in sorted(out_dir.glob("*_env*.monitor.csv")):
        tag, env = path.name.replace(".monitor.csv", "").rsplit("_env", 1)
        arm, seed = tag.rsplit("_seed", 1)
        df = pd.read_csv(path, skiprows=1)
        df["arm"], df["seed"], df["env"] = arm, int(seed), int(env)
        df["episode"] = np.arange(len(df))
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    return out.rename(columns={"r": "return", "l": "length", "t": "wall_s"})


def single_thread_env() -> dict[str, str | None]:
    """Set single-threaded BLAS for child processes; returns the previous values."""
    keys = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    saved = {k: os.environ.get(k) for k in keys}
    os.environ.update({k: "1" for k in keys})
    return saved


def restore_env(saved: dict[str, str | None]) -> None:
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v

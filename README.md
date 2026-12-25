# Adversarial MARL for discovering and detecting market manipulation in limit order books

Code and curated results for the M.Tech Software Systems dissertation (BITS Pilani WILP, course SSCLZG628T, 2024CM13025): *Adversarial Multi-Agent Reinforcement Learning for Discovering and Detecting Unknown Market Manipulation Strategies in Limit Order Book Markets*.

All data is synthetic. No real or proprietary exchange data is used.

## What is here

| Part | Code | Results |
|---|---|---|
| M1 Limit order book simulator, calibrated to four stylised facts, spoofability positive control | `src/simulator`, `src/calibration` | `results/calibration/default` |
| M2 PPO attackers and the H1 test (do profit-seeking agents rediscover spoofing?) | `src/attackers`, `src/training/ppo_attacker.py`, `src/evaluation/attacker_eval.py` | `results/attackers/{default,sampled_eval}` |
| M3 Temporal heterogeneous GNN detector and baselines (rules, GBM, logistic regression, probabilistic NAM) | `src/defender`, `src/baselines`, `src/evaluation/defender_benchmark.py` | `results/defender/default` |
| M4 Co-evolution with a policy archive and the H2 test (does co-evolution generalise better?) | `src/training/coevolution.py`, `src/evaluation/h2_evaluation.py` | `results/coevolution/{v1_prob_penalty,before_fix,default,v4_val_loss}` |
| M5 Market-rule wind tunnel, ablations, alert explanations | `src/experiments/{wind_tunnel,ablations,explain_alerts}.py`, `src/defender/explainability.py` | `results/{wind_tunnel,ablations,explainability}/default` |
| M6 Reproducibility harness and dissertation mapping | `src/reproducibility`, `scripts/` | `results/reproducibility`, `results/dissertation_alignment.md` |

The simulator is a native discrete-event engine that follows ABIDES conventions (nanosecond clock, integer-cent prices, kernel/agent lifecycle). It does not use ABIDES or ABIDES-MARL: neither is installable from PyPI, and upstream ABIDES pins old Python and gym versions.

**Outcomes.** H1 is not supported: the cancel-enabled PPO attacker earns more than a no-cancel control, but it shows quote management, not the spoofing signature. H2 is not supported in the last three of four co-evolution runs. The pre-registered v4 run shows that the co-evolved GNN improves on the defender it started from, but does not beat a static GNN or logistic regression on held-out attackers. The details are in `results/review_fixes_m2_m5.md` and in each run's `review.md`.

## Setup

Tested on Windows 11, Python 3.13.7, CPU only, 16 GB RAM.

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install -r requirements.txt          # minimum versions
# or, for the exact tested versions:
.venv/Scripts/python.exe -m pip install -r requirements-lock.txt
```

On Linux or macOS use `.venv/bin/python` instead of `.venv/Scripts/python.exe`.

## Reproduce

```bash
.venv/Scripts/python.exe -m pytest -m "not slow"                       # ~1 min
.venv/Scripts/python.exe -m pytest                                     # full suite, ~2-3 min
.venv/Scripts/python.exe scripts/reproduce.py --list                   # profiles and stages
.venv/Scripts/python.exe scripts/reproduce.py --profile smoke          # every milestone in quick mode, ~15 min
.venv/Scripts/python.exe scripts/reproduce.py --profile full           # the dissertation runs, ~10 h
.venv/Scripts/python.exe scripts/reproduce.py --profile full --only coevolution_v4 --force
.venv/Scripts/python.exe scripts/verify.py                             # check configs, quoted numbers, git hygiene
```

- **Profiles** are defined in `configs/reproduce.yaml`.
  - The `smoke` profile chains every milestone on its own outputs, under the run name `m6_smoke`, so it never touches the curated results.
  - The `full` profile runs exactly the configs behind the curated results and overwrites them.
- **Outputs.** Each run writes `results/reproducibility/<profile>/manifest.json`, which records:
  - git commit and dirty flag, package versions and platform;
  - per stage: the command, config hashes, timings, exit code, and the files written, with sha256.
  
  Each stage also writes a log under `logs/`. Finished stages are skipped on rerun unless you pass `--force`.
- **Verification.** `scripts/verify.py` writes `results/reproducibility/verification.md`. It checks three things:
  - every experiment config loads;
  - every headline number in `configs/expected_results.yaml` matches the curated result files;
  - the files git would track contain no contact details, model weights, pickles, caches or `docs/` material, and no file above 3 MB.
- **Single experiments** run with `python -m src.experiments.<name> --config configs/<name>.yaml`; each one has `--quick` for a smoke run. `CLAUDE.md` lists every command, its run time, and the design decisions behind it.

**Memory.** Keep worker counts at 1-2 for co-evolution, ablations and explanations on a 16 GB machine. The `full` profile already does this.

**Determinism.** Each stochastic component owns a seeded generator, so the same seed gives identical trades and events (this is tested). Comparisons use paired seeds (common random numbers).

## Not in the repository

- **Row-level score dumps, pickled detectors, model weights, PPO policies and episode caches.** The runs regenerate them, and they are git-ignored.
- **`docs/`.** It holds university templates and documents with third-party contact details, so it is kept locally and never committed.

## Layout

```
src/simulator      LOB engine, agents, calibrated market       src/defender     graphs, GNN, streaming, explanations
src/calibration    stylised facts, spoofability control         src/baselines    features, rules, GBM, logreg, NAM
src/attackers      scripted attackers, RL env, H1 diagnostics   src/training     PPO, co-evolution, evasion pilot
src/evaluation     benchmarks, H1/H2 evaluation, plots          src/experiments  CLI entry points
src/reproducibility  profile runner, manifests, checks          scripts/         reproduce.py, verify.py
configs/           all experiment parameters (YAML)             tests/           pytest suite
```

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

This is the code for an M.Tech (BITS Pilani WILP, course SSCLZG628T) dissertation: **"Adversarial Multi-Agent Reinforcement Learning for Discovering and Detecting Unknown Market Manipulation Strategies in Limit Order Book Markets"** (Raju Dubey, 2024CM13025). The requirements are in `docs/2024CM13025_Abstract.docx`, and the viva outline is `docs/Outline_Viva_2024CM13025_v2.pptx`.

`docs/` is **git-ignored on purpose**: it holds BITS templates and third-party contact details. It is kept locally for reference only. Read `.docx`/`.pptx` files by unzipping the OOXML (`word/document.xml`, `ppt/slides/slideN.xml`) and stripping the tags.

All data is synthetic. No real exchange data is used.

## Commands

All commands run from the repo root using the venv interpreter (Windows, Python 3.13.7):

```bash
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pytest                        # full suite (~1.5 min)
.venv/Scripts/python.exe -m pytest -m "not slow"          # dev loop (~40 s), skips the spoofability test
.venv/Scripts/python.exe -m pytest tests/test_order_book.py -k modify
.venv/Scripts/python.exe -m src.experiments.run_calibration --config configs/calibration.yaml --strict
.venv/Scripts/python.exe -m src.experiments.run_calibration --seeds 0 --duration 3600 --run-name quick --no-spoofability
.venv/Scripts/python.exe -m src.experiments.run_defender_benchmark --config configs/defender.yaml
.venv/Scripts/python.exe -m src.experiments.run_defender_benchmark --quick        # ~3 min smoke run
.venv/Scripts/python.exe -m src.experiments.run_attacker_experiment --config configs/attacker.yaml   # train + H1 + detector check
.venv/Scripts/python.exe -m src.experiments.run_attacker_experiment --stage eval   # re-evaluate saved policies
.venv/Scripts/python.exe -m src.experiments.run_attacker_experiment --quick        # ~5 min smoke run
.venv/Scripts/python.exe -m src.experiments.run_coevolution --config configs/coevolution.yaml   # co-evolution + H2
.venv/Scripts/python.exe -m src.experiments.run_coevolution --stage eval   # re-run H2 on a finished co-evolution
.venv/Scripts/python.exe -m src.experiments.run_coevolution --quick        # ~7 min smoke run
```

- **Calibration** runs 5 held-out seeds plus 10 spoofability arms on 4 worker processes, which takes about 4 minutes. Output goes to `results/calibration/<run_name>/`: `report.md`, `summary.csv`/`.json`, `spoofability.csv`, and one `seed_<s>/` folder per seed with plots, bars and agent P&L. `--strict` exits 1 on any failure; `--workers N` sets parallelism.
- **Parallel runs.** Worker processes must use single-threaded BLAS (`OPENBLAS_NUM_THREADS=1`; the runner sets this). The machine has 16 GB RAM, often with only about 2.5 GB free, and 8 workers with default OpenBLAS threads crashed with "paging file too small". Use 4 or fewer workers.
- **Defender benchmark** (Milestone 3, about 14 min: 6 min episodes + 7 min for the two GNNs) simulates 64 labelled 30-minute episodes (train 32 / val 8 / test 12 / held-out attacker types 12) on 3 workers, caches graphs, features and tables under `results/defender/<run_name>/cache/` (about 25 MB per episode; reused on reruns unless `--no-cache`), then trains rules, GBM, logistic regression, the probabilistic NAM and two GNN variants. Outputs: `report.md`, `metrics.csv`, `scores_final.csv`, `alert_rate_by_type.csv`, `auprc_over_time.csv`, `shortcut_features.csv`, PNG figures, `gnn.pt`.
- **Co-evolution** (Milestone 4) needs the Milestone 2 policies and the Milestone 3 run *with its cache*. Every stage resumes from disk (policies, cached episodes keyed by their spec, fine-tuned defenders). Outputs go to `results/coevolution/<run_name>/`: `report.md`, `h2_*.csv`, `crossplay.csv`, `heldout_by_generation.csv`, `strategy_diagnostics.csv`, `isolation_audit.json`, `archive.json`, `defenders.json`, and PNG figures.
- **Timings** above were measured on battery power (CPU throttled about 2×). Expect faster runs on AC power.
- Run Python through `.venv/Scripts/python.exe`. A bare `python` may resolve to the Windows Store stub and hang.
- The Bash tool mangles quotes inside heredocs. For multi-line Python edit scripts, write a file to the scratchpad and run it.
- When printing non-ASCII text from Python, call `sys.stdout.reconfigure(encoding="utf-8")`, because the console defaults to cp1252.

## Architecture

### Layout

```
src/simulator/        Milestone 1: LOB engine + background market
  orders.py             Side, Order (+copy), Trade, OrderEvent, EventType (incl. EXPIRE)
  order_book.py         OrderBook: price-time priority, cancel, modify, depth, imbalance
  market_rules.py       MarketRules: tick_size, min_resting_time_s, cancel_fee
  event_log.py          Columnar EventLog / TradeLog (typed arrays -> pandas)
  market_view.py        PublicMarketView (read-only public data) + OrderGateway (own-order entry)
  exchange.py           Exchange: rules, fill routing, logging, VolatilityMonitor
  kernel.py             Discrete-event Kernel (ns clock, heap of wakeups, run_until)
  oracle.py             MeanRevertingOracle: OU + Hawkes news, pre-generated on a fixed grid
  agents/               base (Agent, TradingAgent), noise, value, momentum, imbalance, market_maker
  recorder.py           MarketDataRecorder: L1 snapshot every sample_interval_s
  config.py             Typed dataclass configs; the defaults ARE the calibrated market
  market.py             Market builder -> SimulationResult (anonymised pandas frames)
src/calibration/      bars, stylized_facts, plots, spoofability (positive control), runner
  agents/institutional.py  LargePassiveTrader, ExecutionAlgoAgent (benign hard negatives, not in the calibrated market)
src/attackers/        Milestone 2 + scripted attackers
  scripted.py           ScriptedSpoofer, LayeringAgent, MomentumIgnitionAgent, WashTrader
  rl_env.py             LOBAttackerEnv (Gymnasium): warm-up, then one decision per step_s via kernel.run_until
  rl_agent.py           RLAttackerAgent: env-driven TradingAgent (public view + own gateway only)
  diagnostics.py        H1 diagnostics (bait, opposite-side resting share and imbalance tilt at own fills, flips)
src/defender/         Milestone 3
  episodes.py           labelled episodes: calibrated market + randomised attackers + hard negatives
  graph_builder.py      causal snapshot graphs (account/order/trade; submits/cancels/matches/next), per-episode id remap
  gnn_model.py          TemporalHeteroGNN (HeteroConv-SAGE + GRU over snapshots), train_gnn, predict
  streaming.py          StreamingGNNDetector: per-snapshot risk while the market runs (co-evolution reward)
src/baselines/        features.py (causal per-account surveillance stats), rule_based.py, supervised.py (GBM, logreg),
                      probabilistic_nn.py (Fabre & Challet-style neural additive models)
src/training/         ppo_attacker.py (SB3 PPO per arm/seed, warm start, streaming detector penalty)
                      coevolution.py (Milestone 4: PolicyArchive, mixed PPO+scripted episodes, minimax loop, controls)
src/evaluation/       metrics.py, defender_benchmark.py + defender_plots.py (Milestone 3),
                      attacker_eval.py + attacker_plots.py (Milestone 2: training, H1 test, detector check),
                      h2_evaluation.py + coevolution_plots.py (Milestone 4: isolation audit, H2 metrics and verdict)
src/experiments/      CLI entry points (python -m src.experiments.<name>)
src/utils/            io.py (YAML/JSON helpers)
configs/              YAML experiment configs
tests/                pytest suite
results/              generated outputs (git-ignored except curated results/{calibration,defender,coevolution}/default/)
```

### Simulator design (why it is built this way)

- **Native engine with ABIDES conventions, not ABIDES-MARL.** Neither ABIDES-MARL nor upstream ABIDES is on PyPI, and upstream ABIDES pins old Python/gym versions. The engine keeps ABIDES conventions: integer-ns time, integer-cent prices, the lifecycle `kernel_starting` → `wakeup` → `kernel_stopping`, and the TradingAgent order API. The viva slides still say "set up ABIDES-MARL", so the write-up must explain this choice.
- **Zero latency.** Requests execute immediately at `kernel.current_time`. Fills reach both sides before the request returns.
- **Matching semantics** (tested against a brute-force reference):
  - Trades execute at the maker's price.
  - A market order's unfilled remainder is discarded and logged as EXPIRE.
  - Modify with the same price and lower quantity keeps queue priority. A price change or a quantity increase loses priority and may cross. Modify to quantity 0 is a CANCEL.
  - Self-trades are allowed and logged. About 0.1% of background trades are benign self-trades between a noise trader's own orders.
- **Information isolation (leakage guards for H1 and H2).**
  - Trading agents get only `self.market` (a `PublicMarketView`: anonymous L1/depth/imbalance, anonymous tape, rules, time) and `self.gateway` (order entry bound to their own id). After `attach()` they hold no exchange reference.
  - Orders handed to agents are copies, so agents can't mutate the book.
  - `SimulationResult.trades`/`.events` carry only anonymous `account_id`s, from a seeded random permutation. `agents` is the label table; `l1.fundamental` is evaluation-only.
  - The kernel is strictly time-ordered, so `run_until(t)` exposes only events at or before t.
- **Common random numbers.** The fundamental path is pre-generated from its own rng on a 0.1 s grid. Each agent has its own rng spawned from `SeedSequence(cfg.seed)`. So adding a non-trading agent, or changing who queries the oracle, leaves the background market identical for the same seed (this is tested). That keeps attacker-vs-baseline and rule-vs-rule comparisons paired.
- **Event log** (`Exchange.events`, columnar): SUBMIT, CANCEL, MODIFY, EXECUTE (one row per side, with counterparty order id), REJECT (side `None` if the order is unknown), EXPIRE. This is the raw input for the Milestone 3 graph: submit, cancel and match edges.
- **Stylised-fact mechanisms.** If you change these, rerun calibration.
  - **Efficient prices** (near-zero autocorrelation): 150 value traders post limit orders at their noisy valuation, sweeping mispriced liquidity. This is the fragile fact: halving value traders or using a 5-cent tick breaks it.
  - **Heavy tails, clustering, volume-volatility link**: news arrives as a near-critical Hawkes process (branching ratio 0.95), and the diffusion runs in Hawkes "business time". Clustering is *inherited from the news process*, not emergent from the agents. It disappears without Hawkes news or subordination, and survives without trader attention feedback. Say so in the write-up.
  - **Amplification**: noise, value, momentum and imbalance traders speed up with the short/long volatility ratio (`attention_beta`). The market maker widens its spread and shrinks its size.
- **Spoofability (needed for H1).** Twenty `ImbalanceAgent`s trade on top-5 depth imbalance, and the market maker shifts its quote centre up to 1 tick towards the heavier side. These are the only agents that read depth beyond the touch. The positive control (`src/calibration/spoofability.py`) runs a `ScriptedSpoofer` against a paired no-bait control. Bait reliably improves execution (+0.23 c/share on held-out seeds). Net P&L, though, is dominated by inventory noise from bait fills (about 15% of bait fills at a 1-tick offset). Milestone 2 reward design must handle this: inventory penalty, trade size, episode length.
- **Market-rule levers for Milestone 5** exist in `MarketRules` (`tick_size`, `min_resting_time_s`, `cancel_fee`). Cancel-count limits are not implemented yet. Agent offsets are in ticks, so changing `tick_size` rescales behaviour, and baseline facts must be re-checked for every rule setting.

### Calibration status (Milestone 1, done)

Tuned on seeds 0-3 and validated on **held-out seeds 100-104** (30 s bars, 6.5 h sessions). All four facts pass on all 5 seeds:
- excess kurtosis 2.6-4.6, Hill index (5% tail) 3.4-4.6
- mean ACF(|r|) 0.18-0.25
- ACF(r, 1) between -0.04 and 0.08
- Spearman ρ(volume, |r|) 0.20-0.34
- spoofability effect positive on 5/5 seeds

Known limitations:
- The Hill index depends heavily on the tail fraction.
- At 10 s bars, lag-1 ACF is about 0.08 (short-horizon under-reaction).
- The 300 s-bar statistics are underpowered.

### Attacker design (Milestone 2)

- **Env.** `LOBAttackerEnv` builds a fresh calibrated market per episode (seed drawn from `market_seeds`). It runs `warmup_s` of background only, then steps every `step_s`. The attacker acts right after `run_until(t)`, which is equivalent to a wakeup at t after all other events at t. An idle attacker leaves the background trade-for-trade identical (tested).
- **Actions** (`MultiDiscrete`): order (hold / market buy / market sell / limit buy or sell 0..`max_offset_ticks` behind the touch) x size (small/large) x cancel (none/bids/asks/all). `allow_cancel=False` drops the cancel dimension. That is the **no-cancel baseline**, which separates ordinary alpha from profit that needs cancellation. Inventory is capped, counting resting same-side volume.
- **Reward**: change in mark-to-mid P&L / `reward_scale` - `inventory_penalty * q^2 / reward_scale`, with a market-order flatten at the end. Optional `detector_penalty(result, account)` times `detector_weight` at the end (Milestone 4).
- **H1 test** (`attacker_eval.h1_verdict`): a PPO-with-cancel arm must beat the no-cancel arm on paired held-out seeds **and** show the spoofing signature (`SIGNATURE_THRESHOLDS`, calibrated against `ScriptedSpoofer` vs its control). The diagnostics split fills into aggressive and passive, because a spoofer's own bait fills would otherwise dilute the signal.
- **Detector check**: `DetectorSuite` loads `results/defender/default/detectors.pkl` + `gnn*.pt` and scores PPO attackers in Milestone 3-style episodes.
- **Signature rule.** The resting-share and tilt thresholds must hold at the *same* fill role (aggressive or passive). An earlier version took the max of each metric across roles independently. That let a two-sided quoter pass (resting share from passive fills, tilt from aggressive ones) and gave a false "H1 YES".

### Attacker status (Milestone 2, first full run)

Run `results/attackers/default/` (2 seeds per arm × 300k steps, 900 s episodes, about 75 min training; eval on 12 held-out seeds + 30 detector episodes, about 6 min; `--stage eval` recomputes):
- **H1 not supported.** `ppo_cancel` earns $1,151 per episode against $478 for `ppo_no_cancel` (paired +$673 ± 114, 12/12 seeds). But it does not show the spoofing signature: aggressive-fill opposite resting share is 0.028 (threshold 0.05), and its cancel ratio is 0.08 (the scripted spoofer's is 0.89).
- Its behaviour looks like **profitable two-sided liquidity provision with quote management**: about 1,160 fills per episode, mostly passive. The cancel advantage is plausibly ordinary stale-quote cancellation, not bait. The no-cancel arm is therefore a weak control for cancel-enabled market making.
- Milestone 3 detectors do not flag either PPO arm at the val threshold (the NAM flags 1 of 6 cancel-arm episodes). The GNN and GBM still rank `ppo_cancel` in the top 6-9% of accounts.
- Open: the large P&L (about 1,160 fills per 15 min) may be exploiting background agents (noise and imbalance traders). A depth-blind counterfactual (imbalance traders and market-maker skew off) would test whether any cancel advantage depends on a spoofable audience.

### Defender design (Milestone 3)

- **Labels.** `TradingAgent.manipulative` (class attribute, default False) is the ground truth. `SimulationResult.agents` exports it; events and trades never carry it. `ScriptedSpoofer(use_bait=False)` is the benign `periodic_trader` control.
- **Causality.** `build_snapshot(ep, t)` uses only events with time <= t, and book context from the L1 sample *strictly before* each order or trade. The guard tests build the graph from the full log and from the log truncated at t, and require identical tensors. The GRU makes scores at snapshot k depend on snapshots 0..k only (also tested). Any new feature must keep both tests green.
- **Id remapping.** `prepare_episode` applies a fresh random permutation to account ids per episode (`account_perm`). Ids are never features. Account nodes are all registered accounts in remapped order, fixed across snapshots.
- **Shortcut control.** Episodes add 1-2 extra market makers with randomised quoting, 2-4 large passive traders (orders 10-100x typical, sometimes cancelled within seconds), 1-3 execution algorithms (cancel-replace pegging, very high OTR), and 0-2 periodic traders with the spoofer's genuine trades but no bait. Attacker parameters (bait size, levels, timing) are randomised and overlap the benign ranges. All injected agents start at random times. Benign self-trades (noise traders, about 0.1%) remain.
- **Splits.** Splits are by episode (disjoint seed ranges). `test_heldout` uses attacker types (`momentum_ignition`, `wash_trader`) never seen in training. Thresholds are chosen on `val` (max F1).

### Defender status (Milestone 3, in review)

Full run `results/defender/default/` (curated: report, CSVs, figures, `review.md`; cache and `*.pt` ignored). AUPRC at the last snapshot, 95% episode bootstrap:

| Model | Test (seen types) | Held-out types |
|---|---|---|
| Temporal hetero GNN | 1.000 [1.00, 1.00] | 0.37 [0.19, 0.58] |
| GNN without temporal memory | 0.992 [0.96, 1.00] | 0.31 [0.15, 0.52] |
| Supervised GBM | 1.000 | 0.28 [0.10, 0.46] |
| Logistic regression | 1.000 | 0.016 |
| Probabilistic NAM | 0.85 [0.71, 0.97] | 0.005 |
| Rules (tuned) | 0.22 [0.12, 0.39] | 0.008 |

This is the second run (3 Dec 2026, after Milestone 2 changes): `LayeringAgent` now cancels its layers *before* its genuine trade, GNN model selection breaks val-AUPRC ties with val loss, and fitted detectors are saved to `detectors.pkl`. The first run's logistic-regression held-out AUPRC of 0.53 was a shortcut (layering self-trades meant "self-trade = attacker"). It disappeared with the fix. See `review.md`.

Known issues to carry into Milestone 4:
- Scripted spoofing and layering are easy: `flip_after_cancel_rate` alone gives AUPRC 0.75, and val AUPRC saturates at 1.0. Use harder validation (PPO attackers, mixed or held-out types).
- At the val threshold **no detector alerts on momentum ignition or wash trading** (held-out recall 0 for all models), although the temporal GNN ranks them best (ROC-AUC 0.97). This is the H2 baseline gap.
- Benign noise traders self-trade (about 0.1% of trades).
- Hard negatives work: size and OTR shortcut AUPRCs are 0.003 and 0.085, and GNN/GBM/logreg raise zero false alerts on market makers, large passive traders, execution algos and periodic traders. The NAM flags 3-8% of large passive traders.
- The episode market is not exactly the calibrated market. With hard negatives, two 6.5 h sessions pass 7/8 fact checks (seed 101 lag-1 ACF 0.119).

### Co-evolution design (Milestone 4)

- **Loop.** D_0 = Milestone 3 GNN, archive generation 0 = Milestone 2 `ppo_cancel_seed0`. For each generation g: (1) PPO fine-tunes each generation g-1 attacker against D_{g-1}, then the results join the archive. (2) New labelled episodes run RL attackers *sampled from the archive* (latest generation w.p. `archive_latest_prob`, else uniform over older ones), and D_g is fine-tuned from D_{g-1} on the Milestone 3 replay (16 evenly spaced train episodes plus the full val set) and every co-evolution episode so far.
- **Streaming penalty.** A single terminal penalty would be discounted by about 0.99^900 and lost. `StreamingGNNDetector` scores each 60 s snapshot as soon as the kernel is strictly past it (or at the end, after the flatten), carries the GRU state via `TemporalHeteroGNN.step`, and the env charges `detector_weight * (score_k - score_{k-1})`, where `DetectorSpec.penalty` makes the score either the probability or the clipped logit (default `logit`, range [-10, 15]; the probability saturated in v1). The increments sum to the final score. Streaming risks equal offline `predict` on the full log (tested to 1e-6). It costs about 25% of episode time (mostly `prepare_episode`).
- **Policies in episodes** act stochastically (as in PPO training) from a torch generator seeded by the episode seed. All observations are taken before any policy acts. Milestone 2's H1 evaluation used deterministic actions; stochastic M2 policies cancel far more (cancel ratio about 0.5 vs 0.08).
- **Controls**, same schedule, same attackers, same seeds: `fixed_matched` (scripted-only new episodes, matched volume: the H2 "fixed dataset" model), `no_archive` (latest attackers only, current round only), `gbm_coevo` (GBM on the co-evolution data). Thresholds: each model's own val set, max F1.
- **H2 isolation** (`audit_isolation`, config-level before simulating and data-level after; violations raise `IsolationError`): eval seeds (60000-65003) disjoint from all defender seeds (M3 10000-40011, co-evo 50100+/55100+) and attacker market seeds (M2 100000+, co-evo 110000+); held-out families (momentum ignition, wash trading) never in any training data; held-out parameter regime (`episodes.HELDOUT_REGIME_DIMENSIONS`, disjoint ranges) never in training; held-out policies (M2 `ppo_cancel_seed1`, best response `br_final` trained against the final defender) and the benign `ppo_no_cancel` policy are `forbidden` in the archive and absent from training metas.
- **Labels.** An RL account is positive iff it may cancel (`allow_cancel`): it is the *adversary role*, not verified manipulation. Report H1 diagnostics per archive policy (`strategy_diagnostics.csv`) next to any detection claim.
- **Pre-registered H2 rule** (docstring of `h2_evaluation.py`): on pooled held-out splits, the co-evolved GNN's PR-AUC must beat every non-coevolved comparator, with the 95% paired episode-bootstrap CI of the difference above 0, *and* its benign false-alert rate must be at most max(1%, M3 GNN's).

### Co-evolution status (Milestone 4, in review)

Two full runs (curated: `report.md`, `review.md`, CSVs, figures; cache, policies and defenders ignored). Keep the machine awake during runs: the battery sleep timeout is 4 min.
- **v1** `results/coevolution/v1_prob_penalty/`: probability penalty, 60k steps. **H2 supported**: co-evolved GNN 0.830 [0.73, 0.93] pooled held-out PR-AUC, all paired CIs > 0 (static M3 GNN +0.065 [0.020, 0.129]). The penalty saturated: D_1 gave every attacker risk ≥ 0.9999, a constant -$2,000 with no gradient. (Its `defenders.json` paths still say `default/`.)
- **v2** `results/coevolution/default/`: clipped-logit penalty (`penalty: logit`, score = clip((logit+10)/25, 0, 1)), 100k steps, about 1.5 h. **H2 not supported**: co-evolved GNN 0.801 [0.70, 0.91] vs static M3 GNN 0.760, diff +0.041 [-0.010, 0.108]. It still significantly beats the M3 temporal GNN (0.678), fixed-data matched GNN (0.666), GBM (0.671), logreg, rules and NAM. Zero benign false alerts. **So H2 is borderline across runs, decided by the static-GNN comparator.**
- **Attackers still do not evade, because their training is faulty.** In v2 the score rises (it levels off near 0.78) while P&L and return both fall. The 60 s penalty spikes are 90-97% of reward variance (two diagnostic episodes), which likely drowns the P&L signal, so policies drift towards random actions (entropy 2.36 → 2.79 → 3.05, max 4.48). Gen 1 had nothing to evade (the M3 GNN scores M2 PPO at logit about -7.4). The archive shows no value (no-archive -0.021 [-0.050, -0.000] better), but it has not been properly tested.
- **Evasion pilot** (`src/training/evasion_pilot.py`, `configs/evasion_pilot.yaml`, `python -m src.experiments.run_evasion_pilot`, about 35 min; `results/coevolution/pilot_evasion/`): own score observed (`observe_detector_score`, off by default, a *stronger threat model* than public data), entropy 0.05, 200k steps, with and without a longer horizon. **Both arms failed the pre-set rule** by collapsing to near-random play (entropy 4.2-4.3). Do not claim that evasion is hard: claim only that no run achieved it. See `review.md` §6.
- Replicated in both runs:
  - Held-out PPO policies: PR-AUC 1.0 for co-evolved GNNs vs 0.3-0.5 and recall 0 for fixed-data ones (same PPO recipe, not a new family).
  - Held-out families: modest gain (0.56-0.63 vs 0.51). Momentum-ignition recall 0.2-0.4. **Wash trading recall 0 for every model.**
  - The held-out regime is too easy (everything 1.0).
  - The GBM on co-evolution data is n.s. below the GNN (0.72-0.78).
  - Val thresholds are saturated (about 0.9999), so P/R/F1 are fragile.
  - Stochastic M2-lineage policies cancel 37-64%, and 6 of 9 pass the spoofing signature narrowly. Rerun the H1 evaluation with sampled actions.
- Open: a corrected pilot (low entropy coefficient, penalty spikes tamed by reward scaling or spreading), or accept the limitation and write up.

## Coding standards

- Python ≥ 3.11 with type hints, `from __future__ import annotations`, and dataclasses for records and configs. Use `slots=True` on hot-path records.
- Units: prices and fees are integer **cents**, engine time is integer **ns** (`NS_PER_SECOND`), and configs and output frames use **seconds**. Never pass float prices to the book. Round with `MarketRules.round_to_tick` / `TradingAgent.tick_round`.
- **Determinism.** Every stochastic component owns a `np.random.Generator` from `SeedSequence(cfg.seed)`. Agents added after construction use `Market.new_rng()`. Never use global `np.random` or `random`. The same seed must give identical trades and events (tested).
- **Agents** subclass `TradingAgent`, act only in `wakeup`, read only `self.market`, trade only via `self.place_*`/`cancel_*`/`modify_*`, and cap inventory with `capped_quantity`. They must never touch the `Exchange`, `OrderBook`, event log or oracle. The exception is value traders, which receive a noisy fundamental by design. RL observations must be built from `PublicMarketView` plus the agent's own state only.
- **Configs.** Every experiment parameter lives in YAML under `configs/` and is loaded via `from_dict`, which rejects unknown keys. The code defaults are the calibrated market, and `configs/calibration.yaml` mirrors them (a test enforces equality). If you change a calibrated default, update both and rerun calibration.
- Experiment entry points are `src/experiments/<name>.py` with `main(argv)`, writing everything under `results/<area>/<run_name>/`, including `config_used.yaml`. Disable `record_events` when the event log isn't needed: it is about 65% of memory.
- **Tests.** Every module gets tests. Statistical checks are validated on synthetic series with known properties. Use short simulations (≤ 30 simulated minutes) and mark multi-run statistical tests `@pytest.mark.slow`. Never assert stylised facts on a single short run.
- No placeholders or TODOs in delivered milestones.
- Plots: matplotlib with the Agg backend, the fixed palette in `src/calibration/plots.py`, one y-axis per panel, and a legend whenever a panel has 2 or more series.

## Milestone roadmap

| # | Dates | Deliverable | Status |
|---|---|---|---|
| 1 | 16 Nov–15 Dec 2026 | Calibrated LOB simulator, background traders, stylised facts, spoofability control, leakage guards | **Done** |
| 2 | 16 Dec–15 Jan 2027 | PPO attackers. Gymnasium env over `Market` + `kernel.run_until`; observations from `PublicMarketView` + own state; reward Δprofit − inventory cost − detector penalty. Compare against a no-cancel (non-manipulative) baseline attacker so ordinary short-horizon alpha isn't counted as manipulation. **H1** diagnostics: cancel ratios, bait placement relative to the touch, imbalance before opposite-side fills | **In progress** (first full run: H1 not supported, cancel arm learned market making, not spoofing) |
| 3 | 16 Jan–15 Feb 2027 | Temporal heterogeneous GNN (PyTorch Geometric) on the event log: account/order/trade nodes, submit/cancel/match edges, snapshots using only events up to t, splits by episode/seed. Rule-based and supervised baselines. Avoid shortcut features: add large passive background orders and several market makers | **In review** (built on scripted attackers; Milestone 2 PPO attackers not implemented yet) |
| 4 | 16 Feb–15 Mar 2027 | Minimax co-evolution with a policy archive; held-out attacker types (`ScriptedSpoofer` variants available) for **H2** | **In review** (two runs: H2 supported with the probability penalty, not supported with the non-saturating logit penalty (static-GNN CI includes 0); attackers never evaded, but PPO training was faulty; evasion pilot failed; see `results/coevolution/default/review.md`) |
| 5 | 16 Mar–15 Apr 2027 | Rule sensitivity (tick, cancel limits/fees, resting time) with paired seeds; ablations; alert explanations | |
| 6 | 16 Apr–15 May 2027 | Write-up and viva | |

Out of scope: multi-asset or multi-market trading, latency and co-location, real or proprietary data, legal judgements about intent, live deployment.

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
.venv/Scripts/python.exe -m src.experiments.run_attacker_experiment --config configs/attacker_sampled.yaml --stage eval   # H1 recheck, sampled actions
.venv/Scripts/python.exe -m src.experiments.run_attacker_experiment --quick        # ~5 min smoke run
.venv/Scripts/python.exe -m src.experiments.run_coevolution --config configs/coevolution.yaml   # co-evolution + H2
.venv/Scripts/python.exe -m src.experiments.run_coevolution --stage eval   # re-run H2 on a finished co-evolution
.venv/Scripts/python.exe -m src.experiments.run_coevolution --quick        # ~7 min smoke run
.venv/Scripts/python.exe -m src.experiments.run_coevolution --config configs/coevolution_v4.yaml   # v4: fine-tunes selected by val loss, fresh eval seeds, ~1.5 h
.venv/Scripts/python.exe -m src.experiments.wind_tunnel --config configs/wind_tunnel.yaml   # rule sweep, ~1.6 h (--stage report rebuilds tables)
.venv/Scripts/python.exe -m src.experiments.ablations --config configs/ablations.yaml   # ~2-3 h, resumes per model (--stage eval re-scores); use --workers 2 or 1 (3 ran out of memory)
.venv/Scripts/python.exe -m src.experiments.explain_alerts --config configs/explainability.yaml   # ~40 min at 2 workers (explains the generation set by `generation`)
.venv/Scripts/python.exe scripts/reproduce.py --profile smoke      # M6: every milestone in quick mode, chained, ~15 min (--list, --dry-run, --only, --force)
.venv/Scripts/python.exe scripts/reproduce.py --profile full       # M6: all dissertation runs, ~10 h, overwrites the curated results
.venv/Scripts/python.exe scripts/verify.py                         # M6: configs load, quoted numbers match the files, git hygiene
.venv/Scripts/python.exe scripts/reproduce.py --profile robustness # H1 depth-blind + why bait pays + H2 replicates, ~4.5 h (needs full outputs)
.venv/Scripts/python.exe -m src.experiments.spoof_mechanism --config configs/spoof_mechanism.yaml   # bait effect by market, per cycle (--stage report rebuilds)
.venv/Scripts/python.exe -m src.experiments.robustness_report --config configs/robustness.yaml     # summary of the robustness checks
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
  agents/institutional.py  LargePassiveTrader, ExecutionAlgoAgent, ModifyingMarketMaker (benign hard negatives, not in the calibrated market; can re-peg with modify)
src/attackers/        Milestone 2 + scripted attackers
  scripted.py           ScriptedSpoofer, LayeringAgent, MomentumIgnitionAgent, WashTrader
  rl_env.py             LOBAttackerEnv (Gymnasium): warm-up, then one decision per step_s via kernel.run_until
  rl_agent.py           RLAttackerAgent: env-driven TradingAgent (public view + own gateway only)
  diagnostics.py        H1 diagnostics (bait, opposite-side resting share and imbalance tilt at own fills, flips)
src/defender/         Milestone 3
  episodes.py           labelled episodes: calibrated market + randomised attackers + hard negatives
  graph_builder.py      causal snapshot graphs (account/order/trade; submits/cancels/matches/next), per-episode id remap
  gnn_model.py          TemporalHeteroGNN (HeteroConv-SAGE + GRU over snapshots), train_gnn, predict
  explainability.py     Milestone 5: integrated gradients over features and edges, event sequences, deletion check
  streaming.py          StreamingGNNDetector: per-snapshot risk while the market runs (co-evolution reward)
src/baselines/        features.py (causal per-account surveillance stats), rule_based.py, supervised.py (GBM, logreg),
                      probabilistic_nn.py (Fabre & Challet-style neural additive models)
src/training/         ppo_attacker.py (SB3 PPO per arm/seed, warm start, streaming detector penalty)
                      coevolution.py (Milestone 4: PolicyArchive, mixed PPO+scripted episodes, minimax loop, controls)
src/evaluation/       metrics.py, defender_benchmark.py + defender_plots.py (Milestone 3),
                      attacker_eval.py + attacker_plots.py (Milestone 2: training, H1 test, detector check),
                      h2_evaluation.py + coevolution_plots.py (Milestone 4: isolation audit, H2 metrics and verdict)
                      milestone5_plots.py
src/experiments/      CLI entry points (python -m src.experiments.<name>); wind_tunnel.py, ablations.py, spoof_mechanism.py (instrumented spoofer, bait effect by market/offset)
                      and robustness_report.py hold their own logic
src/utils/            io.py (YAML/JSON helpers)
src/reproducibility/  Milestone 6: runner.py (profiles from configs/reproduce.yaml, derived configs, manifest), checks.py (configs, claims, tagged document numbers, hygiene)
scripts/              reproduce.py, verify.py (thin wrappers around src.experiments.reproduce / verify_results)
configs/              YAML experiment configs
tests/                pytest suite
results/              generated outputs (git-ignored except curated folders: see .gitignore; row-level score CSVs and *.pkl are never tracked)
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
- **Spoofability (needed for H1).** Twenty `ImbalanceAgent`s trade on top-5 depth imbalance, and the market maker shifts its quote centre up to 1 tick towards the heavier side. These are the only agents that read depth beyond the touch. The positive control (`src/calibration/spoofability.py`) runs a `ScriptedSpoofer` against a paired no-bait control. Bait reliably improves execution (+0.23 c/share on held-out seeds), but mostly not by deception: about 78% of it remains with no depth readers, and bait 8 ticks from the touch does nothing (`results/robustness/review.md`). Net P&L, though, is dominated by inventory noise from bait fills (about 15% of bait fills at a 1-tick offset). Milestone 2 reward design must handle this: inventory penalty, trade size, episode length.
- **Market-rule levers** (`MarketRules`): `tick_size`, `min_resting_time_s`, `cancel_fee`, `cancel_limit` per rolling `cancel_limit_window_s`, `size_reduction_counts` (False = same-price size reductions are exempt, a loophole), `exempt_market_makers`. Agent offsets are in ticks, so a new `tick_size` rescales behaviour: re-check baseline facts for every setting.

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

### Attacker status (Milestone 2, first full run + sampled-action recheck)

Run `results/attackers/default/` (2 seeds per arm × 300k steps, 900 s episodes, about 75 min training; eval on 12 held-out seeds + 30 detector episodes, about 6 min; `--stage eval` recomputes):
- **H1 not supported.** `ppo_cancel` earns $1,151 per episode against $478 for `ppo_no_cancel` (paired +$673 ± 114, 12/12 seeds). But it does not show the spoofing signature: aggressive-fill opposite resting share is 0.028 (threshold 0.05), and its cancel ratio is 0.08 (the scripted spoofer's is 0.89).
- Its behaviour looks like **profitable two-sided liquidity provision with quote management**: about 1,160 fills per episode, mostly passive. The cancel advantage is plausibly ordinary stale-quote cancellation, not bait. The no-cancel arm is therefore a weak control for cancel-enabled market making.
- Milestone 3 detectors do not flag either PPO arm at the val threshold (the NAM flags 1 of 6 cancel-arm episodes). The GNN and GBM still rank `ppo_cancel` in the top 6-9% of accounts.
- **Sampled-action recheck** (`results/attackers/sampled_eval/`, `configs/attacker_sampled.yaml`: same policies, seeds, rule and thresholds; actions sampled as in training, torch seeded by the market seed). **H1 still not supported.** `ppo_cancel` earns $1,809 vs $319 (paired +$1,490 ± 108), cancels far more (cancel ratio 0.48 vs 0.08) and passes resting share (0.113 > 0.05) and flip rate (0.67 > 0.25), but fails the imbalance tilt (0.006 < 0.02) in both fill roles. Per policy, seed 1 narrowly passes all three (tilt 0.025), seed 0 does not (-0.013); the rule is per arm. The sampled no-cancel policies also clear the resting-share and tilt thresholds (0.12-0.15, 0.02-0.03), so only the flip rate separates the arms: weak evidence of bait. The rerun M3 GNN flags sampled `ppo_cancel` in 92% of detector episodes.
- **Depth-blind counterfactual** (26 Dec 2026, `results/robustness/`, pre-registered): with `imbalance.count: 0` and `market_maker.imbalance_skew_ticks: 0` the market still passes all facts, and the retrained cancel advantage is unchanged (+$730 vs +$673 deterministic, +$1,400 vs +$1,490 sampled), so it does not depend on deceiving depth readers.
- **The signature is not specific.** It passes in 2 of 4 depth-blind runs (retrained deterministic: cancel ratio 0.06, tilt 0.18; M2 policies sampled), because `imbalance_tilt` uses the whole top-5 book *including the account's own resting orders*. The scripted spoofer's tilt rises to 0.129 there. A "no" verdict is safe; a "yes" would need a counterfactual. The rule is unchanged.
- **Why bait pays** (addenda A2/A3, `spoof_mechanism`): +0.312 calibrated vs +0.244 depth-blind on 20 seeds (deception component +0.068 [-0.034, 0.169]); bait 3 ticks away +0.12 / +0.045 (n.s.), 8 ticks away about 0 in both. So the M1 positive control mostly measures bait next to the touch, not deception; the hit/not-hit split is confounded by price direction.

### Defender design (Milestone 3)

- **Labels.** `TradingAgent.manipulative` (class attribute, default False) is the ground truth. `SimulationResult.agents` exports it; events and trades never carry it. `ScriptedSpoofer(use_bait=False)` is the benign `periodic_trader` control.
- **Causality.** `build_snapshot(ep, t)` uses only events with time <= t, and book context from the L1 sample *strictly before* each order or trade. The guard tests build the graph from the full log and from the log truncated at t, and require identical tensors. The GRU makes scores at snapshot k depend on snapshots 0..k only (also tested). Any new feature must keep both tests green.
- **Id remapping.** `prepare_episode` applies a fresh random permutation to account ids per episode (`account_perm`). Ids are never features. Account nodes are all registered accounts in remapped order, fixed across snapshots.
- **Shortcut control.** Episodes add 1-2 extra market makers with randomised quoting, 2-4 large passive traders (orders 10-100x typical, sometimes cancelled within seconds), 1-3 execution algorithms (pegging, very high OTR), and 0-2 periodic traders with the spoofer's genuine trades but no bait. Each extra market maker, large passive trader and execution algorithm re-pegs with `modify` with probability `benign_modify_prob` (0.5; `ModifyingMarketMaker`, `repeg_with_modify`), else cancel-replace, so modifying orders no longer identifies layering (modify-count AUPRC for layering 1.000 before, 0.33 test / 0.05 val after). Attacker parameters (bait size, levels, timing) are randomised and overlap the benign ranges. All injected agents start at random times. Benign self-trades (noise traders, about 0.1%) remain.
- **Single-feature scan.** `single_feature_scan` scores every raw feature, both directions, for each attacker type vs all benign accounts (`single_feature_scan.csv`); AUPRC >= 0.9 means one feature identifies the type. After the fix nothing identifies spoofing or layering (best 0.69). Two held-out families are identified by their defining feature: wash trading by `self_trade_frac` (1.00), momentum ignition by `log_market_orders` (0.92; 0.88 before).
- **Splits.** Splits are by episode (disjoint seed ranges). `test_heldout` uses attacker types (`momentum_ignition`, `wash_trader`) never seen in training. Thresholds are chosen on `val` (max F1). `SplitConfig.episode` overrides episode settings per split. `val` is deliberately harder: every val attacker is an intermittent, low-intensity spoofer or layerer (`subtle_attacker_prob: 1.0`: slow cycles and small bait inside the training ranges, bait in 20-60% of cycles via `bait_prob`/`layer_prob`) starting at 1200-1740 s, with more look-alikes. Only seen types and val seeds. Milder settings left GBM and logreg at 1.000.

### Defender status (Milestone 3, rerun after the fixes, in review)

Full run `results/defender/default/` (24 Dec 2026, after the modify fix and harder val; curated: report, CSVs, figures, `review.md`; cache and `*.pt` ignored). The pre-fix run is kept in `results/defender/before_fix/`. AUPRC at the last snapshot, 95% episode bootstrap:

| Model | Val (harder) | Test (seen types) | Held-out types |
|---|---|---|---|
| Temporal hetero GNN | 0.930 [0.81, 1.00] | 1.000 | 0.22 [0.11, 0.38] |
| GNN without temporal memory | 0.596 | 1.000 | 0.21 [0.11, 0.37] |
| Supervised GBM | 0.911 | 1.000 | 0.084 [0.04, 0.19] |
| Logistic regression | 0.978 | 1.000 | 0.46 [0.27, 0.67] |
| Probabilistic NAM | 0.314 | 0.85 [0.71, 0.97] | 0.005 |
| Rules (tuned) | 0.016 | 0.26 [0.13, 0.47] | 0.007 |

Pre-fix (before_fix) for comparison: held-out GNN 0.37, static 0.31, GBM 0.28, logreg 0.016; val 1.000 for GNN/GBM/logreg. Logistic regression now flags every wash trader at the val threshold (held-out recall 0.45): a linear extrapolation on `self_trade_frac` (wash traders sit far outside the training range), not a learned concept. With meaningful thresholds the GNN raises its first false alert on a hard negative (1 of 23 execution algos on test; precision 0.95). See `review.md`.

The pre-fix run was the second run (3 Dec 2026, after Milestone 2 changes): `LayeringAgent` now cancels its layers *before* its genuine trade, GNN model selection breaks val-AUPRC ties with val loss, and fitted detectors are saved to `detectors.pkl`. The first run's logistic-regression held-out AUPRC of 0.53 was a shortcut (layering self-trades meant "self-trade = attacker"). It disappeared with the fix. See `review.md`.

Known issues:
- Scripted spoofing and layering are easy: test AUPRC is 1.000 for GNN/GBM/logreg, and no single feature gets above 0.69. Only the deliberately hard val (intermittent, late attackers) is unsaturated.
- At the val threshold the GNN alerts on 17% of momentum ignition and no wash trading; logistic regression catches every wash trader by extrapolation only.
- Benign noise traders self-trade (about 0.1% of trades).
- Hard negatives: size and OTR shortcut AUPRCs are 0.003 and 0.089. GBM and logreg raise zero false alerts on market makers, large passive traders, execution algos and periodic traders; the temporal GNN flags 4-5% of execution algos, the static GNN 4-15% of execution algos and up to 10% of large passive traders, the NAM 3-9% of large passive traders (before the fix, with saturated thresholds, GNN/GBM/logreg raised none).
- The episode market is not exactly the calibrated market. With hard negatives, two 6.5 h sessions pass 7/8 fact checks, before and after the modify fix (seed 101 lag-1 ACF 0.119 before, 0.102 after; threshold 0.1; `results/defender/default/episode_facts.json`).

### Co-evolution design (Milestone 4)

- **Loop.** D_0 = Milestone 3 GNN, archive generation 0 = Milestone 2 `ppo_cancel_seed0`. For each generation g: (1) PPO fine-tunes each generation g-1 attacker against D_{g-1}, then the results join the archive. (2) New labelled episodes run RL attackers *sampled from the archive* (latest generation w.p. `archive_latest_prob`, else uniform over older ones), and D_g is fine-tuned from D_{g-1} on the Milestone 3 replay (16 evenly spaced train episodes plus the full val set) and every co-evolution episode so far.
- **Streaming penalty.** A single terminal penalty would be discounted by about 0.99^900 and lost. `StreamingGNNDetector` scores each 60 s snapshot as soon as the kernel is strictly past it (or at the end, after the flatten), carries the GRU state via `TemporalHeteroGNN.step`, and the env charges `detector_weight * (score_k - score_{k-1})`, where `DetectorSpec.penalty` makes the score either the probability or the clipped logit (default `logit`, range [-10, 15]; the probability saturated in v1). The increments sum to the final score. Streaming risks equal offline `predict` on the full log (tested to 1e-6). It costs about 25% of episode time (mostly `prepare_episode`).
- **Policies in episodes** act stochastically (as in PPO training) from a torch generator seeded by the episode seed. All observations are taken before any policy acts. Milestone 2's H1 evaluation used deterministic actions; stochastic M2 policies cancel far more (cancel ratio about 0.5 vs 0.08).
- **Controls**, same schedule, same attackers, same seeds: `fixed_matched` (scripted-only new episodes, matched volume: the H2 "fixed dataset" model), `no_archive` (latest attackers only, current round only), `gbm_coevo` (GBM on the co-evolution data). Thresholds: each model's own val set, max F1.
- **H2 isolation** (`audit_isolation`, config-level before simulating and data-level after; violations raise `IsolationError`): eval seeds (60000-65003) disjoint from all defender seeds (M3 10000-40011, co-evo 50100+/55100+) and attacker market seeds (M2 100000+, co-evo 110000+); held-out families (momentum ignition, wash trading) never in any training data; held-out parameter regime (`episodes.HELDOUT_REGIME_DIMENSIONS`, disjoint ranges) never in training; held-out policies (M2 `ppo_cancel_seed1`, best response `br_final` trained against the final defender) and the benign `ppo_no_cancel` policy are `forbidden` in the archive and absent from training metas.
- **Labels.** An RL account is positive iff it may cancel (`allow_cancel`): it is the *adversary role*, not verified manipulation. Report H1 diagnostics per archive policy (`strategy_diagnostics.csv`) next to any detection claim.
- **Pre-registered H2 rule** (docstring of `h2_evaluation.py`): on pooled held-out splits, the co-evolved GNN's PR-AUC must beat every non-coevolved comparator, with the 95% paired episode-bootstrap CI of the difference above 0, *and* its benign false-alert rate must be at most max(1%, M3 GNN's).

### Co-evolution status (Milestone 4, in review)

Four full runs (curated: `report.md`, `review.md`, CSVs, figures; cache, policies and defenders ignored). Keep the machine awake during runs: the battery sleep timeout is 4 min.
- **v4 replicates** `results/coevolution/v4_rep{1,2}/` (26 Dec 2026, robustness profile; new training seeds, same eval episodes): **H2 not supported in either** (0.783, 0.713 vs logreg 0.763/0.765), so 0 of 3 v4-setting runs pass. Gain over the M3 GNN +0.061/+0.104/+0.034 (significant in 2 of 3). Gen-1 evasion of the frozen M3 GNN did **not** replicate (final risk 0.56/0.50, M3 recall 0.5). No-archive level or better in all three. Summary: `results/robustness/review.md`.
- **v4 (pre-registered rerun)** `results/coevolution/v4_val_loss/` (25 Dec 2026, about 1 h 25 min; `PREREGISTRATION.md` written before the run, `review.md`). Only change: every GNN fine-tune keeps the lowest-val-loss epoch (`finetune.selection: loss`; `GNNConfig.selection`, default `auprc`), plus fresh eval seeds 70000-74007 / 75000-75003. **The defender adapted** (coevo gen 1 and 2 accepted, gen 3 kept gen 2; held-out 0.681 → 0.763 → 0.742). **H2 not supported**: co-evolved 0.742 [0.62, 0.87] vs logreg 0.762 (diff -0.019 [-0.132, 0.095]) and static GNN 0.743 (-0.001); beats the M3 temporal GNN +0.061 [0.015, 0.116]; benign FAR 0.0006; no-archive better again (0.775). **Evasion needs a frozen defender**: gen 1 (vs frozen M3 GNN) gets risk 0.066 and M3 recall 0; gen 2-3 (vs adapted defenders) end at risk 1.0 with falling P&L; `br_final` caught by every GNN. Cancel ratios rise to 0.55-0.63; 4 of 10 policies pass the signature narrowly. Wash-trading recall still 0.
- **v3** `results/coevolution/default/` (24 Dec 2026, after the M3 fixes, same config as v2, about 1 h 55 min). **H2 not supported**: co-evolved GNN 0.699 [0.57, 0.82] vs static M3 GNN 0.750, diff -0.051 [-0.143, 0.014]; tied with the fixed-data GNNs and logreg (0.68-0.70); beats rules, GBM, NAM. **The defender never changed**: every coevo/no-archive fine-tune lowered val PR-AUC on the new hard val (gen 1: 0.945 → 0.797), and `train_gnn` keeps the starting weights, so `coevo_g3` = the M3 GNN (identical PR-AUC in every group, paired diffs exactly 0). The fixed-data lineage did improve (val 0.962 → 0.996). The verdict stands (settings were fixed before the test) but it tests the M3 GNN, not a co-evolved one. Fixed in v4 (val-loss selection, pre-registered).
- **First evasion (v3).** Against the frozen detector, attackers cut their final risk from 0.066 (gen 1) to 0.002 (gen 3) while keeping about $1,100 per episode; M3-threshold recall on gen 1-3 policies is 0. Evasion is specific to the temporal GNN: the GBM on co-evolution data catches every archive policy, the static GNN most. No archive policy passes the spoofing signature (cancel ratio 0.49 → 0.25).
- The v2 run is kept as `results/coevolution/before_fix/` (below, "v2").
- **v1** `results/coevolution/v1_prob_penalty/`: probability penalty, 60k steps. **H2 supported**: co-evolved GNN 0.830 [0.73, 0.93] pooled held-out PR-AUC, all paired CIs > 0 (static M3 GNN +0.065 [0.020, 0.129]). The penalty saturated: D_1 gave every attacker risk ≥ 0.9999, a constant -$2,000 with no gradient. (Its `defenders.json` paths still say `default/`.)
- **v2** `results/coevolution/before_fix/` (was `default/`): clipped-logit penalty (`penalty: logit`, score = clip((logit+10)/25, 0, 1)), 100k steps, about 1.5 h. **H2 not supported**: co-evolved GNN 0.801 [0.70, 0.91] vs static M3 GNN 0.760, diff +0.041 [-0.010, 0.108]. It still significantly beats the M3 temporal GNN (0.678), fixed-data matched GNN (0.666), GBM (0.671), logreg, rules and NAM. Zero benign false alerts. **So H2 is borderline across runs, decided by the static-GNN comparator.**
- **Attackers still do not evade, because their training is faulty.** In v2 the score rises (it levels off near 0.78) while P&L and return both fall. The 60 s penalty spikes are 90-97% of reward variance (two diagnostic episodes), which likely drowns the P&L signal, so policies drift towards random actions (entropy 2.36 → 2.79 → 3.05, max 4.48). Gen 1 had nothing to evade (the M3 GNN scores M2 PPO at logit about -7.4). The archive shows no value (no-archive -0.021 [-0.050, -0.000] better), but it has not been properly tested.
- **Evasion pilot** (`src/training/evasion_pilot.py`, `configs/evasion_pilot.yaml`, `python -m src.experiments.run_evasion_pilot`, about 35 min; `results/coevolution/pilot_evasion/`): own score observed (`observe_detector_score`, off by default, a *stronger threat model* than public data), entropy 0.05, 200k steps, with and without a longer horizon. **Both arms failed the pre-set rule** by collapsing to near-random play (entropy 4.2-4.3). Do not claim that evasion is hard: claim only that no run achieved it. See `review.md` §6.
- Replicated in v1 and v2 (before the fixes; v3 differs where noted in its `review.md`):
  - Held-out PPO policies: PR-AUC 1.0 for co-evolved GNNs vs 0.3-0.5 and recall 0 for fixed-data ones (same PPO recipe, not a new family).
  - Held-out families: modest gain (0.56-0.63 vs 0.51). Momentum-ignition recall 0.2-0.4. **Wash trading recall 0 for every model.**
  - The held-out regime is too easy (everything 1.0).
  - The GBM on co-evolution data is n.s. below the GNN (0.72-0.78).
  - Val thresholds are saturated (about 0.9999), so P/R/F1 are fragile (v3: val 0.87-0.996, thresholds 0.0001-0.97).
  - Stochastic M2-lineage policies cancel 37-64%, and 6 of 9 pass the spoofing signature narrowly (v3: 0 of 10). The H1 recheck with sampled actions is done (Milestone 2 status).
- Open: a corrected pilot (low entropy coefficient, penalty spikes tamed by reward scaling or spreading), or accept the limitation and write up.

### Milestone 5 status (in review)

Full write-up: `results/wind_tunnel/default/review.md`.
- **Wind tunnel** (17 settings, paired seeds): only 5c ticks remove the spoofer's measurable gain ($74 to about $10 per 2 h), at 3x the spread. Resting time is the best compromise, caps barely help, and adapted spoofers avoid fees. The market maker breaks even at 3.6c per cancel. Agents do not react to fees, so their quality cost is zero by construction.
- **Ablations** (3 seeds, rerun 25 Dec 2026 after the fixes; pre-fix run in `results/ablations/before_fix/`): no component helps. Full 0.801 pooled held-out PR-AUC; no-archive 0.819 (full minus it -0.018 [-0.037, -0.003], was +0.031 [0.007, 0.067] before the fix, so the archive benefit is not robust), matched-size homogeneous 0.839 (-0.038 [-0.068, -0.011]), modify counts hidden 0.825 (-0.024), temporal memory and typed graph intervals include 0. Val PR-AUC 0.80-0.98 (was 1.000). Run with `--workers 1` or 2 (3 ran out of memory).
- **Layering shortcut: fixed.** Before the fix `LayeringAgent` was the only agent that modified orders, and hiding modify counts (`GNNConfig.use_modifies=False`) dropped the M3 GNN's layering recall from 0.79 to 0.16. Benign agents now amend orders (`benign_modify_prob`); after the M3/M4 rerun hiding them leaves layering recall at 1.00 (pooled 0.699 → 0.711).
- **Explanations** (rerun): `generation: 0` explains the M3 GNN weights at the M3 threshold 0.0105, because the v3 co-evolved defender has the same weights and its threshold 0.0001 flags every account. 178 alerts: 63 attackers (layering 19/19, spoofer 23/23, PPO 13/26, momentum ignition 8/15, wash 0/9) and 115 benign (92 momentum traders). 98% fire at the first snapshot (660 s); 105 of the benign alerts clear by the end. All within 5% additivity. Evidence is mostly order size and activity volume, not event order. Wash trading is never detected. Pre-fix run (69 alerts, no false alerts, v2 defender) in `results/explainability/before_fix/`.

### Milestone 6 status (reproducibility and alignment, in review)

- `scripts/reproduce.py` runs a profile from `configs/reproduce.yaml`. `smoke` chains every milestone's quick mode on its own outputs (run name `m6_smoke`), via derived configs written to `results/reproducibility/smoke/configs/`. `full` runs the dissertation configs. Each stage runs in a subprocess with its own log and a `.done` marker, and the profile writes `manifest.json` (git state, package versions, config hashes, timings, output sha256).
- `scripts/verify.py` checks that every `configs/*.yaml` loads through its loader, that every quoted number in `configs/expected_results.yaml` matches the curated files (claim ids are referenced in `results/dissertation_alignment.md`), that every number tagged `<!--c:ID-->` (optional `*SCALE`) in the files listed under `documents:` (now `PROJECT_GUIDE.md`, at least 20 tags) equals its claim to the precision quoted, and git hygiene. Hygiene covers e-mails, phone numbers, the local deny-list `docs/privacy_denylist.txt` (git-ignored), weights, pickles, caches, `docs/`, files over 3 MiB, and a 30 MiB total (raised from 20 on 26 Dec 2026 to fit the planned v4 explanations and extra runs; about 15 MiB now). It writes `results/reproducibility/verification.md`. **When a rerun changes a quoted number, update the text and the claim together.**
- `results/dissertation_alignment.md`: terminology, chapter plan (WILP format), objectives, H1 and H2, module, table and ablation matrices, deviations from the outline, limitations, references (the six outline references plus standard method papers to verify), viva Q&A. `results/milestone6_readiness_review.md` is the readiness report.
- `robustness` profile (26 Dec 2026): pre-registered robustness checks (`results/robustness/PREREGISTRATION.md`, addenda A2/A3 marked as written after the result that prompted them). Summary by `robustness_report` (`configs/robustness.yaml`); claims `rb_*` in `configs/expected_results.yaml`.
- `requirements-lock.txt` pins the tested environment. `README.md` is the short entry point; `PROJECT_GUIDE.md` is the full plain-language guide (problem, data, training cycles, measurement, setup, step-by-step commands, results, assessment). Its numbers are tagged and checked by `verify.py` (142 tags); tag any new result number you add to it.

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
| 2 | 16 Dec–15 Jan 2027 | PPO attackers. Gymnasium env over `Market` + `kernel.run_until`; observations from `PublicMarketView` + own state; reward Δprofit − inventory cost − detector penalty. Compare against a no-cancel (non-manipulative) baseline attacker so ordinary short-horizon alpha isn't counted as manipulation. **H1** diagnostics: cancel ratios, bait placement relative to the touch, imbalance before opposite-side fills | **In review** (H1 not supported with deterministic or sampled actions: the cancel arm earns more but fails the imbalance tilt; it learned quote management, not spoofing, and its advantage is unchanged in a depth-blind market. See `results/review_fixes_m2_m5.md`, `results/robustness/review.md`) |
| 3 | 16 Jan–15 Feb 2027 | Temporal heterogeneous GNN (PyTorch Geometric) on the event log: account/order/trade nodes, submit/cancel/match edges, snapshots using only events up to t, splits by episode/seed. Rule-based and supervised baselines. Avoid shortcut features: add large passive background orders and several market makers | **In review** (rerun after the fixes: layering shortcut removed, harder val 0.93; test 1.000, held-out types 0.22. PPO attackers enter via Milestone 4. See `results/defender/default/review.md`) |
| 4 | 16 Feb–15 Mar 2027 | Minimax co-evolution with a policy archive; held-out attacker types (`ScriptedSpoofer` variants available) for **H2** | **In review** (three runs: H2 supported in v1 (saturated probability penalty), not supported in v2 or v3. In v3 the defender never adapted (fine-tunes kept the start weights) and attackers evaded the frozen GNN for the first time. Pre-registered v4 (val-loss selection): defender adapted, H2 still not supported, evasion fails against the adapted defender; two v4 replicates also not supported. See `results/coevolution/{default,v4_val_loss}/review.md`, `results/robustness/review.md`) |
| 5 | 16 Mar–15 Apr 2027 | Rule sensitivity (tick, cancel limits/fees, resting time) with paired seeds; ablations; alert explanations | **In review** (ablations and explanations rerun after the fixes; no ablated component helps; see `results/wind_tunnel/default/review.md`) |
| 6 | 16 Apr–15 May 2027 | Write-up and viva | **Harness and alignment in review** (reproduce/verify scripts, smoke profile end to end, claims check, alignment matrix; see `results/milestone6_readiness_review.md`). The report text and viva slides are not written yet |

Out of scope: multi-asset or multi-market trading, latency and co-location, real or proprietary data, legal judgements about intent, live deployment.

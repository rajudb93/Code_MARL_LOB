# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

This is the code for an M.Tech (BITS Pilani WILP, course SSCLZG628T) dissertation: **"Adversarial Multi-Agent Reinforcement Learning for Discovering and Detecting Unknown Market Manipulation Strategies in Limit Order Book Markets"** (Raju Dubey, 2024CM13025). The requirements are in `docs/2024CM13025_Abstract.docx`, and the viva outline is `docs/Outline_Viva_2024CM13025_v2.pptx`.

`docs/` is **git-ignored on purpose**: it holds BITS templates and third-party contact details. It is kept locally for reference only. Read `.docx`/`.pptx` files by unzipping the OOXML (`word/document.xml`, `ppt/slides/slideN.xml`) and stripping the tags.

All data is synthetic. No real exchange data is used.

## Commands

All commands run from the repo root using the venv interpreter (Windows, Python 3.13.7):

```bash
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m pytest                        # full suite (~1.5 min)
.venv/Scripts/python.exe -m pytest -m "not slow"          # dev loop (~40 s), skips the spoofability test
.venv/Scripts/python.exe -m pytest tests/test_order_book.py -k modify
.venv/Scripts/python.exe -m src.experiments.run_calibration --config configs/calibration.yaml --strict
.venv/Scripts/python.exe -m src.experiments.run_calibration --seeds 0 --duration 3600 --run-name quick --no-spoofability
```

- **Calibration** runs 5 held-out seeds plus 10 spoofability arms on 4 worker processes, which takes about 4 minutes. Output goes to `results/calibration/<run_name>/`: `report.md`, `summary.csv`/`.json`, `spoofability.csv`, and one `seed_<s>/` folder per seed with plots, bars and agent P&L. `--strict` exits 1 on any failure; `--workers N` sets parallelism.
- **Parallel runs.** Worker processes must use single-threaded BLAS (`OPENBLAS_NUM_THREADS=1`; the runner sets this). The machine has 16 GB RAM, often with only about 2.5 GB free, and 8 workers with default OpenBLAS threads crashed with "paging file too small". Use 4 or fewer workers.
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
src/attackers/        scripted.py (ScriptedSpoofer); Milestone 2 adds PPO attackers here
src/defender/         Milestone 3: temporal heterogeneous GNN
src/baselines/        Milestone 3: rule-based (OTR, cancel-time) + supervised baselines
src/training/         Milestones 2 and 4: PPO loop, minimax co-evolution, policy archive
src/evaluation/       Milestones 3-5: metrics, held-out evaluation, explanations
src/experiments/      CLI entry points (python -m src.experiments.<name>)
src/utils/            io.py (YAML/JSON helpers)
configs/              YAML experiment configs
tests/                pytest suite
results/              generated outputs (git-ignored except results/calibration/default/)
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
| 2 | 16 Dec–15 Jan 2027 | PPO attackers. Gymnasium env over `Market` + `kernel.run_until`; observations from `PublicMarketView` + own state; reward Δprofit − inventory cost − detector penalty. Compare against a no-cancel (non-manipulative) baseline attacker so ordinary short-horizon alpha isn't counted as manipulation. **H1** diagnostics: cancel ratios, bait placement relative to the touch, imbalance before opposite-side fills | Next |
| 3 | 16 Jan–15 Feb 2027 | Temporal heterogeneous GNN (PyTorch Geometric) on the event log: account/order/trade nodes, submit/cancel/match edges, snapshots using only events up to t, splits by episode/seed. Rule-based and supervised baselines. Avoid shortcut features: add large passive background orders and several market makers | |
| 4 | 16 Feb–15 Mar 2027 | Minimax co-evolution with a policy archive; held-out attacker types (`ScriptedSpoofer` variants available) for **H2** | |
| 5 | 16 Mar–15 Apr 2027 | Rule sensitivity (tick, cancel limits/fees, resting time) with paired seeds; ablations; alert explanations | |
| 6 | 16 Apr–15 May 2027 | Write-up and viva | |

Out of scope: multi-asset or multi-market trading, latency and co-location, real or proprietary data, legal judgements about intent, live deployment.

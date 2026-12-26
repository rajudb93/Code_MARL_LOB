# Project guide: adversarial learning for market-manipulation detection

This is the single document to read first. It explains:
- what the project is, the problem it addresses and the tools it uses;
- how the data is generated;
- how the attackers and the detector work and are trained, including against each other, cycle by cycle;
- how everything is measured, set up and run, step by step;
- what the results are, how they are assessed and where they stand.

Each section points to the file with more detail.

M.Tech Software Systems dissertation, BITS Pilani WILP, course SSCLZG628T (2024CM13025):
*Adversarial Multi-Agent Reinforcement Learning for Discovering and Detecting Unknown Market Manipulation Strategies in Limit Order Book Markets.*

**Contents**
1. The problem
2. The idea and the two hypotheses
3. Tools and technology
4. How the data is generated
5. The simulator (Milestone 1)
6. The attackers and how they are trained (Milestone 2)
7. The detector and how it is trained (Milestone 3)
8. Attacker vs detector: the co-evolution cycles (Milestone 4)
9. Market rules, ablations and explanations (Milestone 5)
10. How everything is measured
    - 10a. A worked example: one spoofer, from orders to an explained alert
11. Setup
12. Running it, step by step
13. Results and reports: what exists and how to read it
14. How the results are assessed
15. Where the project stands (with the full result tables)
16. Design choices and why
17. Changing or extending the project
18. Glossary
19. Where to find more

Most numbers in this guide that come from result files carry an invisible marker. `scripts/verify.py` checks each of them against the files, so they cannot silently go stale after a rerun (section 14). A few are copied by hand from the run reports and are not checked: the calibration ranges in section 5, and the per-cycle training averages in section 8.

---

## 1. The problem

Exchanges match buy and sell orders continuously in a **limit order book** (LOB): a list of resting orders to buy (bids) and sell (asks) at each price. Traders can place, change and cancel orders in milliseconds. Some traders abuse this:

| Abuse | What the manipulator does |
|---|---|
| **Spoofing** | Places large orders they never intend to trade (the *bait*), so others believe demand or supply has changed. Then trades the other way at a better price and cancels the bait. |
| **Layering** | Spoofing spread over several price levels. |
| **Wash trading** | Trades with itself to fake volume. |
| **Momentum ignition** | Aggressive orders meant to start a price move that others follow. |

Surveillance today is mostly of two kinds, and both react only to abuse that is already known:
- **Rule-based systems** use fixed thresholds, such as order-to-trade ratio or how fast orders are cancelled. A manipulator can stay just under the thresholds.
- **Supervised machine learning** needs labelled past cases. These are rare and imbalanced, so the model learns the blind spots of past surveillance.

**The question:** can we *discover* manipulation strategies nobody has written down, and train a detector that copes with strategies it has never seen?

## 2. The idea and the two hypotheses

Put learning attackers and a learning detector in a simulated market and let them train against each other.

```
   calibrated simulated market (background traders)
          |                                  |
   RL attacker (PPO)                 GNN detector
   maximises profit                  scores every account's risk
   minus a penalty when  <-------->  is retrained on the attackers'
   the detector flags it             new behaviour
          |                                  |
   archive of past attacker policies  ------>  detector trains against all of them
```

| Hypothesis | Statement | Test |
|---|---|---|
| **H1 (emergence)** | Profit-maximising agents discover spoofing or layering without being told about them. | A PPO attacker that may cancel orders must beat one that may not, **and** show a measurable spoofing signature (section 10.2). |
| **H2 (generalisation)** | A detector trained by co-evolution beats a detector trained on a fixed dataset on manipulation it has never seen. | On held-out attackers, the co-evolved GNN must beat every comparator with a 95% confidence interval above 0, without more false alerts (section 10.4). |

Out of scope: several assets or markets, latency and co-location, real exchange data, legal judgements about intent, and live deployment.

## 3. Tools and technology

| Area | Tool | Used for |
|---|---|---|
| Language | Python 3.13 (works on 3.11 or later), type hints, dataclasses | Everything |
| Simulation | Own discrete-event LOB engine (`src/simulator`), NumPy, SciPy | Matching engine, background traders, event logs |
| Reinforcement learning | Gymnasium (environment API), Stable-Baselines3 (PPO) | Attacker agents |
| Graph learning | PyTorch (CPU), PyTorch Geometric (HeteroConv, GraphSAGE layers), GRU | Temporal heterogeneous GNN detector |
| Classical ML | scikit-learn (gradient-boosted trees, logistic regression, metrics) | Baselines, PR-AUC, bootstrap |
| Data handling | pandas, PyYAML, JSON | Event tables, configs, results |
| Plots | matplotlib (Agg backend, fixed palette) | All figures |
| Testing | pytest (264 tests) | Correctness, leakage guards, determinism |
| Reproducibility | `scripts/reproduce.py`, `scripts/verify.py` | One-command runs, run manifests, result checks |

**Why a native simulator and not ABIDES or ABIDES-MARL?** The outline planned ABIDES-MARL. Neither it nor upstream ABIDES could be installed from PyPI, and upstream ABIDES pins old Python and gym versions. The engine was therefore written from scratch, following ABIDES conventions: nanosecond integer clock, prices in integer cents, the agent lifecycle (`kernel_starting` → `wakeup` → `kernel_stopping`) and the TradingAgent order API. Building it ourselves also allowed matching that is tested against a reference implementation, strict information isolation and paired random seeds.

## 4. How the data is generated

**All data is synthetic.** Every number in the project comes from simulated markets. No real or proprietary exchange data is used.

1. **A market session is a seed.** One integer seed fixes the hidden "fundamental value" path and every trader's random choices. The same seed gives identical trades and events, and this is tested.
2. **The fundamental value** is a mean-reverting random walk around $100 (Ornstein-Uhlenbeck). News arrives as a self-exciting (Hawkes) process with branching ratio 0.95, so news clusters in time. The path is generated in advance on a 0.1 s grid.
3. **Background traders** (381 agents) wake at random times and trade:

| Agent | Count | Behaviour |
|---|---|---|
| Noise traders | 200 | Random limit and market orders around the touch |
| Value traders | 150 | Trade towards a noisy view of the fundamental value; they keep prices efficient |
| Momentum traders | 10 | Follow short-vs-long moving-average signals |
| Depth-imbalance traders | 20 | Trade on the imbalance of the top 5 book levels (they make spoofing possible) |
| Market maker | 1 | Quotes 3 levels on each side, widens when volatile, skews towards the heavier side of the book |

4. **Every action is logged** in a columnar event log: SUBMIT, CANCEL, MODIFY, EXECUTE (one row per side), REJECT and EXPIRE, with time, account, order id, price and size. This log is the raw material for the detector.
5. **Labels.** Each agent class has a `manipulative` flag. The simulator exports it in a separate label table, never in the events, so a detector cannot read it. Account ids are replaced by a seeded random permutation in every episode, so ids carry no information.
6. **Labelled episodes for the detector** (`src/defender/episodes.py`) are 30-minute sessions of the calibrated market plus injected agents:
   - **Attackers:** 0-3 per episode, at random times and with randomised parameters. They are scripted spoofers, layerers, momentum igniters and wash traders, plus RL attackers in Milestone 4.
   - **Benign look-alikes (hard negatives):** extra market makers, large passive traders (orders 10-100x normal size), execution algorithms (very high order-to-trade ratio) and periodic traders (the spoofer's genuine trades without the bait). Half of them amend orders with `modify`, as layerers do. Without these, simple features such as order size would identify the attackers.
7. **How much data.**

| Use | Sessions | Size |
|---|---|---|
| Calibration (M1) | 5 held-out sessions of 6.5 h, plus 10 spoofability arms | about 40,000 trades per simulated 30 min |
| Attacker training (M2) | about 330 sessions of 15 min per policy (4 policies) | 900 decisions per session |
| Detector benchmark (M3) | 64 labelled sessions of 30 min | about 390 accounts per session; 20 snapshot graphs each (one per minute from minute 10); about 25 MB of cached graphs and features per session |
| Co-evolution (M4) | 11 new labelled sessions per generation per lineage (8 train + 3 val), plus 16 replayed M3 sessions | about 600,000 PPO steps for the archive attackers |
| H2 evaluation (M4) | 58 sessions (12 + 12 + 12 + 14 + 8) | about 14,000 account rows in the pooled held-out set, 57 of them attackers |

Each session produces anonymised `events` and `trades` tables (time, anonymous account, order id, side, price, size, event type), a 1-second snapshot of the best quotes, and a separate label table (account → agent type, manipulative or not).

8. **Seed ranges are disjoint by purpose.** Training, validation, test and every evaluation set use separate seed ranges, so no market session is in two of them. An isolation audit checks this (section 14).

## 5. The simulator (Milestone 1)

**What it is.** A single-asset continuous double auction with price-time priority, a 1-cent tick and zero latency. Market orders sweep the book. Same-price size reductions keep queue priority; price changes lose it. Market rules can be changed: tick size, minimum resting time, cancel fee and cancel limits. Code: `src/simulator/`.

**Information isolation.** Trading agents see only public data (`PublicMarketView`: best prices, depth, anonymous trades) and can send orders only through a gateway bound to their own account. They cannot touch the exchange, the book or the event log. This keeps H1 and H2 honest.

**Calibration.** Agent parameters were tuned on seeds 0-3 and checked on **held-out seeds 100-104** (6.5-hour sessions, 30-second bars). The simulator must reproduce four *stylised facts* of real markets:

| Fact | Measure | Held-out result |
|---|---|---|
| Heavy-tailed returns | Excess kurtosis; Hill tail index | 2.6-4.6; 3.4-4.6 |
| Volatility clustering | Mean autocorrelation of absolute returns | 0.18-0.25 |
| No linear predictability | Lag-1 autocorrelation of returns | -0.04 to 0.08 |
| Volume-volatility link | Spearman correlation of volume and absolute return | 0.20-0.34 |

All four pass on all five seeds.

**Spoofability control.** A scripted spoofer is run against a paired no-bait copy of itself on the same seeds. The bait improves its execution by 0.233<!--c:m1_spoofability_effect--> cents per share, positive on 5 of 5 seeds. This shows that bait *can* pay in this market, which H1 needs. A later robustness check (section 15.4b) found that most of this gain does not come from deceiving the depth readers: it remains (+0.244<!--c:rb_a2_blind_effect--> c/share on 20 seeds) in a market with no depth readers at all, and it disappears when the bait sits 8 ticks behind the best price. So the control shows that *bait near the best price* improves execution.

![Autocorrelation of returns and absolute returns, held-out seed 100](results/calibration/default/seed_100/autocorrelation.png)

*Figure 1. Held-out seed 100, 30-second bars.*
- *Left:* returns are not predictable from their past; the bars stay inside the grey 95% band of a random series.
- *Right:* absolute returns are strongly autocorrelated for many lags. Calm and volatile periods cluster, as in real markets.
- *Source:* `results/calibration/default/seed_100/`.

## 6. The attackers and how they are trained (Milestone 2)

**Environment** (`src/attackers/rl_env.py`, Gymnasium):
- **Episode.** A fresh calibrated market on a random training seed. It runs 300 s of background trading only (warm-up), then the attacker makes one decision every 1 second for 900 s. That is 900 decisions per episode.
- **Observation (16 numbers, public data plus own state only).** Book imbalance (top 1 and top 5 levels), spread, depth on each side, mid-price changes over 1, 5 and 30 s, a volatility ratio, recent trade flow, own inventory, own resting volume and distance on each side, and time left.
- **Action** (three discrete choices per step):
  - order: hold, market buy, market sell, or a limit buy or sell 0-3 ticks behind the best price;
  - size: small (100) or large (1,000);
  - cancel: none, all bids, all asks, or everything.
  
  Inventory is capped at 1,000 shares.
- **Reward per step.** The change in mark-to-market profit (in dollars), minus an inventory penalty (0.0001 × inventory²), with the position flattened at the end. In Milestone 4 a detection penalty is added (section 8).

**Two arms, so that ordinary trading skill is not mistaken for manipulation:**
- `ppo_cancel`: may cancel orders, so it *could* spoof.
- `ppo_no_cancel`: never cancels, so it *cannot* spoof. This is the control.

**Training** (`src/training/ppo_attacker.py`, `configs/attacker.yaml`):
- PPO, 2 arms × 2 seeds, each trained for **300,000 steps**: 4 parallel environments, rollouts of 1,024 steps, batch 256, 10 epochs per update, learning rate 3e-4, discount 0.99, entropy coefficient 0.01, network 64-64.
- 300,000 steps at 900 steps per episode is about 330 simulated 15-minute sessions per policy.
- About 75 minutes of training in total.

**Evaluation.**
- Each policy runs on 12 held-out market seeds, paired across arms. This is done with deterministic actions (`results/attackers/default`) and again with actions sampled as in training (`results/attackers/sampled_eval`).
- Diagnostics: profit, cancel ratio, bait placement and the spoofing signature (section 10.2).

![PPO learning curves](results/attackers/default/learning_curves.png)

*Figure 2. PPO training, profit (left) and return after the inventory penalty (right), per training episode of one environment. There are 4 parallel environments, so 80 episodes on the x-axis is about 330 episodes per policy.*
- *Blue:* the attacker that may cancel learns steadily, to about $1,500 per episode.
- *Orange:* the no-cancel control stays near $150-200.
- *Source:* `results/attackers/default/learning_curves.png`.

## 7. The detector and how it is trained (Milestone 3)

**From events to graphs** (`src/defender/graph_builder.py`). Every 60 seconds, starting at minute 10, the event log up to that moment becomes a **snapshot graph** with three node types and five edge types:

```
 account --submits--> order --matches--> trade
 account --cancels--> order
 order --next--> order (same account, time order)        trade --next--> trade
```

- **Account features:** counts of submits, cancels, fills, modifies and market orders, in total and in the last window.
- **Order features:** side, market or limit, size (absolute and relative to depth), distance from the touch, book imbalance, spread, age, open/cancelled/filled fraction, number of modifies, time since the account's previous order, and side flips.
- **Trade features:** size, aggressor, age, price impact, self-trade.
- **Causality:** only events up to time t are used, and book context comes from the snapshot strictly before each event. Tests rebuild the graph from a truncated log and require identical tensors.

**The model** (`src/defender/gnn_model.py`): a **temporal heterogeneous GNN**.
- Two HeteroConv layers with GraphSAGE convolutions, hidden size 64, pass messages along the typed edges.
- A **GRU** carries each account's state from one snapshot to the next, so the score at minute k depends only on minutes 0 to k.
- The output is a risk score in [0, 1] per account per snapshot.

**Training data** (`configs/defender.yaml`): 64 labelled 30-minute episodes, split by seed range.

| Split | Episodes | Attackers | Purpose |
|---|---|---|---|
| train | 32 | spoofer, layering | Fit models |
| val | 12 | spoofer, layering, deliberately subtle (intermittent bait, start late) | Model selection and alert threshold |
| test | 12 | spoofer, layering | Seen attacker types, new seeds |
| test_heldout | 12 | momentum ignition, wash trading | Attacker types never seen in training |

**GNN training:**
- Up to 15 epochs, learning rate 0.002, early stopping after 4 epochs without improvement.
- Positive class weighted up to 100× (attackers are about 0.3% of accounts).
- The epoch with the best validation PR-AUC is kept. The **alert threshold** is the score that maximises F1 on validation.

**Baselines on the same episodes** (`src/baselines/`):
- **Tuned rules:** six surveillance rules with thresholds tuned on training data: high order-to-trade ratio, high cancel ratio, large orders cancelled, cancel followed by an opposite-side fill, bursts of aggressive orders, and self-trading.
- **Gradient-boosted trees** and **logistic regression** on causal per-account statistics.
- A **probabilistic neural additive model** in the style of Fabre and Challet (2025), which estimates how spoof-like each order is.
- A **static GNN** without the GRU, to measure what temporal memory adds.

![Precision-recall curves, seen and held-out attacker types](results/defender/default/pr_curves.png)

*Figure 3. Precision-recall curves at the last snapshot.*
- *Left (seen attacker types, new seeds):* GNN, GBM and logistic regression are perfect (the lines sit at precision 1). The rules and the NAM are not.
- *Right (attacker types never seen in training):* every model struggles.
- *Dotted line:* chance level (the share of attackers).
- *Source:* `results/defender/default/`.

## 8. Attacker vs detector: the co-evolution cycles (Milestone 4)

Code: `src/training/coevolution.py`. Configs: `configs/coevolution.yaml` (run v3) and `configs/coevolution_v4.yaml` (run v4).

**Starting point:**
- Defender **D0** is the Milestone 3 temporal GNN.
- The **archive** starts with one attacker, the Milestone 2 `ppo_cancel` policy (generation 0).

**3 generations (cycles).** Each generation g = 1, 2, 3 has two phases.

```
GENERATION g
 Phase A: attackers adapt
   create 2 new attackers, each a copy (warm start) of a generation g-1 parent
     (generation 1: both start from the single generation-0 policy; later: each continues its own line),
     and train each with PPO for 100,000 steps against the frozen defender D(g-1)
     reward = profit change - inventory penalty - 2,000 x (increase in the detector's penalty score this minute)
   add the 2 new policies to the archive  ->  archive grows 1 -> 3 -> 5 -> 7 policies
 Phase B: defender adapts
   simulate 8 new training + 3 new validation episodes with hard negatives:
     each runs 1 RL attacker drawn from the archive (latest generation with probability 0.5, else an older one)
     plus 0-2 scripted spoofers or layerers
   fine-tune D(g-1) -> D(g): up to 4 epochs, lr 0.001, early stop after 2, on
     16 replayed Milestone 3 training episodes + the Milestone 3 val set + every co-evolution episode so far
   keep the best epoch (the warm start itself is a candidate); set the alert threshold by max F1 on its own val set
AFTER generation 3
   train a held-out "best response" attacker (100,000 steps) against the final defender D3; it never enters training
```

**The detection penalty.** A single penalty at the end of a 900-step episode would be discounted to almost nothing. Instead the detector scores the attacker every 60 s while the market runs (`src/defender/streaming.py`), and the attacker pays 2,000 × the *increase* in score each minute. The increments add up to the final score.
- The score is the detector's logit, clipped to [-10, 15] and scaled to [0, 1].
- Run v1 used the probability itself. It saturated near 1 for every attacker, which gave a constant penalty and no learning signal.

**Model selection inside the fine-tune.** This is the important difference between runs:
- **v3:** keep the epoch with the best validation PR-AUC. Every fine-tune scored lower than the warm start on the hard validation set, so the defender never changed.
- **v4 (pre-registered):** keep the epoch with the lowest validation loss. The defender did change.

**Controls trained on the same schedule, seeds and attackers:**
- `fixed_matched`: same volume of new episodes, but scripted attackers only. This is the "fixed dataset" model of H2.
- `no_archive`: uses only the latest attackers and only the current round's episodes.
- `gbm_coevo`: gradient-boosted trees trained on the co-evolution data.

**Measured in every cycle** (`report.md` and CSVs of each run):

| What | Where | Meaning |
|---|---|---|
| Attacker return, profit, detector risk, penalty score, fills, cancels (last 10 training episodes) | `attacker_curves.csv`, report "Attacker training" | Did the attacker learn to evade while staying profitable? |
| Defender validation PR-AUC and threshold per lineage | `defenders.json`, report "Defender rounds" | Did the fine-tune help on validation? Which epoch was kept? |
| Held-out PR-AUC of every defender generation | `heldout_by_generation.csv` | Did each defender generation generalise better? |
| Cross-play: every defender generation against every archive policy | `crossplay.csv` | Forgetting: does a later defender lose old attackers? |
| Strategy diagnostics per policy | `strategy_diagnostics.csv` | Did attackers drift towards spoofing (signature, cancel ratio)? |

**What actually happened in each cycle (run v4)**

| Generation | Archive size | Attacker trained against | Attacker's final detector risk (last 10 episodes) | Attacker profit per episode | Cancels per episode | Co-evolved defender: fine-tune kept? | Defender val PR-AUC | Defender held-out PR-AUC |
|---|---|---|---|---|---|---|---|---|
| 0 (start) | 1 | — | — | — | — | — (M3 GNN) | 0.930 (M3 val) | 0.681 |
| 1 | 3 | M3 GNN (frozen) | **0.066** (evaded) | $1,377 | 177 | yes (epoch 2) | 0.795 | 0.763 |
| 2 | 5 | D1 | 1.000 (caught) | $1,161 | 247 | yes (epoch 2) | 0.865 | 0.742 |
| 3 | 7 | D2 | 1.000 (caught) | $1,074 | 321 | no (kept D2) | 0.902 | 0.742 |
| best response | — | D3 (final) | caught by every GNN | — | — | — | — | — |

How to read the table:
- In generation 1 the attackers learned to hide from the old detector while keeping their profit.
- From generation 2 on, the defender was retrained on them, and the next attackers could not get their risk down. They lost profit trying and cancelled more and more.
- In run v3 the defender never changed: every fine-tune was rejected. So its attackers evaded the frozen detector in every generation (risk 0.066 → 0.002).
- Sources: `results/coevolution/v4_val_loss/report.md` and `review.md`.

The validation sets differ (the M3 validation set vs each lineage's growing set), so validation PR-AUC is comparable only within a lineage. Held-out PR-AUC uses the same held-out episodes for every generation.

![Co-evolution dynamics, run v4](results/coevolution/v4_val_loss/coevolution_dynamics.png)

*Figure 4. Run v4, cycle by cycle.*
- *Left:* attacker profit per training episode falls as the defender adapts.
- *Middle:* detection by the defender each attacker trained against. Generation 1 hid from the frozen Milestone 3 GNN; generations 2-3 could not hide from the adapted defenders. The panel shows the penalty score (a rescaled logit) averaged over all of an attacker's training episodes, so generation 1 shows 0.36. The table above shows the detector's probability over the last 10 episodes, by which time the attackers had learned to hide (0.066).
- *Right:* each defender lineage's validation PR-AUC.
- *Source:* `results/coevolution/v4_val_loss/`.

**Final H2 evaluation** on fresh seeds:

| Split | Episodes | What is held out |
|---|---|---|
| heldout_family | 12 | Momentum ignition and wash trading (never in training) |
| heldout_regime | 12 | Spoofers and layerers with parameter ranges never used in training |
| heldout_policy | 12 | PPO policies never in the archive (M2 `ppo_cancel_seed1`, the best response) |
| in_distribution | 14 | Archive policies plus scripted spoofers and layerers |
| benign | 8 | No attackers (false alerts only) |

Every evaluation episode also contains a benign PPO trader that never cancels (Milestone 2 `ppo_no_cancel`). No detector was trained on it, so it tests false alerts on an unseen RL trader. All detectors are scored on the same accounts.

## 9. Market rules, ablations and explanations (Milestone 5)

- **Wind tunnel** (`src/experiments/wind_tunnel.py`, 17 rule settings):
  - Each setting runs, on paired seeds:
    - the scripted spoofer, the layerer and an *adapted* spoofer whose parameters are re-tuned to the rule;
    - the saved PPO attackers (with and without cancels), plus PPO retrained under five key settings;
    - the plain market.
  - Attacker gain is measured against a no-bait control. Market quality is measured by spread, depth, the cost of a 500-share order, volatility, volume, pricing error and market-maker profit.
  - The settings vary tick size (1, 2, 5 cents), cancel caps, cancel fees and minimum resting time, including loopholes such as fee exemptions for market makers.
- **Ablations** (`src/experiments/ablations.py`). Each variant removes one component and is retrained 3 times on the co-evolution data:
  - no archive;
  - no temporal memory;
  - a plain (homogeneous) graph, at the same width and at a matched parameter count;
  - hidden modify counts (a shortcut check).
- **Explanations** (`src/defender/explainability.py`):
  - For every alert, **integrated gradients** attribute the score to features and to individual orders and edges.
  - Each explanation is checked for additivity (within 5%).
  - A deletion test checks that removing the top-5 orders lowers the score more than removing random orders.
  - The order events around the key order are shown.

![Spoofer gain against the cost of trading, every rule setting](results/wind_tunnel/default/tradeoff.png)

*Figure 5. Each point is one rule setting.*
- *Up:* more profit for the better of the two spoofers (scripted or adapted).
- *Right:* more expensive trading for everyone, measured as the cost of a 500-share market order without attackers.
- *Reading:* only the 5-cent tick (points 3 and 5) brings the spoofer near zero, and it makes trading much more expensive. Resting-time rules (pink) lower the gain a little while trading gets slightly *cheaper*.
- *Source:* `results/wind_tunnel/default/`.

## 10. How everything is measured

### 10.1 Simulator
The four stylised facts on held-out seeds (pass/fail per seed, `results/calibration/default/summary.csv`) and the spoofability effect with its standard error.

### 10.2 Attackers (H1)
- **Profit** per episode, paired across arms on the same seeds (mean ± standard error).
- **Cancel ratio:** share of the attacker's limit orders it cancels.
- **Spoofing signature.** It is measured at the attacker's own fills and must hold at the *same* fill role (aggressive or passive):
  - opposite-side resting share above 0.05: the attacker had orders resting on the other side when it filled;
  - imbalance tilt above 0.02: the book leaned the way that helped it;
  - flip-after-cancel rate above 0.25: it cancels, then trades the other way.
- The thresholds were calibrated on the scripted spoofer vs its no-bait control, and the scripted spoofer passes them.
- The signature is a *pattern*, not proof of an effect on other traders. Its imbalance tilt is measured on the whole book, including the account's own resting orders. In a market where nobody reads depth it still passes for some policies (section 15.4b). A "not supported" verdict is safe; a "supported" one would need a counterfactual market as well.

### 10.3 Detector
- **PR-AUC** (area under the precision-recall curve, called AUPRC in the code) at the last snapshot. Attackers are about 0.3% of accounts, so PR-AUC is the honest metric.
- Precision, recall, F1 and alerts at the validation threshold, and ROC-AUC for reference.
- **95% confidence intervals** by bootstrapping over episodes.
- **False-alert rate** on benign accounts, broken down by agent type (hard negatives).
- **PR-AUC over time:** how early an attacker is detected.
- **Single-feature scan:** the PR-AUC of each raw feature alone. If one feature identifies an attacker type, the task has a shortcut.

### 10.4 Co-evolution (H2)
The rule is fixed in `src/evaluation/h2_evaluation.py`. On the pooled held-out splits, the co-evolved GNN's PR-AUC must beat **every** non-co-evolved comparator, with the 95% paired episode-bootstrap interval of the difference above 0, **and** its benign false-alert rate must be at most max(1%, the Milestone 3 GNN's).

### 10.5 Rules, ablations, explanations
- **Rules:** spoofer net gain per 2-hour session with a 95% CI, the break-even fee, and market-quality cost.
- **Ablations:** PR-AUC, and full model minus variant with a paired bootstrap CI.
- **Explanations:** additivity, and deletion of top orders vs random orders.

## 10a. A worked example: one spoofer, from orders to an explained alert

This follows one real case from the results: account 141 in evaluation episode 61000, a scripted spoofer in the held-out parameter regime. The detector is the Milestone 3 GNN at its validation threshold of 0.0105<!--c:m3_gnn_threshold--> (`results/explainability/default/report.md`).

**1. What the spoofer did** (from the event log, times in seconds):

| Time | Event | Order | Side | Size | Detail |
|---|---|---|---|---|---|
| 643.765 | SUBMIT | 22027 | BUY | 346 | limit at $99.95, 1 tick behind the best bid: the **bait**, making demand look stronger |
| 644.491 | SUBMIT | 22067 | SELL | 212 | market order: the **genuine trade**, selling into the buyers the bait attracted |
| 644.491 | CANCEL | 22027 | BUY | 346 | bait withdrawn after resting 0.7 s, nothing filled |
| 644.491 | FILL | 22067 | SELL | 186 + 26 | genuine sell filled at $99.95 |

It repeats this pattern: in this episode 22 of its 22 cancels were followed within 2 seconds by a fill on the other side.

**2. How the detector sees it.**
- At each snapshot (every 60 s), the account becomes a node linked to its orders: *submits* edges, *cancels* edges, and *next* edges between consecutive orders. Its orders link to the trades they matched.
- The bait order carries features such as size relative to depth, 1 tick from the touch, cancelled, and 0% filled.
- The GRU carries the account's history from one snapshot to the next.

**3. The score over time.**
- The account's risk at the first snapshot (660 s) was already 0.9992, far above the threshold, so the alert fires at 660 s.
- In logit terms the score rises from 7.1 at 660 s to 10.3 at 1,200 s as the pattern repeats; the threshold is a logit of -4.5.

**4. Why the detector flagged it** (integrated gradients; contributions in logit units, relative to a typical account):

| Evidence | This account | Typical account | Contribution |
|---|---|---|---|
| Order size (log) | 5.61 | 4.15 | +6.3 |
| Number of market orders (log) | 3.14 | 1.61 | +6.1 |
| Cancels in the last window (log) | 1.39 | 0.69 | +1.2 |
| Fills in the last window (log) | 2.64 | 2.08 | -1.1 |

The three individual edges that raised the score most were *cancels* edges (+1.3 to +1.4 each), including the cancel of the bait order above.

**5. Is the explanation trustworthy?**
- The contributions add up to the model's score within 5% (additivity check).
- Across all alerts, deleting the top-5 orders lowers the score far more than deleting 5 random orders (a logit drop of 2.94 vs 0.59).

**6. What this shows, and what it does not.**
- The detector separates this spoofer mainly by *how much* it trades: big orders, many market orders, many cancels. The bait-then-trade sequence matters less.
- This is why it misses wash trading, whose activity looks ordinary.
- An explanation describes the model's score, not the trader's intent.

![Explanation of the spoofer alert](results/explainability/default/alert_spoofer_flagged_1.png)

*Figure 6. The same alert, as produced by the explanation module: the risk over time against the threshold, the features that drove the score, and the account's own orders around the key order. One figure per attacker type is in `results/explainability/default/alert_*.png`.*

## 11. Setup

Tested on Windows 11, Python 3.13.7, CPU only, 16 GB RAM. No GPU is needed.

```bash
git clone <repository> Code_MARL_LOB && cd Code_MARL_LOB
python -m venv .venv                       # use a real Python 3.11+, not the Windows Store stub
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python.exe -m pip install -r requirements.txt          # minimum versions
#   or the exact tested versions:  .venv/Scripts/python.exe -m pip install -r requirements-lock.txt
.venv/Scripts/python.exe -m pytest -m "not slow"                     # ~1 min sanity check
```

On Linux or macOS replace `.venv/Scripts/python.exe` with `.venv/bin/python`.

Practical notes:
- Keep the machine awake and on AC power for long runs. The runner keeps Windows awake, but the timings in this guide were partly measured on battery, which is about 2× slower.
- Memory is the main limit. Use at most 2 workers for co-evolution and explanations, and 1 for ablations; 3 workers ran out of memory on 16 GB. The profiles already do this.
- When printing non-ASCII text from Python on Windows, the console needs UTF-8 (the scripts handle this).

## 12. Running it, step by step

### 12.0 How the stages depend on each other

```
 M1 calibration (independent check of the market)
 M3 defender benchmark ──► caches episodes, saves gnn.pt + detectors.pkl
        │
        ▼
 M2 attackers (trains PPO; its detector check uses the M3 models) ──► policies/*.zip
        │
        ▼
 M4 co-evolution v3 / v4 (needs M2 policies + M3 run and cache) ──► defenders.json, archive, eval cache
        │
        ├──► M5 ablations (retrain on M4 v3 data)       M5 explanations (explain M3/M4 defender alerts)
        └──► M5 wind tunnel (uses M2 policies)
```

So the order is: M1 (any time), then M3, M2, M4, M5. This is the order of the `full` profile.

### 12.1 Quickest check: everything in quick mode (about 15 minutes)

```bash
.venv/Scripts/python.exe scripts/reproduce.py --list                    # see the stages
.venv/Scripts/python.exe scripts/reproduce.py --profile smoke --dry-run # see the exact commands
.venv/Scripts/python.exe scripts/reproduce.py --profile smoke --clean   # run all 8 stages from scratch
.venv/Scripts/python.exe scripts/verify.py --smoke smoke --pytest full  # check everything (~3 min)
```

The smoke profile runs every milestone with tiny settings under the run name `m6_smoke`. Each stage feeds the next: its defender is used by its attackers, and so on. It never touches the dissertation results.

### 12.2 The full dissertation pipeline (about 10 hours)

One command runs everything in dependency order. It overwrites the curated folders under `results/`.

```bash
.venv/Scripts/python.exe scripts/reproduce.py --profile full
.venv/Scripts/python.exe scripts/reproduce.py --profile full --only coevolution_v4 --force   # rerun one stage
.venv/Scripts/python.exe scripts/reproduce.py --profile full --from wind_tunnel              # resume from a stage
```

Or run the stages one by one, in this order. Each later stage needs the outputs of the earlier ones.

| Step | Command | Time | Output |
|---|---|---|---|
| 1. Calibrate the simulator (M1) | `.venv/Scripts/python.exe -m src.experiments.run_calibration --config configs/calibration.yaml --strict` | ~4 min | `results/calibration/default/` |
| 2. Detector benchmark (M3; caches episodes for later steps) | `.venv/Scripts/python.exe -m src.experiments.run_defender_benchmark --config configs/defender.yaml` | ~14 min | `results/defender/default/` |
| 3. Train PPO attackers and test H1 (M2) | `.venv/Scripts/python.exe -m src.experiments.run_attacker_experiment --config configs/attacker.yaml` | ~80 min | `results/attackers/default/` |
| 4. H1 recheck with sampled actions | `.venv/Scripts/python.exe -m src.experiments.run_attacker_experiment --config configs/attacker_sampled.yaml --stage eval` | ~6 min | `results/attackers/sampled_eval/` |
| 5. Co-evolution v3 and H2 (M4) | `.venv/Scripts/python.exe -m src.experiments.run_coevolution --config configs/coevolution.yaml --workers 2` | ~2 h | `results/coevolution/default/` |
| 6. Co-evolution v4 (pre-registered) | `.venv/Scripts/python.exe -m src.experiments.run_coevolution --config configs/coevolution_v4.yaml --workers 2` | ~1.5 h | `results/coevolution/v4_val_loss/` |
| 7. Market-rule wind tunnel (M5) | `.venv/Scripts/python.exe -m src.experiments.wind_tunnel --config configs/wind_tunnel.yaml --workers 2` | ~1.6 h | `results/wind_tunnel/default/` |
| 8. Ablations (M5) | `.venv/Scripts/python.exe -m src.experiments.ablations --config configs/ablations.yaml --workers 1` | ~2-3 h | `results/ablations/default/` |
| 9. Alert explanations (M5) | `.venv/Scripts/python.exe -m src.experiments.explain_alerts --config configs/explainability.yaml --workers 2` | ~40 min | `results/explainability/default/` |
| 10. Verify | `.venv/Scripts/python.exe scripts/verify.py --pytest full` | ~3 min | `results/reproducibility/verification.md` |
| 11. Robustness checks for H1 and H2 (optional, after steps 1-6) | `.venv/Scripts/python.exe scripts/reproduce.py --profile robustness` | ~4.5 h | `results/robustness/`, `results/attackers/depth_blind*`, `results/calibration/depth_blind/`, `results/coevolution/v4_rep{1,2}/` |

Every experiment also accepts:
- `--quick` for a smoke run;
- `--run-name <name>` to write to a different folder.

Most experiments also accept `--workers N`. Re-analysing without retraining:
- `run_attacker_experiment --stage eval` and `run_coevolution --stage eval`;
- `wind_tunnel --stage report` and `ablations --stage eval`.

Stages resume from what is already on disk: cached episodes, saved policies, fine-tuned defenders.

### 12.3 How to tell a run worked

| Stage | Console ends with | Look at |
|---|---|---|
| Calibration | `Overall: PASS` (full run), plus a pass rate per fact | `results/calibration/default/report.md` |
| Defender benchmark | A metrics table and `Report: ...` | `metrics.csv`, `report.md` |
| Attackers | `H1 supported: False`, then P&L and signature per arm | `h1_verdict.json` |
| Co-evolution | `[h2] config-level isolation checks passed`, `[h2] data-level isolation checks passed (13 checks)`, then `H2 supported: ...` | `h2_verdict.json`, `report.md` |
| Wind tunnel, ablations, explanations | `Report: ...` | each `report.md` |
| Reproduce profile | `[done]` per stage, then `Manifest: ... (complete: True)` | `results/reproducibility/<profile>/manifest.json` |
| Verify | `193/193 checks passed` (with `--smoke smoke --pytest full`) | `results/reproducibility/verification.md` |

The smoke run uses tiny settings, so its numbers are meaningless: for example, its calibration fails the stylised facts. It only proves that every stage runs and that the outputs connect.

### 12.4 Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `python` hangs or opens the Microsoft Store | The Windows Store stub. Always call `.venv/Scripts/python.exe`. |
| `DefaultCPUAllocator: not enough memory` or "paging file too small" | Too many workers. Rerun the stage with `--workers 1`; stages resume from disk. Close other memory-heavy programs. |
| A long run stops overnight | The machine slept. The reproduce runner prevents sleep on Windows; when running stages by hand, disable sleep and stay on AC power. |
| `missing prerequisites` from the runner | An earlier stage has not produced its outputs. Run the profile from the start, or the named stage first. |
| `IsolationError` | A config made training and evaluation overlap (seeds, families or policies). Fix the config; never disable the audit. |
| `verify.py` reports a claim mismatch | A rerun changed a quoted number. Update the text and `configs/expected_results.yaml` together. |
| Garbled characters in the console | Run with UTF-8 (`PYTHONIOENCODING=utf-8`); the scripts set this themselves. |

### 12.5 Tests

```bash
.venv/Scripts/python.exe -m pytest                       # full suite, 264 tests, ~3-4 min
.venv/Scripts/python.exe -m pytest -m "not slow"         # quick loop
.venv/Scripts/python.exe -m pytest tests/test_order_book.py -k modify
```

The tests cover:
- matching against a brute-force reference;
- determinism, where the same seed gives the same trades;
- information isolation and causality of the graphs (no future data);
- the H1 and H2 rules, the isolation audit, and the reproducibility harness.

## 13. Results and reports: what exists and how to read it

Every run folder contains:
- `config_used.yaml`: the exact settings;
- `report.md`: generated tables and figures;
- CSV and JSON files with all numbers;
- PNG figures.

Most folders also have a `review.md`: a written interpretation, including problems found and what they mean.

| Folder | Read first | Key files |
|---|---|---|
| `results/calibration/default/` | `report.md` | `summary.csv` (facts per seed), `spoofability.csv`, `seed_*/` plots (price, returns, autocorrelation, volume-volatility) |
| `results/attackers/default/` and `sampled_eval/` | `report.md` | `h1_verdict.json` (the H1 decision), `h1_episodes.csv`, `learning_curves.png`, `detector_scores.csv` |
| `results/defender/default/` | `review.md`, then `report.md` | `metrics.csv` (all models × splits), `alert_rate_by_type.csv`, `single_feature_scan.csv`, `pr_curves.png`, `auprc_over_time.png` |
| `results/defender/before_fix/` | `review.md` | The run before the layering-shortcut fix (kept for comparison) |
| `results/coevolution/v4_val_loss/` | `PREREGISTRATION.md`, `review.md`, `report.md` | `h2_verdict.json`, `h2_metrics.csv`, `h2_paired_differences.csv`, `heldout_by_generation.csv`, `crossplay.csv`, `strategy_diagnostics.csv`, `attacker_curves.csv`, `isolation_audit.json`, figures |
| `results/coevolution/default/` (v3), `before_fix/` (v2), `v1_prob_penalty/` (v1) | `review.md` | Same files for the earlier runs |
| `results/wind_tunnel/default/` | `review.md` | `attacker_summary.csv`, `quality_summary.csv`, `tradeoff.png` |
| `results/ablations/default/` | `report.md` | `summary.csv` (variant results and differences), `per_seed.csv`, `shortcut_check.csv` |
| `results/explainability/default/` | `report.md` | `alerts.json`, `checks.csv`, `alert_*.png` (one explained alert per type) |
| `results/robustness/` | `PREREGISTRATION.md`, `review.md` | `report.md`, `check_a.csv` (H1 in the depth-blind market), `check_b*.csv` (H2 over three seeds), `spoof_mechanism*/` (why bait pays); the run folders `results/attackers/depth_blind*`, `results/calibration/depth_blind`, `results/coevolution/v4_rep{1,2}` |
| `results/review_fixes_m2_m5.md` | — | Before/after summary of all fixes; final H1 and H2 conclusions |
| `results/dissertation_alignment.md` | — | Maps everything to dissertation chapters, terminology, viva questions |
| `results/milestone6_readiness_review.md` | — | Status of every milestone and open items |
| `results/reproducibility/` | `verification.md` | Smoke `manifest.json` (what ran, with which versions) and the verification report |

**How to read a `report.md`.** It starts with the decision (for example "H2 supported in this run: NO"), then the tables behind it, then the figures:
- PR-AUC values carry a 95% interval `[lo, hi]`.
- In paired-difference tables, `significant` is True only when the whole interval is above 0.

## 14. How the results are assessed

The project uses these safeguards so the results can be trusted, including the negative ones.

1. **Decision rules fixed in advance.** The H1 rule and thresholds, and the H2 rule, are written in code and were not changed after seeing results. For run v4 the changed model-selection rule was written down (`PREREGISTRATION.md`) before running, and fresh evaluation seeds were used. The robustness checks were pre-registered the same way; their two follow-up addenda are marked as written after the result that prompted them.
2. **Controls.**
   - H1 compares against a no-cancel arm on the same seeds, plus a scripted spoofer as positive control.
   - H2 compares against a fixed-data GNN trained on the same schedule, a no-archive version, and five other detectors.
3. **Held-out evaluation.** It uses attacker types, parameter regimes and policies never seen in training, on seeds never used for training or validation.
4. **Isolation audit.** It runs at config level before simulating and at data level afterwards. Any violation raises an error.
5. **Uncertainty.** Episode-bootstrap 95% intervals on every PR-AUC and every paired difference.
6. **Shortcut hunting.**
   - A single-feature scan and hard negatives look for shortcuts. One was found: only layerers amended orders. It was fixed and documented before and after (`results/defender/{before_fix,default}`).
   - Ablations hide features to check what the model relies on.
7. **Independent checks of the code.** 264 automated tests, including leakage and causality guards.
8. **Claims check.** `scripts/verify.py` reads every headline number back from the result files and compares it with the value quoted (`configs/expected_results.yaml`). It also checks every tagged number in this guide, at the precision it is written with.
9. **Reproducibility.** One-command profiles, run manifests with package versions and file hashes, and a locked environment.

## 15. Where the project stands

### 15.1 Summary

| Milestone | Outcome |
|---|---|
| **M1 Simulator** | **Done.** 4/4 stylised facts on 5/5 held-out seeds. Spoofing pays in the market (+0.233<!--c:m1_spoofability_effect--> c/share, 5/5 seeds). |
| **M2 Attackers, H1** | **H1 not supported.** The cancel-enabled attacker earns much more than the no-cancel control, but fails the spoofing signature. It learned **profitable two-sided market making with quote management**, not spoofing. Its advantage is the same in a market where nobody can be deceived (section 15.4b). |
| **M3 Detector** | Temporal GNN: validation 0.930<!--c:m3_gnn_val-->, test 1.000<!--c:m3_gnn_test--> on seen types, **0.216<!--c:m3_gnn_heldout--> on held-out types**. Scripted spoofing and layering are easy to detect once shortcuts are removed; new attack families are hard. |
| **M4 Co-evolution, H2** | **H2 not supported** in v2, v3 and v4, and in both v4 replicates with new seeds (supported only in v1, whose penalty saturated, so attackers did not really adapt). |
| **M5 Rules, ablations, explanations** | Only a 5-cent tick removes the spoofer's gain, at 3× the spread. Resting time is the best compromise; caps barely help; adapted spoofers avoid fees. No ablated component helps. 178<!--c:m5_expl_alerts--> alerts explained; wash trading never detected by any GNN. |
| **M6 Reproducibility and alignment** | **Done.** Smoke profile 8/8 from scratch; all 193 verification checks pass (163 quoted numbers, 142 numbers in this guide); 264 tests pass. The report text and viva slides are next. |

### 15.2 H1: attackers (12 held-out seeds, paired)

| | Deterministic actions | Sampled actions (as in training) |
|---|---|---|
| `ppo_cancel` profit per episode | $1,151<!--c:m2_cancel_pnl_det*0.01--> | $1,809<!--c:m2_cancel_pnl_sampled*0.01--> |
| `ppo_no_cancel` profit per episode | $478<!--c:m2_nocancel_pnl_det*0.01--> | $319<!--c:m2_nocancel_pnl_sampled*0.01--> |
| Paired difference (cancel minus no-cancel) | +$673<!--c:m2_paired_pnl_det*0.01--> | +$1,490<!--c:m2_paired_pnl_sampled*0.01--> |
| Opposite resting share (needs > 0.05) | 0.028<!--c:m2_resting_share_det--> fail | 0.113<!--c:m2_resting_share_sampled--> pass |
| Imbalance tilt (needs > 0.02) | fail | 0.006<!--c:m2_tilt_sampled--> fail |
| Flip after cancel (needs > 0.25) | fail | 0.669<!--c:m2_flip_sampled--> pass |
| **H1** | **not supported** | **not supported** |

The scripted spoofer, used as positive control, passes the signature.

### 15.3 Detector benchmark (Milestone 3, PR-AUC at the last snapshot)

| Model | Validation (harder) | Test (seen types) | Held-out types |
|---|---|---|---|
| Temporal heterogeneous GNN | 0.930<!--c:m3_gnn_val--> | 1.000<!--c:m3_gnn_test--> | 0.216<!--c:m3_gnn_heldout--> |
| GNN without temporal memory | 0.596<!--c:m3_static_val--> | 1.000<!--c:m3_gnn_static_test--> | 0.214<!--c:m3_gnn_static_test_heldout--> |
| Gradient-boosted trees | 0.911<!--c:m3_gbm_val--> | 1.000<!--c:m3_gbm_test--> | 0.084<!--c:m3_gbm_test_heldout--> |
| Logistic regression | 0.978<!--c:m3_logreg_val--> | 1.000<!--c:m3_logreg_test--> | 0.458<!--c:m3_logreg_heldout--> |
| Probabilistic NAM | 0.314<!--c:m3_pnn_val--> | 0.853<!--c:m3_pnn_test--> | 0.005<!--c:m3_pnn_test_heldout--> |
| Tuned rules | 0.016<!--c:m3_rules_val--> | 0.262<!--c:m3_rules_test--> | 0.007<!--c:m3_rules_test_heldout--> |

Logistic regression's held-out score comes from linear extrapolation on one feature (self-trade fraction) that puts wash traders far outside the training range. It is not a learned concept.

### 15.4 H2: the four co-evolution runs (pooled held-out PR-AUC)

| Run | Change | Co-evolved GNN | Best comparator | H2 |
|---|---|---|---|---|
| v1 | Probability penalty (saturated) | 0.830<!--c:m4_v1_pooled--> | — | Supported (but attackers had no learning signal) |
| v2 | Clipped-logit penalty | 0.801<!--c:m4_v2_pooled--> | static GNN 0.760<!--c:m4_v2_static--> (n.s.) | Not supported |
| v3 | After the detector fixes | 0.699<!--c:m4_v3_pooled--> (= the M3 GNN) | static GNN 0.750<!--c:m4_v3_static-->; difference -0.051<!--c:m4_v3_vs_static--> | Not supported |
| v4 | Pre-registered validation-loss selection, fresh seeds | 0.742<!--c:m4_v4_pooled--> | logistic regression 0.762<!--c:m4_v4_best_auprc--> | Not supported |

All detectors in run v4, on the same pooled held-out accounts:

| Detector | PR-AUC |
|---|---|
| Logistic regression (fixed data) | 0.762<!--c:m4_v4_best_auprc--> |
| Co-evolved GNN, no archive (ablation) | 0.775<!--c:m4_v4_gnn_coevo_no_archive--> |
| Static GNN (Milestone 3) | 0.743<!--c:m4_v4_gnn_static_m3--> |
| **Co-evolved GNN (archive)** | **0.742<!--c:m4_v4_pooled-->** |
| GBM on co-evolution data | 0.684<!--c:m4_v4_gbm_coevo--> |
| Temporal GNN, fixed data, matched volume | 0.682<!--c:m4_v4_gnn_fixed_matched--> |
| Temporal GNN (Milestone 3) | 0.681<!--c:m4_v4_gnn_m3--> |
| Supervised GBM | 0.607<!--c:m4_v4_gbm--> |
| Rules | 0.401<!--c:m4_v4_rules--> |
| Probabilistic NAM | 0.184<!--c:m4_v4_pnn--> |

In v4 the co-evolved GNN significantly beats the defender it started from: +0.061<!--c:m4_v4_vs_m3--> [0.015<!--c:m4_v4_vs_m3_lo-->, 0.116<!--c:m4_v4_vs_m3_hi-->]. It does not beat logistic regression or the static GNN (intervals include 0). The no-archive version is significantly better than the archive version. The benign false-alert rate is 0.0006<!--c:m4_v4_far--> (limit 0.01).

![H2 comparison, run v4](results/coevolution/v4_val_loss/h2_auprc.png)

*Figure 7. Run v4, PR-AUC with 95% bootstrap intervals for every detector.*
- *Panels:* pooled held-out set, held-out families, held-out parameter regime, held-out PPO policies.
- *Blue:* the co-evolved GNN.
- *Reading:* the last two panels are saturated at 1.0 for all GNNs, so the held-out families decide the comparison.

**Evasion.** Attackers trained against a *frozen* detector learned to evade it while staying profitable in v3 and in v4 generation 1, but not in the two v4 replicates (section 15.4b). Against an *adapting* detector they always failed, and the held-out best response was caught by every GNN.

### 15.4b Robustness checks (26 Dec 2026)

Pre-registered in `results/robustness/PREREGISTRATION.md`; review in `results/robustness/review.md`. Neither check changes the H1 or H2 rule.

**H1 in a depth-blind market.** The 20 imbalance traders and the market maker's imbalance skew are removed, so nobody reacts to resting depth. The market still passes all four stylised facts. Both PPO arms were retrained there on the same seeds.

| | Normal market | Depth-blind market |
|---|---|---|
| Cancel advantage, deterministic actions | +$673<!--c:m2_paired_pnl_det*0.01--> | +$730<!--c:rb_a_d_det--> (ratio 1.08<!--c:rb_a_ratio_det-->) |
| Cancel advantage, sampled actions | +$1,490<!--c:m2_paired_pnl_sampled*0.01--> | +$1,400<!--c:rb_a_d_samp--> (ratio 0.94<!--c:rb_a_ratio_samp-->) |
| Scripted spoofer's imbalance tilt | 0.047 | 0.129<!--c:rb_a_spoofer_tilt--> |

- **The cancel advantage does not need traders who can be fooled.** This supports "quote management, not spoofing".
- **The spoofing signature also fires here.** The retrained deterministic cancel arm passes it while cancelling only 6%<!--c:rb_a_cancel_ratio_det--> of its orders (tilt 0.183<!--c:rb_a_tilt_det-->). The tilt counts the account's own resting orders, so resting large orders opposite your fills tilts the book by itself.

**Why bait pays.** The scripted spoofer against its no-bait control, 20 seeds per market, then bait moved further from the best price (12 seeds):

| Bait distance from the best price | Normal market | Depth-blind market | Difference (deception) |
|---|---|---|---|
| 1 tick | +0.312<!--c:rb_a2_cal_effect--> | +0.244<!--c:rb_a2_blind_effect--> | +0.068<!--c:rb_a2_deception--> [-0.034<!--c:rb_a2_deception_lo-->, +0.169<!--c:rb_a2_deception_hi-->] |
| 3 ticks | +0.12<!--c:rb_a3_cal_3--> | +0.045<!--c:rb_a3_blind_3--> (n.s.) | +0.079<!--c:rb_a3_deception_3--> (n.s.) |
| 8 ticks | +0.008<!--c:rb_a3_cal_8--> (n.s.) | +0.001<!--c:rb_a3_blind_8--> (n.s.) | — |

Cents per share. Bait pays only near the best price, and deceiving depth readers adds no measurable part. So this market gave the PPO attacker little reason to learn spoofing.

**H2 over three co-evolution seeds.** v4 plus two replicates with new training seeds and the same held-out episodes:

| Run | Co-evolved GNN | Logistic regression | Gain over M3 GNN | Gen-1 risk vs frozen M3 GNN | H2 |
|---|---|---|---|---|---|
| v4 | 0.742<!--c:m4_v4_pooled--> | 0.762<!--c:m4_v4_best_auprc--> | +0.061<!--c:m4_v4_vs_m3--> | 0.066 | not supported |
| Replicate 1 | 0.783<!--c:rb_b_rep1_auprc--> | 0.763 | +0.104<!--c:rb_b_rep1_m3--> | 0.564<!--c:rb_b_rep1_gen1_risk--> | not supported |
| Replicate 2 | 0.713<!--c:rb_b_rep2_auprc--> | 0.765 | +0.034<!--c:rb_b_rep2_m3--> (n.s.) | 0.500<!--c:rb_b_rep2_gen1_risk--> | not supported |

- **H2 is not supported in 0<!--c:rb_b_runs_passing--> of 3 runs.** On average the co-evolved GNN is level with logistic regression (-0.017<!--c:rb_b_logreg_mean-->) and the static GNN (+0.005<!--c:rb_b_static_mean-->).
- It beats its starting point in 2<!--c:rb_b_m3_runs--> of 3 runs.
- The evasion of the frozen detector seen in v4 did not replicate.

### 15.5 Market rules (wind tunnel, spoofer net gain in $ per 2-hour session, 12 paired seeds)

| Setting | Rule | Scripted spoofer | Adapted spoofer | Spread (cents, no attackers) |
|---|---|---|---|---|
| `baseline` | Calibrated market (1c tick, no limits) | 74<!--c:m5_wt_spoof_baseline--> | 74<!--c:m5_wt_adapt_baseline--> | 1.67<!--c:m5_wt_spread_baseline--> |
| `tick_2` | 2c tick | 28<!--c:m5_wt_spoof_tick_2--> | 28<!--c:m5_wt_adapt_tick_2--> | 2.31<!--c:m5_wt_spread_tick_2--> |
| `tick_5` | 5c tick | 7<!--c:m5_wt_spoof_tick_5--> | 7<!--c:m5_wt_adapt_tick_5--> | 5.19<!--c:m5_wt_spread_tick_5--> |
| `tick_2_rescaled` | 2c tick, agent offsets rescaled to the same price distance | 29<!--c:m5_wt_spoof_tick_2_rescaled--> | 29<!--c:m5_wt_adapt_tick_2_rescaled--> | 2.31<!--c:m5_wt_spread_tick_2_rescaled--> |
| `tick_5_rescaled` | 5c tick, agent offsets rescaled | 10<!--c:m5_wt_spoof_tick_5_rescaled--> | 10<!--c:m5_wt_adapt_tick_5_rescaled--> | 5.06<!--c:m5_wt_spread_tick_5_rescaled--> |
| `cap_20` | At most 20 cancels per 60 s | 66<!--c:m5_wt_spoof_cap_20--> | 66<!--c:m5_wt_adapt_cap_20--> | 1.69<!--c:m5_wt_spread_cap_20--> |
| `cap_10` | At most 10 cancels per 60 s | 47<!--c:m5_wt_spoof_cap_10--> | 47<!--c:m5_wt_adapt_cap_10--> | 1.69<!--c:m5_wt_spread_cap_10--> |
| `cap_4` | At most 4 cancels per 60 s | 71<!--c:m5_wt_spoof_cap_4--> | 74<!--c:m5_wt_adapt_cap_4--> | 1.68<!--c:m5_wt_spread_cap_4--> |
| `cap_4_mm_exempt` | At most 4 cancels per 60 s, market makers exempt | 76<!--c:m5_wt_spoof_cap_4_mm_exempt--> | 82<!--c:m5_wt_adapt_cap_4_mm_exempt--> | 1.67<!--c:m5_wt_spread_cap_4_mm_exempt--> |
| `fee_5` | 5c fee per cancel | 44<!--c:m5_wt_spoof_fee_5--> | 82<!--c:m5_wt_adapt_fee_5--> | 1.67<!--c:m5_wt_spread_fee_5--> |
| `fee_25` | 25c fee per cancel | -76<!--c:m5_wt_spoof_fee_25--> | 39<!--c:m5_wt_adapt_fee_25--> | 1.67<!--c:m5_wt_spread_fee_25--> |
| `rest_1` | Orders must rest 1 s before cancelling | 54<!--c:m5_wt_spoof_rest_1--> | 54<!--c:m5_wt_adapt_rest_1--> | 1.64<!--c:m5_wt_spread_rest_1--> |
| `rest_5` | Orders must rest 5 s | 61<!--c:m5_wt_spoof_rest_5--> | 38<!--c:m5_wt_adapt_rest_5--> | 1.61<!--c:m5_wt_spread_rest_5--> |
| `rest_15` | Orders must rest 15 s | 46<!--c:m5_wt_spoof_rest_15--> | 16<!--c:m5_wt_adapt_rest_15--> | 1.59<!--c:m5_wt_spread_rest_15--> |

- **Tick size:** a 5-cent tick brings the spoofer's gain close to zero (the intervals include 0) but triples the spread. The un-rescaled tick settings also break the calibrated stylised facts.
- **Cancel caps:** barely help.
- **Cancel fees:** stop the scripted spoofer, but an adapted spoofer that cancels less still profits, and fees hurt the market maker.
- **Minimum resting time:** the best compromise. It cuts the adapted spoofer's gain to about a fifth with no extra trading cost.
- **Caveat:** the background agents do not react to fees, so the quality cost of fees is zero by construction.
- **Full details:** `results/wind_tunnel/default/review.md` (break-even fees, layering, PPO attackers under each rule).

### 15.6 Ablations (3 training seeds each, pooled held-out PR-AUC)

| Variant (one component removed) | Full minus variant | Reading |
|---|---|---|
| Full model | 0.801<!--c:m5_abl_full--> (absolute) | — |
| No archive | -0.018<!--c:m5_abl_no_archive--> | Archive does not help |
| No temporal memory | -0.015<!--c:m5_abl_no_temporal--> | No measurable benefit |
| Plain (homogeneous) graph | -0.012<!--c:m5_abl_homogeneous--> | Typed graph does not help |
| Plain graph, matched parameter count | -0.038<!--c:m5_abl_homog_wide--> | The plain graph is better |
| Modify counts hidden | -0.024<!--c:m5_abl_no_modifies--> | The layering shortcut is gone |

A negative number means the model *without* the component scored higher.

### 15.7 Explanations

At the Milestone 3 threshold there were 178<!--c:m5_expl_alerts--> alerts:
- Attackers: all 23<!--c:m5_expl_spoofer--> spoofers, all 19<!--c:m5_expl_layering--> layerers, 13 of 26 PPO attackers, 8 of 15 momentum igniters, and 0<!--c:m5_expl_wash--> of 9 wash traders.
- 115 benign accounts, mostly momentum traders early in the session; 105 of these alerts clear by the end.

98% of alerts fire at the first snapshot. Explanations pass the additivity check for every alert, and the deletion test confirms the highlighted orders matter.

### 15.8 What this means
- **H1:** the attacker exploits the market without spoofing. That is itself a finding: profit pressure found market making first, and its advantage does not depend on fooling anyone. The market also rewards deception little, which makes H1 a hard test.
- **H2:** co-evolution usually makes the detector better than where it started (2 of 3 seeds), and adapted detectors were never evaded, but it does not beat strong static comparators in any seed. The policy archive gives no measurable benefit.
- The results hold for this simulated single-asset market only.

### 15.9 Known limitations
- The market is synthetic. Volatility clustering comes from the news process, not from the agents.
- Scripted attackers are easy, so test scores saturate at 1.000. The informative numbers are the held-out ones.
- Wash trading is never learned by any GNN.
- The v4 setting has three seeds, v1-v3 one each; intervals are wide (about ±0.12), and there are only 3 generations.
- The spoofing signature measures a pattern, not an effect on other traders (it includes the account's own orders).
- Evasion of a frozen detector happened in some seeds only.
- Alerts fire early (98% at the first snapshot), and benign momentum traders cross the threshold early.
- Explanations show how much an account traded, not intent.

### 15.10 Next steps
Write the dissertation report and viva slides. The chapter plan and talking points are in `results/dissertation_alignment.md`.

## 16. Design choices and why

| Choice | Why |
|---|---|
| Our own simulator, ABIDES conventions | ABIDES and ABIDES-MARL were not installable. Our own engine gave tested matching, strict information isolation and paired seeds, which the hypotheses need. |
| 381 background agents, including depth-imbalance traders | Value traders keep prices efficient; noise and momentum traders give realistic activity. Without traders that read book depth, spoofing cannot pay, and H1 would be untestable. |
| Hawkes news with business-time diffusion | Gives heavy tails and volatility clustering. Without it, clustering disappears. |
| PPO (Stable-Baselines3) | A standard, stable on-policy algorithm for discrete multi-part actions. Default hyperparameters with a small 64-64 network kept training of all four policies to about 75 minutes on a CPU. |
| 1-second decisions, 15-minute episodes, 300 s warm-up | Fast enough to place and pull bait around a genuine trade; long enough for profit to show; the warm-up fills the book first. |
| A no-cancel control arm | Separates ordinary trading skill from profit that needs cancellation (a precondition for spoofing). |
| Spoofing signature calibrated on a scripted spoofer | Gives H1 an objective, pre-set bar instead of eyeballing behaviour. |
| Graph of accounts, orders and trades | Manipulation is a relation between orders, cancels and the trades that follow. A graph keeps those links; per-account statistics lose them. |
| 60-second snapshots plus a GRU | Detection while the market runs, with memory, and no peeking at the future (causality is tested). |
| PR-AUC, bootstrap over episodes | Attackers are about 0.3% of accounts; accounts in the same episode are not independent. |
| Thresholds by max F1 on validation | Never tuned on test data. |
| Hard negatives and a single-feature scan | Stop the models from winning on trivial features (order size, order-to-trade ratio, modify counts). |
| Streaming clipped-logit penalty | A penalty at the end of a 900-step episode is discounted away; a probability penalty saturated (v1). |
| 3 generations × 2 attackers × 100k steps | About 1.5-2 h per run on the available 16 GB CPU machine. Enough to see adaptation, too few for strong statistical claims. |
| Policy archive | The standard defence against forgetting and cycling in adversarial training. It is tested by the no-archive control and ablation. |
| Pre-registration for v4 | After v3 showed a flaw, the fix was written down before running, so the result could not be tuned. |

## 17. Changing or extending the project

**Rules of the codebase** (full list in `CLAUDE.md`, "Coding standards"):
- Prices and fees are integer cents; engine time is integer nanoseconds.
- Every random component owns its own seeded generator.
- Agents act only in `wakeup()` and see only `self.market`.
- Every parameter lives in YAML and is loaded with `from_dict`, which rejects unknown keys.
- Every module has tests.

| Task | Where | Then |
|---|---|---|
| Add a background trader type | Subclass `TradingAgent` in `src/simulator/agents/`; add its config dataclass in `src/simulator/config.py` and build it in `src/simulator/market.py` | Rerun calibration (`--strict`); the facts must still pass |
| Add a scripted attacker type | `src/attackers/scripted.py` (set `manipulative = True`); register it in `src/defender/episodes.py` | Add it to a split in `configs/defender.yaml`; rerun the benchmark; check `single_feature_scan.csv` for shortcuts |
| Change the attacker's observation, actions or reward | `src/attackers/rl_env.py`, `src/attackers/rl_agent.py` | Observations must come only from `PublicMarketView` plus own state; `tests/test_rl_env.py` guards this |
| Add a detector feature | `src/defender/graph_builder.py` (GNN) or `src/baselines/features.py` (baselines) | Use only events at or before t; the causality tests in `tests/test_graph_builder.py` must stay green |
| Add a surveillance rule | `src/baselines/rule_based.py` (`RULE_FEATURES`) | Rerun the benchmark |
| Try a new market rule | `src/simulator/market_rules.py`; add a setting to `configs/wind_tunnel.yaml` | Rerun the wind tunnel |
| Change co-evolution settings | `configs/coevolution*.yaml` (generations, steps, penalty weight, selection rule) | Use a new `run_name`; keep evaluation seeds disjoint (the isolation audit enforces it) |
| Change a number quoted in the write-up | Rerun, then update `configs/expected_results.yaml` and the guide's text together | `scripts/verify.py` must pass |

**Which tests guard what:**

| Test file | Guards |
|---|---|
| `test_order_book.py`, `test_exchange.py` | Matching against a brute-force reference; cancel and modify semantics |
| `test_simulation.py` | Determinism; paired seeds; anonymisation |
| `test_calibration.py` | Stylised-fact statistics on series with known properties; config equals the code defaults |
| `test_rl_env.py`, `test_attackers.py` | Information isolation of the RL attacker; an idle attacker leaves the market unchanged; H1 diagnostics |
| `test_graph_builder.py`, `test_gnn_model.py` | No future data in graphs or scores; model selection |
| `test_baselines.py`, `test_defender_benchmark.py`, `test_hard_negatives.py` | Causal features, rules, splits, benign look-alikes |
| `test_coevolution.py`, `test_h2_evaluation.py` | Streaming risk equals offline risk; isolation audit; the H2 rule |
| `test_wind_tunnel.py`, `test_ablations.py`, `test_explainability.py` | Rule settings; ablation definitions; explanation additivity |
| `test_reproducibility.py` | Profiles, derived configs, manifests, claim and hygiene checks |

## 18. Glossary

| Term | Meaning |
|---|---|
| LOB | Limit order book: resting buy and sell orders by price level |
| Tick | Smallest price step (1 cent here) |
| Touch | The best bid and best ask |
| Spread | Best ask minus best bid |
| Depth / imbalance | Volume resting near the touch; how lopsided it is between bids and asks |
| OTR | Order-to-trade ratio |
| Episode / seed | One simulated session; the integer that fixes all its randomness |
| Hard negative | A benign trader that looks suspicious on simple features |
| PPO | Proximal Policy Optimization, the RL algorithm used for attackers |
| Arm | One attacker variant (with or without cancels) |
| GNN / GRU | Graph neural network / gated recurrent unit (memory across snapshots) |
| Snapshot | The event graph up to a time t (every 60 s) |
| PR-AUC (AUPRC) | Area under the precision-recall curve; 1.0 is perfect, chance equals the share of attackers |
| Threshold | Risk score above which an account is flagged; chosen on validation by max F1 |
| Bootstrap CI | Interval from resampling episodes; "significant" means the interval excludes 0 |
| Archive | Stored past attacker policies the defender keeps training against |
| Lineage | One sequence of defender generations (co-evolved, no-archive, fixed-data) |
| Best response | An attacker trained specifically against the final defender |
| Pre-registration | Writing the decision rule down before running the experiment |
| Integrated gradients | A method that attributes a model's score to its inputs |

## 19. Where to find more

| Need | File |
|---|---|
| Short overview and commands | `README.md` |
| Full developer notes (design decisions, every status) | `CLAUDE.md` |
| Before/after of all fixes; final H1 and H2 conclusions | `results/review_fixes_m2_m5.md` |
| Chapter plan, terminology, viva questions | `results/dissertation_alignment.md` |
| Readiness and open items | `results/milestone6_readiness_review.md` |
| Per-milestone discussion | the `review.md` in each results folder |
| Every parameter | `configs/*.yaml` (each file has comments) |

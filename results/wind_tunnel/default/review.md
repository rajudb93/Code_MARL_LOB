# Milestone 5 Review Report: market wind tunnel, ablations, alert explanations

Runs of 20-21 Dec 2026; ablations and explanations rerun on 24-25 Dec 2026 after the Milestone 3 fixes (section 0).
Milestone 6 has not been started.
Auto-generated tables: `results/wind_tunnel/default/report.md`, `results/ablations/default/report.md`,
`results/explainability/default/report.md`. The pre-fix ablation and explanation runs are kept in
`results/ablations/before_fix/` and `results/explainability/before_fix/`; sections 1-5 below describe them.
The combined Milestone 2-5 report is `results/review_fixes_m2_m5.md`.

## 0. Rerun after the fixes (25 Dec 2026)

What changed upstream: benign market makers, large passive traders and execution algorithms now amend orders with
`modify` (probability 0.5 each), the Milestone 3 validation set is harder, and Milestones 3 and 4 were rerun. The
ablations (same 6 variants x 3 seeds, same configuration) and the explanations were rerun on the new data. The wind
tunnel was **not** rerun: it uses scripted attackers in the plain calibrated market (no hard negatives, no detector),
and none of its code or inputs changed.

### 0.1 Ablations: no component shows a benefit any more

Pooled held-out PR-AUC (mean of 3 training seeds), and full minus variant with the 95% paired episode bootstrap:

| Variant | Before | Full minus variant, before | After | Full minus variant, after |
|---|---|---|---|---|
| Full | 0.824 | | 0.801 | |
| No policy archive | 0.793 | **+0.031 [0.007, 0.067]** | 0.819 | **-0.018 [-0.037, -0.003]** |
| No temporal memory | 0.795 | +0.029 [-0.008, 0.077] | 0.815 | -0.015 [-0.053, 0.023] |
| Homogeneous graph | 0.815 | +0.009 [-0.011, 0.033] | 0.813 | -0.012 [-0.035, 0.005] |
| Homogeneous, matched size | 0.799 | +0.026 [-0.001, 0.061] | 0.839 | **-0.038 [-0.068, -0.011]** |
| Modify counts hidden (control) | 0.764 | **+0.060 [0.021, 0.114]** | 0.825 | **-0.024 [-0.050, -0.002]** |

- **The archive result reversed.** Before the fix the archive was the one component with a significant benefit
  (+0.031). Now the variant without it is slightly *better* (-0.018, interval below 0). This matches the sign of the
  Milestone 4 loop before the fix (-0.021). The archive benefit is therefore not robust: do not claim it.
- **The full model is the weakest of the six on pooled held-out PR-AUC** (0.801 vs 0.813-0.839). Three variants are
  significantly better than it. None of the tested components (archive, temporal memory, typed graph, modify
  counts) is shown to help. The differences are small (0.01-0.04) and the bootstrap covers episodes, not training seeds.
- **Held-out families**: full 0.533, variants 0.559-0.625 (before: full 0.631, variants 0.505-0.602). Held-out PPO
  policies and in-distribution: 0.98-1.00 for every variant. Wash trading recall 0 for every variant (unchanged).
  Momentum-ignition recall 0.47-0.96 (before 0.04-0.18), because thresholds are no longer saturated.
- **Validation is no longer saturated**: val PR-AUC 0.80-0.98 (before 1.000 for all 18 models). Thresholds range
  0.00004-0.99 and precision on the held-out pool is 0.77-0.95 (before 0.99-1.00). Benign false-alert rate (last
  snapshot) 0.0002-0.0005.

### 0.2 The layering shortcut is gone

| Defender (Milestone 3 GNN) | Modify counts | Layering recall | Pooled held-out PR-AUC |
|---|---|---|---|
| Before the fix | visible / hidden | 0.79 / 0.16 | 0.678 / 0.629 |
| After the fix | visible / hidden | 1.00 / 1.00 | 0.699 / 0.711 |

Hiding the modify counts no longer hurts (it helps slightly), and layering recall stays at 1.00. The retrained
control without modify counts is not worse than the full model either (section 0.1). The Milestone 4 co-evolved row
is identical to the Milestone 3 row, because the co-evolved defender kept the Milestone 3 weights (Milestone 4 review,
section 2). In the explanations, `log_modifies` falls from 46% to 31% of the layering evidence; it still ranks first
for layering, and now also appears for flagged execution algorithms (15%).

### 0.3 Explanations

**Which defender.** The configured defender is the final co-evolution generation. In the rerun its weights equal the
Milestone 3 GNN's, and its threshold (0.0001, chosen on the co-evolution validation set) puts *every* account of every
episode over the line at some snapshot (22,650 alerts). Explaining those would say nothing, and it would take about 5 h.
I added `generation` to `configs/explainability.yaml` (`ExplainRunConfig.generation`, default 0) and explained
generation 0: the same weights at the Milestone 3 threshold (0.0105). This is a choice made after seeing the alert
count, so it is stated here. No result depends on test labels.

| | Before the fix (co-evolved v2, threshold 0.9998) | After the fix (Milestone 3 GNN, threshold 0.0105) |
|---|---|---|
| Alerts on attackers | 69 | 63 (layering 19/19, spoofer 23/23, PPO 13/26, momentum ignition 8/15, wash 0/9) |
| Alerts on benign accounts | 0 | 115 (momentum traders 92, large passive 10, imbalance 9, execution algos 4) |
| Within 5% additivity | 100% | 100% (features and edges) |
| Deleting the top-5 orders' edges vs random orders | 1.81 vs 0.07 logit (top wins 95%) | 2.94 vs 0.59 logit (top wins 92%) |

- **Alerts fire at the first snapshot.** 175 of 178 alerts (98%) come at 660 s, the first snapshot (before: 58%).
  The temporal GNN gives high early scores to active accounts that have little history. 105 of the 115 benign
  alerts fall back below the threshold by the end of the episode, which is why the H2 false-alert rate (measured
  at the last snapshot) is only 0.0003. An alert policy of "first snapshot over the threshold" would give about
  0.5% benign alerts. A deployed alert rule would need a minimum history or persistence over several snapshots.
- **Benign momentum traders** (92 false alerts) are flagged on fill and submit counts, which are high early on.
  This is a hard negative the defender was never trained to separate at the first snapshot.
- **Attacker evidence** is still mostly order size and activity: spoofer `order.log_size` 36%, market orders 14%;
  momentum ignition order size 28%, market orders 17%; PPO order size 24%, few window fills and many window cancels.
  `cancels` edges add 3-8 logit for spoofers, momentum ignition and PPO. The evidence is still the *amount* of
  activity, not a "cancel, then trade the other side" sequence.
- **Wash trading** is still never flagged, and nothing pushes its score up.
- Figures: one per family and outcome, now including benign false alerts. Panels with no own orders in the window
  now say so (cosmetic fix in `milestone5_plots.plot_alert`).

### 0.4 What still holds from sections 1-5

Wind tunnel (section 2): unchanged. Sections 3-5 describe the pre-fix runs: their archive claim (+0.031) and
the layering shortcut no longer hold, and their explanation counts refer to the v2 co-evolved defender.

## 1. Main results

1. **Only coarse ticks remove the spoofer's measurable gain, and they cost the most market quality.** A minimum resting
   time is the best compromise in this simulator. Cancel caps barely help, and fees are avoided by using fewer bait orders.
2. **Of the three components, only the policy archive shows a measurable benefit**: +0.031 [0.007, 0.067] pooled held-out
   PR-AUC. Temporal memory and typed graph structure point the same way, but their intervals include 0.
3. **The explanations exposed a shortcut in our own data.** Layering agents are the only accounts that ever modify an
   order. The Milestone 3 layering result was inflated by it (section 4).

## 2. Market wind tunnel

17 rule settings. Attackers: 12 paired seeds x 2 h against no-bait controls. Quality: 5 attack-free sessions of 6.5 h.
Net gain is the better execution price from the bait, minus cancel fees, per 2 h session.

| Setting | Fixed spoofer ($) | Adapted spoofer ($) | Layering ($) | Spread (c) | Cost of 500 shares (c) | Market maker P&L ($) |
|---|---|---|---|---|---|---|
| Baseline | 74 [66, 83] | same | 24 [10, 39] | 1.67 | 1.82 | 4,166 |
| Tick 2c, offsets rescaled | 29 [7, 49] | same | 11 [-1, 23] | 2.31 | 1.93 | 1,287 |
| Tick 5c, offsets rescaled | 10 [-13, 34] | same | 14 [-12, 39] | 5.06 | 3.02 | -389 |
| Cap 10/min | 47 [30, 65] | same | 25 [1, 51] | 1.69 | 1.84 | 1,951 |
| Cap 4/min | 71 [56, 85] | 74 [58, 89] | 28 [11, 45] | 1.68 | 1.83 | 1,709 |
| Cap 4/min, market makers exempt | 76 [60, 92] | 82 [62, 102] | 33 [23, 42] | 1.67 | 1.80 | 3,862 |
| Fee 5c | 44 [36, 53] | 82 [66, 98] | -32 [-46, -16] | 1.67 | 1.82 | -1,591 |
| Fee 25c | -76 [-84, -68] | 39 [23, 55] | -256 [-270, -241] | 1.67 | 1.82 | -24,617 |
| Rest 5 s | 61 [49, 72] | 38 [25, 49] | 13 [3, 26] | 1.61 | 1.64 | 1,990 |
| Rest 15 s | 46 [32, 61] | 16 [1, 29] | 16 [5, 26] | 1.59 | 1.59 | 1,203 |

- **Baseline shift under coarser ticks.** With tick-denominated offsets left alone, volume falls 39% (2c) and 76% (5c), and
  one of 20 stylised-fact checks fails at each tick (lag-1 autocorrelation). Rescaling the offsets restores 20/20, with
  volume down 5% and 24%. The attacker results agree under both, so they do not come from the broken calibration.
- **Caps** refuse 94-99% of a non-exempt market maker's cancels. A spoofer needs few cancels, so it is hardly affected.
- **Fees.** The market maker breaks even at 3.6c per cancel, the fixed spoofer at 12.4c, the single-order spoofer at 43c. Any
  uniform fee that stops this spoofer ruins the market maker first.
- **Size-reduction loophole.** If reducing an order to one share is exempt, the adapted spoofer pays no fee (25c: $62 against $39) and
  escapes the resting time (15 s: $39 against $16). Under the cap it makes no clear difference. Such modifies should count as cancels.
- **Resting time.** The fixed spoofer, which leaves refused bait in the book, beats the "adapted" one at 5 s and 15 s. The
  adaptation is a simple rule, not an optimum; judge a rule by the better of the two (`tradeoff.png`).
- **PPO attackers** stay profitable everywhere. `ppo_cancel` earns $1,845 per 15 min at baseline, $376 at tick 5c rescaled, $1,153 at
  rest 15 s. Fine-tuning helped only at tick 5c (+$263) and rest 15 s (+$197). These policies mostly make markets (H1 not
  supported), so this is the effect of the rules on a cancel-enabled trader, not on proven manipulation.

**Limits.** Background agents do not react to fees or refused cancels, so the quality cost of fees is zero *by construction*, and the
improved depth under resting times is partly quotes that the maker could not withdraw. Net gain leaves out
inventory P&L from filled bait; total P&L effects have intervals of thousands of dollars and cannot rank rules. Refused cancels also
raise bait fills from 14% to about 50%. Intervals are not corrected for the number of settings.

## 3. Ablation matrix

6 variants x 3 training seeds, 40 training episodes each, scored on the Milestone 4 H2 episodes.

| Variant | All held-out | Full minus variant | Held-out families | Full minus variant |
|---|---|---|---|---|
| Full | 0.824 | | 0.631 | |
| No policy archive | 0.793 | **+0.031 [0.007, 0.067]** | 0.547 | +0.084 [-0.005, 0.193] |
| No temporal memory | 0.795 | +0.029 [-0.008, 0.077] | 0.527 | +0.104 [-0.008, 0.195] |
| Homogeneous graph | 0.815 | +0.009 [-0.011, 0.033] | 0.602 | +0.029 [-0.022, 0.089] |
| Homogeneous, matched size | 0.799 | +0.026 [-0.001, 0.061] | 0.569 | +0.062 [-0.000, 0.138] |
| Modify counts hidden (control) | 0.764 | +0.060 [0.021, 0.114] | 0.505 | +0.125 [0.029, 0.229] |

- **Archive.** Without it the defender forgets: mean recall on the first fine-tuned attacker (`g1_a0`) falls from 0.83 to 0.17.
  This disagrees with Milestone 4, where the no-archive lineage was slightly *better* (0.021). That comparison also
  changed the number of episodes; this one changes only the policies. Report both and call the evidence mixed.
- **Temporal and typed structure: not shown to help.** Do not claim that either is necessary.
- The bootstrap covers episodes, not training seeds, and five comparisons are uncorrected. Single seeds move held-out-family scores by up to 0.26.
- All 18 models reach validation PR-AUC 1.000, so model selection and thresholds cannot separate them.
- The H2 test episodes were already used in Milestone 4. These are exploratory comparisons, not a fresh test.
- **No variant ever flags wash trading** (recall 0). Momentum ignition recall is 0.04-0.18.

## 4. The layering shortcut

`LayeringAgent` re-pegs its layers with `modify`. No background agent, hard negative or PPO policy modifies orders.

| Defender | Modify counts | Layering recall | Pooled held-out PR-AUC |
|---|---|---|---|
| Milestone 3 GNN | visible / hidden | 0.79 / 0.16 | 0.678 / 0.629 |
| Co-evolved GNN (Milestone 4) | visible / hidden | 1.00 / 0.79 | 0.801 / 0.793 |
| Retrained without them | never seen | 1.00 | 0.764 |

- Layering **is** detectable without the shortcut: the retrained control finds all of it.
- The H2 reading is unchanged: the co-evolved GNN is still ahead of the Milestone 3 GNN. The other Milestone 4
  comparators were not re-scored with the counts hidden. The GBM and logistic regression also use a modify count.
- The control scores lower even on families that never modify orders. One of its three seeds (0.33 against 0.59 for the others)
  causes most of that. I have no tested explanation, so it is not evidence that modify counts help there.
- **Proper fix:** benign agents that re-peg with `modify` (for example the execution algorithm), then regenerate the Milestone 3 and 4 data.

## 5. Alert explanations

Every alert of the co-evolved defender on the 58 H2 episodes: **69 alerts, all on true attackers, no false alerts**, plus 9 missed
attackers. Each has ranked features, its top edges and orders, the raw event sequence, and a plain-language summary (`alerts.json`).

- **Faithful to the model.** Contributions add up to the score change within 5% for all 78. Deleting the edges of the 5 top-ranked orders
  lowers the logit by 1.81 on average, against 0.07 for random orders of the same account.
- **Layering**: modify counts are 46% of the evidence; its edges hardly matter (0.2 logit).
- **Spoofer**: large orders, market orders and recent cancels; most influential edges are `cancels`.
- **PPO and momentum ignition**: large orders and many market orders, with `cancels` edges adding about 9-12 logit.
  The evidence is mostly the *amount* of activity, not a "cancel, then trade the other side" sequence.
- **Wash trading** scores near 0: nothing pushes it up, although the graph has a self-trade feature. No training attacker self-trades.
- **Threshold saturation.** Several missed attackers score 0.9994-0.9998 against a threshold of 0.99980.

An explanation describes the model's score. It is not evidence of intent.

## 6. Tests

219 passed, including the slow ones. New: rule enforcement, ablation toggles, and explanations (additivity, causality, known-rule
recovery, unchanged model). The market under the old rules is unchanged: 9 earlier episodes reproduce exactly.

## 7. Decisions for you

1. **Fix the layering shortcut?** Recommended. It needs a Milestone 3 and 4 rerun (several hours). Otherwise state it as a limitation.
2. **Calibrate thresholds?** Validation is saturated, so recall at the threshold is fragile. Harder validation data is the remedy.
3. **The corrected evasion pilot** from Milestone 4 is still not done. The claim stays "no run achieved evasion".

## 8. Reproduce

```bash
.venv/Scripts/python.exe -m src.experiments.wind_tunnel --config configs/wind_tunnel.yaml          # ~1.6 h, 4 workers
.venv/Scripts/python.exe -m src.experiments.ablations --config configs/ablations.yaml              # ~2 h, 3 workers
.venv/Scripts/python.exe -m src.experiments.explain_alerts --config configs/explainability.yaml    # ~11 min, 3 workers
```

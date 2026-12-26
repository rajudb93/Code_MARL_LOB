# Review: Milestone 2-5 fixes and reruns (24-25 Dec 2026)

This report covers the requested fixes: the layering shortcut, a harder validation set, the H1 recheck with sampled
actions, the reruns of Milestones 3, 4 and 5, and a pre-registered Milestone 4 rerun (v4). Milestone 6 has not been started. Nothing has been committed.
Detailed reviews:
- Milestone 3: `results/defender/default/review.md`
- Milestone 4: `results/coevolution/default/review.md` (v3) and `results/coevolution/v4_val_loss/review.md` (v4, pre-registered rerun)
- Milestone 5: `results/wind_tunnel/default/review.md`, section 0
- Robustness checks for H1 and H2 (26 Dec 2026): `results/robustness/review.md` (section 4b below)

Old results are kept unchanged in `results/{defender,coevolution,ablations,explainability}/before_fix/`.

## 1. Verdicts

- **H1 (attackers discover spoofing): not supported**, with deterministic and with sampled actions. The cancel-enabled
  PPO attacker earns much more than the no-cancel control, but it does not show the spoofing signature.
- **H2 (co-evolution improves generalisation): not supported.** The co-evolved GNN scores 0.699 pooled held-out
  PR-AUC against 0.750 for the static Milestone 3 GNN (difference -0.051 [-0.143, 0.014]). The verdict is valid
  under the pre-registered rule, but the defender it tested never adapted (section 4).
  **v4** (pre-registered rerun with fine-tunes selected by validation loss, fresh evaluation seeds): the defender
  adapted, but H2 is again **not supported**. The co-evolved GNN scores 0.742 against 0.762 for logistic regression
  and 0.743 for the static GNN (intervals include 0). It does beat the Milestone 3 temporal GNN it started from:
  +0.061 [0.015, 0.116] (section 4a).
- **First evasion.** Because the defender stayed frozen, the attackers learned to evade the temporal GNN while
  staying profitable. This is the first time in the project an attacker evaded a detector. In v4 generation 1 evades
  the frozen Milestone 3 GNN again, but generations 2-3 fail against the adapted defender (risk 1.0), and the best
  response to the final defender is caught by every GNN.
- **The layering shortcut is fixed**, and validation is no longer saturated.
- **Robustness (26 Dec, section 4b).** H1: the cancel advantage is unchanged in a market where nobody reads depth,
  which supports "quote management, not spoofing"; the spoofing signature also fires there, so it is not specific.
  H2: not supported in all three v4-setting runs (0.742, 0.783, 0.713). The generation-1 evasion did not replicate.

## 2. Before / after

| Quantity | Before the fixes | After the fixes |
|---|---|---|
| **Milestone 3** (AUPRC, last snapshot) | | |
| `log_modifies` alone identifies layering (test / val) | 1.000 / 1.000 | 0.329 / 0.053 |
| Best single feature, spoofing / layering | 0.54 / 1.00 | 0.58 / 0.69 |
| Val AUPRC: GNN / GBM / logistic regression | 1.000 / 1.000 / 1.000 | 0.930 / 0.911 / 0.978 |
| GNN alert threshold (val, max F1) | 0.9996 | 0.0105 |
| Test AUPRC, seen types: GNN / GBM / logistic regression | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| Held-out types: GNN / static GNN / GBM / logistic regression | 0.366 / 0.308 / 0.278 / 0.016 | 0.216 / 0.214 / 0.084 / 0.458 |
| GNN recall at threshold: test / held-out | 0.89 / 0.00 | 1.00 / 0.09 |
| Episode market stylised facts (2 x 6.5 h) | 7/8 | 7/8 (seed 101 lag-1 ACF 0.119 → 0.102, limit 0.1) |
| **Milestone 2** (H1, 12 paired held-out seeds) | deterministic actions | sampled actions (new) |
| Cancel arm minus no-cancel arm, P&L per episode | +$673 ± 114 | +$1,490 ± 108 |
| Cancel ratio | 0.08 | 0.48 |
| Opposite resting share at aggressive fills (> 0.05) | 0.028 (fail) | 0.113 (pass) |
| Imbalance tilt (> 0.02) | fail | 0.006 (fail) |
| Flip after cancel (> 0.25) | fail | 0.669 (pass) |
| H1 | not supported | not supported |
| **Milestone 4** (v2 → v3; pooled held-out PR-AUC) | | |
| Co-evolved GNN | 0.801 [0.70, 0.91] | 0.699 [0.57, 0.82] |
| Static GNN (Milestone 3) | 0.760 | 0.750 |
| Co-evolved minus static GNN | +0.041 [-0.010, 0.108] | -0.051 [-0.143, 0.014] |
| Temporal GNN, Milestone 3 / fixed data, matched volume | 0.678 / 0.666 | 0.699 / 0.697 |
| GBM on co-evolution data / supervised GBM / logistic regression | 0.776 / 0.671 / 0.421 | 0.660 / 0.525 / 0.683 |
| Benign false-alert rate (co-evolved GNN, last snapshot) | 0 | 0.0003 |
| H2 | not supported | not supported |
| Attacker detector risk at the end of training, gen 1 → 3 | rising to about 0.78 | 0.066 → 0.002 |
| Archive policies passing the spoofing signature | 6 of 9 (narrowly) | 0 of 10 |
| **Milestone 4 v3 → v4** (fine-tune selection: val PR-AUC → val loss) | v3 | v4 |
| Defender changed by fine-tuning (co-evolved lineage) | no (= M3 GNN) | yes (gen 1, 2) |
| Co-evolved GNN / static GNN / logistic regression | 0.699 / 0.750 / 0.683 | 0.742 / 0.743 / 0.762 |
| Co-evolved minus M3 temporal GNN | 0 (same model) | **+0.061 [0.015, 0.116]** |
| H2 | not supported | not supported |
| Attacker risk at end of training, gen 1 / 2 / 3 | 0.066 / … / 0.002 | 0.066 / 1.000 / 1.000 |
| Best response to the final defender: co-evolved GNN recall | 0.83 | 1.00 |
| Archive policies passing the spoofing signature | 0 of 10 | 4 of 10 (narrowly) |
| **Milestone 5 ablations** (full minus variant, pooled held-out) | | |
| Policy archive | **+0.031 [0.007, 0.067]** | **-0.018 [-0.037, -0.003]** |
| Temporal memory | +0.029 [-0.008, 0.077] | -0.015 [-0.053, 0.023] |
| Typed graph (matched size) | +0.026 [-0.001, 0.061] | **-0.038 [-0.068, -0.011]** |
| Modify counts (retrained without them) | **+0.060 [0.021, 0.114]** | **-0.024 [-0.050, -0.002]** |
| Validation PR-AUC of the 18 models | 1.000 (all) | 0.80-0.98 |
| Layering recall of the M3 GNN, modify counts visible / hidden | 0.79 / 0.16 | 1.00 / 1.00 |
| **Milestone 5 explanations** | v2 co-evolved GNN | M3 GNN weights at the M3 threshold |
| Alerts on attackers / benign accounts | 69 / 0 | 63 / 115 |
| Within 5% additivity | 100% | 100% |
| Top-5 orders vs random orders, logit drop on deletion | 1.81 vs 0.07 | 2.94 vs 0.59 |

## 3. H1: final conclusion

**Not supported.** The H1 rule and thresholds are unchanged, and the saved policies were re-evaluated without retraining.
- With sampled actions (the mode used in training), the cancel arm earns $1,809 per episode against $319 for the
  no-cancel arm (paired +$1,490 ± 108, all 12 seeds). It cancels far more (0.48 vs 0.08 deterministic).
- It passes resting share and flip rate but fails the imbalance tilt in both fill roles (0.006 < 0.02).
- Per policy, seed 1 narrowly passes all three (tilt 0.025) and seed 0 does not (-0.013). The rule is per arm, so
  this does not change the verdict.
- The sampled no-cancel policies also clear the resting-share and tilt thresholds (0.12-0.15, 0.02-0.03). Only the
  flip rate separates the two arms, so the evidence of bait is weak.

What the cancel arm learned is best described as profitable two-sided liquidity provision with quote management. The
rerun Milestone 3 GNN flags sampled `ppo_cancel` in 92% of detector episodes.

## 4. H2: final conclusion

**Not supported**, under the pre-registered rule with all settings fixed before the test.

**Why the co-evolved defender never changed.** In every generation, fine-tuning on the PPO-heavy co-evolution episodes
lowered validation loss (generation 1: 0.45 → 0.24). But it also lowered validation PR-AUC (0.945 → 0.797). The
validation set is dominated by the new subtle, intermittent scripted attackers. `train_gnn` keeps the starting weights
when no epoch beats them, so `coevo_g1..g3` all have the Milestone 3 GNN's weights. Their PR-AUC equals the Milestone 3
GNN's in every group (paired differences exactly 0). Only the fixed-data lineage, with scripted-only new episodes,
improved its validation score (0.962 → 0.996). With the old saturated validation set every epoch tied at 1.000 and the
tie-break on validation loss accepted the fine-tune, so the harder validation set exposed this interaction.

So H2 here is a test of "Milestone 3 GNN vs comparators", not of a co-evolved defender. Across the three runs H2 was
supported once (v1, with a saturating penalty that gave attackers no gradient) and not supported twice. The ablations,
which train from scratch on the co-evolution data, also show no benefit from the archive. **Overall, the project has no
robust evidence that co-evolution or the archive improves generalisation.**

**First evasion.** The attackers effectively trained against a static detector:
- They cut its risk score from 0.066 (generation 1) to 0.002 (generation 3) while keeping about $1,100-1,400 per episode.
- Recall at the Milestone 3 threshold is 0 on generations 1-3.
- The evasion is specific to the temporal GNN: the GBM trained on co-evolution data catches every archive policy, and
  the static GNN catches most.
- Evasion came with fewer cancels (cancel ratio 0.49 → 0.25), not with spoofing: no archive policy passes the signature.
- It was measured against a frozen detector. v4 (section 4a) tests whether an adapting defender closes the gap.

## 4a. H2 rerun v4: pre-registered validation-loss selection

Pre-registration: `results/coevolution/v4_val_loss/PREREGISTRATION.md`, written before the run; review in the same
folder. One change to the method: every GNN fine-tune keeps the epoch with the lowest validation loss (warm start still
a candidate). Evaluation seeds are fresh (70000+). The H2 rule is unchanged.

- **The defender adapted.** Co-evolved fine-tunes were accepted in generations 1 and 2 (val loss 0.45 → 0.21, 0.18 → 0.13);
  generation 3 kept generation 2. Held-out PR-AUC by generation: 0.681 → 0.763 → 0.742 → 0.742.
- **H2: not supported.** Co-evolved 0.742 [0.62, 0.87]; logistic regression 0.762 (diff -0.019 [-0.132, 0.095]), static
  GNN 0.743 (-0.001 [-0.036, 0.036]), co-evolution GBM 0.684, fixed-data GNN 0.682 (both n.s.); Milestone 3 temporal GNN
  0.681 (+0.061 [0.015, 0.116], significant). Benign false-alert rate 0.0006 (passes). The no-archive lineage is again
  better (0.775; -0.033 [-0.063, -0.009]).
- **Evasion needs a frozen defender.** Generation 1 (trained against the frozen M3 GNN) gets its risk to 0.066, and the
  M3 GNN's recall on it is 0. Generations 2-3, trained against adapted defenders, end at risk 1.0 with negative return
  and falling P&L ($1,377 → $1,161 → $1,074). The held-out best response `br_final` is caught by every GNN (recall 1.0).
- Cancel ratios rise to 0.55-0.63 and 4 of 10 policies narrowly pass the spoofing signature (v3: 0 of 10). This is
  weak evidence, from 4 diagnostic seeds.
- Held-out families: co-evolved 0.319 vs M3 0.165 (significant), static GNN 0.301, logistic regression 0.461.
  Momentum-ignition recall 0.62 (M3 GNN 0.08); wash trading still 0.

**Conclusion for H2 across v1-v4:** co-evolution improves on its own starting defender once the defender is allowed to
change, and adaptation stops the attackers that evaded the frozen GNN. But it does not beat strong static comparators
(static GNN, logistic regression) on held-out data, and the archive does not help.

## 5. Choices I made (defaults; tell me if you want any changed)

1. **Benign amendment probability 0.5** for extra market makers, large passive traders and execution algorithms. At this
   value `log_modifies` alone gives layering AUPRC 0.14 in the probe (0.11 at 0.7).
2. **Validation design.** Every val attacker is a subtle, intermittent spoofer or layerer starting at 1200-1740 s, with
   more look-alikes. Milder designs left GNN, GBM and logistic regression at 1.000. The probes used only val seeds and seen
   types, before any test data existed.
3. **Wind tunnel not rerun.** It uses scripted attackers in the plain calibrated market (no hard negatives, no detector),
   and none of its code or inputs changed.
4. **Explanations use generation 0** (new `generation` option in `configs/explainability.yaml`). The final co-evolution
   generation has the same weights, but its threshold (0.0001) flags every account in every episode (22,650 alerts,
   about 5 h to explain). Generation 0 uses the Milestone 3 threshold. I made this choice after seeing the alert count.
5. **Worker counts.** Ablations ran with 1 worker after two out-of-memory crashes (3 and 2 workers); explanations ran
   with 2. Results don't depend on worker count.
6. **Cosmetic figure fix.** Alert figures whose account has no orders in the window now say so instead of showing an empty panel.

## 4b. Robustness checks for H1 and H2 (26 Dec 2026)

Pre-registered in `results/robustness/PREREGISTRATION.md` (addenda A2 and A3 written after the result that prompted
them, before their own runs); review in `results/robustness/review.md`. The H1 and H2 rules are unchanged.

- **H1, depth-blind market** (no imbalance traders, no market-maker imbalance skew). The cancel advantage stays the
  same size: +$730 vs +$673 deterministic, +$1,400 vs +$1,490 sampled. It does not depend on deceiving depth readers.
- **The spoofing signature is not specific.** It passes in 2 of 4 depth-blind runs, where nobody can be deceived,
  because the imbalance tilt counts the account's own resting orders. The calibrated-market verdict is unaffected,
  but a "yes" from the signature alone would not have shown spoofing.
- **Why bait pays.** Without depth readers bait still improves execution (+0.244 c/share on 20 seeds vs +0.312
  calibrated; deception component +0.068 [-0.034, +0.169]). Bait 8 ticks behind the touch has no effect in either
  market. So the Milestone 1 positive control mostly measures bait sitting next to the touch, not deception.
- **H2 over three co-evolution seeds:** not supported in any (0.742, 0.783, 0.713 against logistic regression about
  0.76). The gain over the starting M3 GNN is significant in 2 of 3. The archive still shows no benefit.
- **Evasion is seed-dependent.** v4 generation 1 evaded the frozen M3 GNN (risk 0.066); in both replicates it did not
  (risk 0.56 and 0.50, M3 recall 0.5).

## 6. Remaining limitations

1. **H2 with an adapting defender: three runs of one setting.** In v3 the defender never changed. v4 fixed that with a
   pre-registered validation-loss rule, chosen after v3 had shown the problem. Two replicates with new training seeds
   (section 4b) give the same verdict; intervals stay wide (about ±0.12), and the seed moves the result by about ±0.035.
2. **Seen attacker types are easy** (test AUPRC 1.000), and the held-out regime is too easy (1.000). Only the hard
   validation set and the held-out families are unsaturated.
3. **Wash trading is never learned.** Recall is 0 for every GNN, GBM and ablation variant. Logistic regression's
   held-out recall (0.45; it flags every wash trader) is a linear extrapolation on `self_trade_frac`. A one-feature
   rule would catch wash trading and momentum ignition.
4. **Early-snapshot alerts.** 98% of alerts at the Milestone 3 threshold fire at the first snapshot, and 115 benign
   accounts (mostly momentum traders) cross it there. Most fall back by the end. A deployable alert rule needs a
   minimum history or persistence.
5. **Explanations show the amount of activity, not a manipulation sequence.** Order size, market orders and cancel
   counts dominate. An explanation describes the model's score; it is not evidence of intent.
6. **Statistical power.** One run per Milestone 4 setting, 3 training seeds per ablation, wide held-out intervals
   (55 positives). The ablation bootstrap covers episodes, not training seeds, and comparisons are uncorrected.
7. **Evasion pilot.** The earlier pilot with an observed score failed. The v3 evasion happened against a frozen
   detector. In v4 two PPO generations (100k steps each) failed to evade an adapting one. In the two v4 replicates
   even generation 1 failed to evade the frozen GNN. Claim only that evasion of a frozen temporal GNN happened in some
   runs (v3, v4) and failed against an adapting one at this budget. Do not claim that evasion is hard in general.
9. **The H1 signature is a pattern, not an effect.** Its imbalance tilt includes the account's own orders, and it
   passes in a market where deception is impossible. A stricter test would exclude own orders or require a
   counterfactual like the depth-blind market. The Milestone 1 positive control mostly measures bait near the touch.
8. **Simulator.** The episode market passes 7 of 8 stylised-fact checks (seed 101 lag-1 ACF 0.102, limit 0.1).
   Volatility clustering is inherited from the Hawkes news process. Agents don't react to fees in the wind tunnel.

## 7. Ready for Milestone 6?

**Yes.** The optional Milestone 4 rerun (v4) is done too (section 4a). All requested fixes are done, every rerun finished, and the full test suite
passes (232 tests after the v4 code, including the slow ones). CLAUDE.md and all review reports are updated. The results are coherent
enough to write up honestly:
- H1 not supported, with a clear description of what the attacker learned.
- H2 not supported in v3 or v4, with the defender-selection mechanism explained and fixed in v4.
- Evasion against a frozen detector (v3, v4 gen 1), and no evasion once the defender adapts (v4 gen 2-3).
- Ablations showing no component helps.
- A fixed shortcut, documented before and after.

Milestone 6 has not been started.

## 8. Code changed in this round (all tested)

- `src/simulator/agents/institutional.py`: `ModifyingMarketMaker`; `repeg_with_modify` for large passive traders and execution algorithms.
- `src/defender/episodes.py`: `benign_modify_prob`, `subtle_attacker_prob`, attacker start window, subtle intermittent attacker configs.
- `src/attackers/scripted.py`: `SpooferConfig.bait_prob`, `LayeringConfig.layer_prob` (default 1.0 keeps old behaviour and rng stream).
- `src/evaluation/defender_benchmark.py`: per-split episode overrides, `single_feature_scan`; `run_defender_benchmark.py` quick mode.
- `src/evaluation/attacker_eval.py`: `eval_action` (sampled), `policy_dir`; `configs/attacker_sampled.yaml`.
- `src/experiments/explain_alerts.py` + `configs/explainability.yaml`: `generation`; `src/evaluation/milestone5_plots.py`: empty-panel note.
- `configs/defender.yaml`: harder val split; `.gitignore`: curated `before_fix/` folders.
- `src/defender/gnn_model.py`: `GNNConfig.selection` (`auprc` default, or `loss`), selected epoch marked in the history; `src/training/coevolution.py`: `FinetuneConfig.selection`; `configs/coevolution_v4.yaml` (new).
- Tests: `tests/test_hard_negatives.py` (new), two tests in `tests/test_rl_env.py`, two selection tests in `tests/test_gnn_model.py`. Full suite after the v4 code: 232 passed.

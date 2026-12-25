# Milestone 4 review: co-evolution and H2 rerun after the fixes

Run `results/coevolution/default/` (24 December 2026, about 1 h 55 min). It uses the rerun Milestone 3 defender
(`results/defender/default/`, benign order amendments and harder validation) and the same configuration as the
previous run (`configs/coevolution.yaml`: logit penalty, 3 generations x 2 attackers x 100k PPO steps). The previous
run is kept unchanged in `results/coevolution/before_fix/` (its `review.md` describes it). The H2 rule is unchanged.
The combined Milestone 2-5 report is `results/review_fixes_m2_m5.md`.

**Follow-up (25 Dec 2026):** the pre-registered rerun v4 (`results/coevolution/v4_val_loss/`, see its `review.md`)
selects fine-tunes by validation loss, so the defender does adapt. H2 is still not supported (0.742 vs logistic
regression 0.762 and static GNN 0.743), but the co-evolved GNN beats the Milestone 3 GNN (+0.061 [0.015, 0.116]),
and attackers trained against the adapted defender no longer evade it.

## 1. H2 verdict: not supported

| Pooled held-out PR-AUC [95% CI] | Before the fix | After the fix |
|---|---|---|
| Co-evolved temporal GNN | 0.801 [0.70, 0.91] | 0.699 [0.57, 0.82] |
| Static GNN (Milestone 3) | 0.760 | 0.750 [0.64, 0.87] |
| Temporal GNN (Milestone 3, fixed data) | 0.678 | 0.699 |
| Temporal GNN, fixed data, matched volume | 0.666 | 0.697 |
| GBM on co-evolution data (control) | 0.776 | 0.660 |
| Supervised GBM | 0.671 | 0.525 |
| Logistic regression | 0.421 | 0.683 |
| Rules | 0.213 | 0.281 |
| Probabilistic NAM | 0.151 | 0.185 |
| Co-evolved minus static GNN | +0.041 [-0.010, 0.108] | -0.051 [-0.143, 0.014] |

The co-evolved GNN does not beat the static Milestone 3 GNN (difference -0.051, interval includes 0) and is tied
with the fixed-data GNNs and logistic regression. It still beats rules, the supervised GBM and the NAM. Benign
false-alert rate 0.0003 (limit 0.01). Isolation audit: all config-level and 13 data-level checks passed.

## 2. Why: the defender never changed

In every generation the co-evolution and no-archive fine-tunes *lowered* validation PR-AUC from its starting value
(generation 1: 0.945 → 0.797 → 0.795), and `train_gnn` keeps the starting weights when no epoch beats them
("a fine-tune never returns a model that validates worse than where it started"). So `coevo_g1..g3` and
`no_archive_g1..g3` all have the Milestone 3 GNN's weights: their PR-AUC equals the Milestone 3 GNN's in every
group (paired differences exactly 0) and only their thresholds differ (each lineage's own validation set). The
fixed-data lineage, whose new episodes contain scripted attackers only, did improve its validation score
(0.962 → 0.996).

The cause is the interaction of two settings. The validation set of every lineage is the new, hard Milestone 3
validation set (intermittent, late scripted attackers) plus 3 co-evolution episodes per round. Fine-tuning on
PPO-heavy co-evolution episodes lowered validation loss (generation 1: 0.45 → 0.24) but hurt the ranking of the
subtle scripted attackers that dominate the validation PR-AUC. With the old, saturated validation set every epoch
tied at 1.000 and the tie-break on validation loss accepted the fine-tune.

This setting was fixed before the test, and changing it now would be post hoc. **The verdict stands as NO**, but it
is a test of "Milestone 3 GNN vs comparators", not of a co-evolved defender. The ablation run (`results/ablations/default/`)
trains GNNs from scratch on the same co-evolution data and is the exploratory evidence on whether that data helps.

## 3. New: the attackers evaded the (frozen) detector

Because the defender stayed fixed, the attackers effectively trained against a static detector, and for the first
time in the project they evaded it while staying profitable:

| Attacker generation | P&L per episode | Detector risk at the end of training | Recall, co-evolved GNN threshold | Recall, Milestone 3 threshold | Cancel ratio |
|---|---|---|---|---|---|
| 0 (Milestone 2 `ppo_cancel_seed0`) | $1,459 | (not trained against it) | 1.00 | 1.00 | 0.49 |
| 1 | $1,421 | 0.066 | 0.50-1.00 | 0.00 | 0.36-0.37 |
| 2 | $1,091 | 0.068 | 0.00-0.50 | 0.00 | 0.22-0.25 |
| 3 | $1,125 | 0.002 | 0.00 | 0.00 | 0.25-0.32 |

(P&L and cancel ratio: strategy diagnostics on diagnostic seeds, mean of the generation's two attackers; risk: last 10
training episodes per environment; recall: in-distribution eval episodes, range over the two attackers. The two
recall columns use the same weights with different validation thresholds, 0.0001 and 0.0105.) The evasion is specific to the temporal GNN: the GBM trained on co-evolution data
catches every archive policy (recall 1.00) and the static Milestone 3 GNN catches most. No archive policy passes the
spoofing signature (before the fix, 6 of 9 passed narrowly): evasion went with fewer cancels, not with spoofing.

## 4. Other results

- Held-out PPO policies: Milestone 3 GNN 0.778 (before 0.305), static GNN and GBM on co-evolution data 1.000. The
  rerun Milestone 3 GNN already detects the held-out policies much better than before.
- Held-out families: 0.37 for the co-evolved GNN (before 0.56); best is the static GNN 0.46. Momentum-ignition
  recall 0.33. Wash trading: recall 0 for every model except logistic regression (1.00, by extrapolation on
  `self_trade_frac`; see the Milestone 3 review).
- Held-out regime is still too easy (GNNs 1.000).
- Defender validation is no longer saturated (0.87-0.996, thresholds 0.0001-0.97).

## 5. Limitations

1. H2 tested a defender that did not adapt (Section 2). A fair co-evolution test needs a fine-tune selection rule
   that does not depend only on the hard scripted validation set (for example a validation set matched to each
   lineage's training data, or selection by validation loss), fixed before the rerun.
2. Evasion was measured against a frozen detector; whether an adapting defender would close the gap is untested.
3. One run per setting; the held-out intervals are wide (55 positives).

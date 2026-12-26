# Milestone 4, run v4 (`v4_val_loss`): review

Written for: the dissertation supervisor and examiners, and the author when writing Milestone 6.

Run on 25 Dec 2026, 17:27-18:52 (about 1 h 25 min on AC power, 2 workers). Config `configs/coevolution_v4.yaml`. The rules were fixed in advance in `PREREGISTRATION.md`, which was written before any v4 code ran. Everything in this file comes from `report.md`, `defenders.json`, `strategy_diagnostics.csv` and `heldout_by_generation.csv` in this folder.

## 1. Why v4 exists

In v3 (`results/coevolution/default/`) every co-evolved and no-archive fine-tune lowered validation PR-AUC on the hard scripted val set. Because `train_gnn` keeps the warm-start weights unless a later epoch scores higher, the "co-evolved" GNN was the Milestone 3 GNN, byte for byte. The v3 H2 verdict therefore tested the Milestone 3 GNN, not a co-evolved one.

v4 changes one thing in the method: each fine-tune keeps the epoch with the **lowest validation loss** (`finetune.selection: loss`), for every GNN lineage (co-evolved, no-archive, fixed-data). The warm start is still a candidate. Thresholds are still max-F1 on each model's own val set. Evaluation seeds are fresh (70000-74007, diagnostic seeds 75000-75003), so no number here was seen while choosing the rule. Attacker training, the archive, the controls and the H2 rule are unchanged.

## 2. Primary result: H2 (pre-registered rule, unchanged)

**H2 is not supported.** The co-evolved GNN scores 0.742 [0.62, 0.87] on the pooled held-out splits.

| Comparator | Pooled held-out PR-AUC | Co-evolved minus comparator [95% paired CI] |
|---|---|---|
| Logistic regression | 0.762 | -0.019 [-0.132, 0.095] |
| Static GNN (M3) | 0.743 | -0.001 [-0.036, 0.036] |
| GBM on co-evolution data | 0.684 | +0.058 [-0.017, 0.145] |
| Temporal GNN, fixed data, matched volume | 0.682 | +0.061 [-0.006, 0.135] |
| Temporal GNN (M3) | 0.681 | **+0.061 [0.015, 0.116]** |
| Supervised GBM | 0.607 | **+0.135 [0.054, 0.230]** |
| Rules | 0.401 | **+0.341** |
| Probabilistic NAM | 0.184 | **+0.559** |

The benign false-alert rate is 0.0006 against a limit of 0.01, so that part passes. The verdict fails on the first condition: the interval is not above 0 against logistic regression, the static GNN, the co-evolution GBM or the fixed-data GNN. The no-archive ablation (0.775) is significantly *better* than the archive version (-0.033 [-0.063, -0.009]). That matches the post-fix ablation run (no-archive 0.819 vs full 0.801) and v3.

## 3. Secondary questions (pre-registered, descriptive)

### 3.1 Did the defender adapt? Yes.

Selected epoch per fine-tune (index 0 = warm start; val loss of the selected epoch vs the warm start):

| Lineage | Gen 1 | Gen 2 | Gen 3 |
|---|---|---|---|
| Co-evolved | epoch 2, 0.447 → 0.213 | epoch 2, 0.179 → 0.132 | warm start kept (0.114) |
| No archive | epoch 1, 0.586 → 0.076 | warm start kept | warm start kept |
| Fixed data, matched | epoch 1, 0.187 → 0.153 | epoch 2, 0.128 → 0.051 | epoch 2, 0.044 → 0.012 |

`coevo_g3` equals `coevo_g2`, but neither equals the Milestone 3 GNN. Their held-out PR-AUC is 0.742 vs 0.681, and the paired difference against `gnn_m3` is no longer exactly 0. The co-evolved lineage gained on held-out data in generation 1 (0.681 → 0.763) and gave a little back in generation 2 (0.742). The fixed-data lineage rose and then fell back to its starting level (0.753 → 0.723 → 0.682) while its own val PR-AUC rose to 0.996. That is overfitting to its scripted val set, not a held-out gain.

The val-loss rule fixed the mechanical problem from v3. It did not make co-evolution beat the strong static comparators.

### 3.2 Evasion: gen 1 evades the frozen M3 GNN; gen 2-3 do not evade the adapted defender

| Attacker gen | Trained against | Final risk, last 10 eps | P&L / episode | Cancel ratio (diag.) | Signature passes |
|---|---|---|---|---|---|
| 1 | M3 GNN (frozen) | 0.066 | $1,377 | 0.36-0.38 | 0 of 2 |
| 2 | `coevo_g1` | 1.000 | $1,161 | 0.45-0.54 | 1 of 2 |
| 3 | `coevo_g2` | 1.000 | $1,074 | 0.55-0.63 | 2 of 2 |

- Gen 1 repeats v3's evasion against the frozen M3 GNN: the M3 GNN's recall on `g1_a0` and `g1_a1` is 0, and the fixed-data GNN's is too. The co-evolved GNNs, the static GNN and the co-evolution GBM catch both.
- Against an adapted defender, gen 2 and gen 3 never got their risk down: their training return went negative (-752, -858) and their P&L fell. The evasion seen in v3 was evasion of a *frozen* detector. Once the defender moved, three PPO generations at this budget did not get away again.
- The best response `br_final` (trained against the final co-evolved defender, held out) is caught by every GNN, the co-evolution GBM and the NAM (recall 1.0). In v3 the M3 GNN caught it only 17% of the time.
- 4 of 10 policies pass the spoofing signature (`g0_a0`, `g2_a1`, `g3_a0`, `g3_a1`), each narrowly (passive-fill tilt 0.023-0.037 against a threshold of 0.02). In v3, 0 of 10 passed. As the defender adapts, cancel ratios rise from 0.36 to 0.63. This is weak evidence of a drift towards spoof-like behaviour, but it comes from 4 diagnostic seeds and is not a verified strategy.

### 3.3 Generalisation beyond the training distribution

- **Held-out families** (momentum ignition, wash trading): co-evolved 0.319 vs M3 temporal 0.165, fixed-data 0.134 (both significant), static GNN 0.301 and logistic regression 0.461 (n.s.). Momentum-ignition recall is 0.62 for co-evolved and 0.77 for no-archive, against 0.08 for the M3 GNN. **Wash-trading recall is still 0 for every model except logistic regression**, whose 1.0 is the known extrapolation on `self_trade_frac` (Milestone 3 review).
- **Held-out regime and held-out PPO policies:** PR-AUC 1.0 for every GNN, so these splits do not discriminate (as in v1-v3).
- **Hard negatives:** the co-evolved GNN flags 6.1% of large passive traders and 2.6% of execution algorithms. The M3 GNN flags 0% and 1.1%, the static GNN 11% and 4%. The pooled benign rate stays at 0.06%.

## 4. v3 and v4 side by side

| | v3 (`default/`) | v4 (`v4_val_loss/`) |
|---|---|---|
| Fine-tune selection | val PR-AUC (hard scripted val) | val loss (pre-registered) |
| Defender changed? | No (`coevo_g3` = M3) | Yes (gen 1 and 2 accepted) |
| Co-evolved pooled held-out | 0.699 | 0.742 |
| Static GNN (M3) | 0.750 | 0.743 |
| M3 temporal GNN | 0.699 (same model) | 0.681 (+0.061 [0.015, 0.116] for co-evolved) |
| Logistic regression | 0.683 | 0.762 |
| H2 | not supported | not supported |
| Attacker evasion | gen 1-3 evade the frozen GNN (risk 0.066 → 0.002) | gen 1 evades the frozen M3 GNN; gen 2-3 fail against the adapted GNN (risk 1.0) |
| `br_final` recall (co-evolved GNN) | 0.83 | 1.00 |
| Signature passes | 0 of 10 | 4 of 10 (narrow) |

Evaluation seeds differ between the runs (v3 60000+, v4 70000+). That is why the M3 GNN and the static GNN move by 0.01-0.02 without any change to them. It also gives an idea of how much the same model varies from one seed set to another.

## 5. What the write-up can claim

1. **H2 is not supported in v2, v3 or v4.** It was supported only in v1, where the probability penalty saturated. Co-evolution reliably beats the defender it started from, *once that defender is allowed to change* (v4: +0.061, CI above 0). It does not beat a static GNN or logistic regression trained on the fixed data.
2. **Adaptation closes the evasion loophole, at least at this budget.** A frozen temporal GNN is evaded within one PPO generation (v3, and v4 gen 1). An adapting one is not evaded in two further generations (v4), and its best response is caught.
3. **The archive does not help.** The no-archive lineage is as good or better in v3 (equal), v4 (-0.033 significant) and the ablations.
4. **Generalisation to new families is modest and uneven.** Momentum ignition improves; wash trading is never detected by any GNN.

Limits: one run per configuration; wide bootstrap intervals (±0.12); 3 generations; the val-loss rule was chosen after v3 had shown that the PR-AUC rule fails. That rule was fixed before v4 ran, but it is still a second attempt, and the write-up must report v3 and v4 together.

## 6. Update (26 Dec 2026): two replicates with new training seeds

Two replicates of this configuration (`results/coevolution/v4_rep1`, `v4_rep2`; new attacker, archive, market,
defender-episode, fine-tune, GBM and best-response seeds; the same held-out evaluation episodes) were run as a
pre-registered robustness check. Review: `results/robustness/review.md`, section 5.

- **H2 not supported in either replicate** (co-evolved 0.783 and 0.713 vs logistic regression 0.763 and 0.765), so
  claim 1 above is stable across three seeds. The gain over the starting M3 GNN is significant in 2 of 3 runs
  (+0.061, +0.104, +0.034), so "reliably beats the defender it started from" should read "beats it in 2 of 3 runs".
- **Claim 2 needs softening.** In both replicates generation 1 did *not* evade the frozen M3 GNN (final risk 0.56 and
  0.50, M3 recall 0.5, against 0.066 and 0 here). Evasion of the frozen detector is seed-dependent; adapted
  defenders were never evaded, and `br_final` was caught by every GNN in all three runs.
- Claim 3 holds: the no-archive lineage is level or better in all three runs (0.775, 0.781, 0.739).
- The "4 of 10 policies pass the signature" result (3 of 9 cancel-enabled policies in each replicate) is not
  evidence of spoofing: the signature also passes in a market where nobody can be deceived (`results/robustness/review.md`, section 2).

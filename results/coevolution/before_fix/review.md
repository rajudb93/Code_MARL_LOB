> **Archived pre-fix run** (moved from `default/` on 24 Dec 2026). Paths below that say `default/` refer to this run as it was. The rerun after the Milestone 2-5 fixes (benign order amendments, harder validation) is in `default/`; see `results/review_fixes_m2_m5.md`.

# Milestone 4 review: co-evolution rerun with a non-saturating penalty (H2)

Run `results/coevolution/default`, 19 Dec 2026, about 1.5 h on AC power. Same design as the first run
(`results/coevolution/v1_prob_penalty/`, see its `review.md`) with two changes:

1. **Detector penalty on the clipped logit** instead of the probability: score = clip((logit + 10) / 25, 0, 1),
   streamed per 60 s snapshot, times $2,000. Benign accounts (logit about -13) score 0. A detected attacker
   (logit about +10) scores about 0.8, so lowering the logit still pays off.
2. **100k PPO steps** per attacker per generation (was 60k), and the same for the best response.

The scripted-only episodes and the fixed-data control defenders do not depend on the attackers. Their cached
copies were reused (69 episodes, 3 defenders). Generated tables and figures: `report.md`.

## 1. Verdict

**H2 is not supported in this run under the pre-registered rule.** Benign false alerts were 0 (OK), but one
paired interval includes 0:

| Pooled held-out | PR-AUC | Paired diff vs co-evolved GNN [95% CI] | v1 PR-AUC |
|---|---|---|---|
| **Co-evolved temporal GNN** | **0.801** [0.70, 0.91] | | 0.830 |
| Static GNN (M3) | 0.760 | +0.041 **[-0.010, 0.108]** | 0.764 |
| Temporal GNN (M3) | 0.678 | +0.123 [0.055, 0.224] | 0.698 |
| Temporal GNN, fixed data, matched volume | 0.666 | +0.135 [0.051, 0.245] | 0.683 |
| Supervised GBM (M3) | 0.671 | +0.130 [0.028, 0.253] | 0.677 |
| Logistic regression (M3) | 0.421 | +0.381 [0.259, 0.525] | 0.428 |
| Rules (M3) | 0.213 | +0.588 [0.488, 0.675] | 0.221 |
| Probabilistic NAM (M3) | 0.151 | +0.650 [0.539, 0.736] | 0.138 |
| *No-archive ablation* | *0.822* | *-0.021 [-0.050, -0.000]* | *0.826* |
| *GBM on co-evolution data* | *0.776* | *+0.025 [-0.101, 0.161]* | *0.723* |

The co-evolved GNN still beats the temporal M3 GNN, the fixed-data matched control and all classical
baselines with significant margins. It does not significantly beat the **static** M3 GNN (no temporal
memory), which is stronger on the held-out PPO policies (0.785). The v1 verdict was "supported" by a lower
bound of +0.020 against the same comparator. So **H2 is fragile**: it passes or fails on one comparator
depending on the run. Report it in the dissertation as "not robustly supported", with both runs.

## 2. Did the penalty fix restore attacker adaptation? Only partly

| Generation (opponent) | PPO P&L / episode | Streamed penalty score | Final risk | Return | Trend during training |
|---|---|---|---|---|---|
| 1 (M3 GNN, D_0) | $1,497 | 0.11 | 0.002 | +1,002 | score flat, 0.13 to 0.11 |
| 2 (D_1) | $1,246 | 0.77 | 0.988 | -555 | score **rises** 0.68 to 0.78, cancels 170 to 307 |
| 3 (D_2) | $1,149 | 0.77 | 0.987 | -640 | score rises 0.76 to 0.78, cancels 200 to 354 |

- **PPO got worse on its own objective** (corrected 20 Dec 2026; see section 6). In v1 the penalty was a
  constant -$2,000. Now it varies, but only a little once an attacker is detected (the score levels off near
  0.78). During generations 2 and 3 the score *rises* while P&L and return *fall* (g2_a0: return -177 to -648).
  An earlier version of this file said the cancel-driven P&L outweighed the penalty. The curves contradict
  that, because P&L falls too. The policies drift towards random actions: a training failure, not a choice.
- **Generation 1 had nothing to evade.** The M3 GNN already scores the M2 PPO attacker at logit about -7.4
  (score about 0.1). The gen-1 score is unchanged from that.
- **Behaviour still drifts little.** The H1 diagnostics (diagnostic seeds, each policy alone) show cancel
  ratios of 0.37-0.64, P&L falling from $1,339 (g0) to $964-1,033 (g3), and 6 of 9 archive or held-out policies
  passing the spoofing signature by small margins (aggressive opposite-resting share 0.057-0.101 against a 0.05
  threshold). This is the same stochastic-policy effect as in v1, not new spoofing learned under pressure.
- **Archive and forgetting are still untested.** Cross-play is 1.0 almost everywhere for every lineage.
  The archive lineage is now slightly *worse* than no-archive (-0.021, upper bound at 0). With attackers
  this similar, the archive only dilutes the newest data.

## 3. Detection findings that replicate across both runs

- **Held-out PPO policies**: co-evolved GNNs reach PR-AUC 1.0 with recall 0.92-1.0. Fixed-data GNNs reach
  0.31-0.48 PR-AUC and recall 0. This is "unseen policy, familiar family" (same PPO recipe).
- **Held-out families**: 0.56 against 0.51 for the M3 GNN (n.s. this run; +0.12 in v1). Momentum-ignition
  recall is 0.20 (0.40 in v1; 0 for every M3 model). **Wash trading recall is 0 for every model in both runs.**
- **Held-out parameter regime is too easy.** Every GNN, GBM and logreg scores 1.0. It does not discriminate.
- **Benign safety is solid.** Zero false alerts from every GNN, GBM, logreg and rules model on 3,108 benign
  accounts, including the unseen no-cancel PPO trader. The NAM flags 7% of large passive traders.
- **Thresholds are saturated.** The val thresholds are about 0.9999-1.0 (val AUPRC 1.0 in every round), so
  recall is fragile. For example, g1_a0 has PR-AUC 1.0 but recall 0 under the co-evolved GNN. Rely on the
  ranking metrics.
- **Much of the gain is the data, not the GNN.** The GBM refit on co-evolution data reaches 0.776 (n.s.
  from the GNN).

## 4. Assessment for Milestone 4

Delivered and working:
- the minimax loop with a policy archive;
- streaming non-saturating detector penalty (exact against offline scoring, tested);
- the three controls;
- a 13-check isolation audit that passed at config level and data level;
- the pre-registered H2 rule;
- two complete runs.

The scientific result is weaker than v1 suggested:
- **H2 is borderline**: supported in v1, not supported here, decided by the static-GNN comparator.
- **The attackers did not learn to evade**, but their training was faulty (section 6), so this run does not
  show that evasion is hard. It is closer
  to "data augmentation with RL-attacker episodes" than to a true arms race.
- So neither the archive nor co-evolution against an adapting attacker has been properly tested yet.

## 5. Options considered on 19 Dec 2026 (option 2 was piloted, see section 6)

1. **Accept and write up as is.** Report both runs and call H2 "not robustly supported". Explain the
   saturation diagnosis and that the fix did not produce evasion. No extra compute.
2. **Make evasion learnable** (about 2-3 h per rerun). Options:
   - train attackers from scratch, or with a higher entropy coefficient, rather than warm-starting;
   - use more steps (300k, as in M2);
   - give the observation the attacker's own streamed risk, so the policy can condition on it.
   Any of these could restore a real arms race.
3. **More seeds for the H2 comparison** (about 30 min, eval only). Add H2 eval episodes to narrow the
   static-GNN interval. This does not touch the adaptation weakness.

## 6. Evasion pilot (20 Dec 2026): failed, and why

`results/coevolution/pilot_evasion/`, config `configs/evasion_pilot.yaml`. Two arms retrained g1_a0 against D_1 for
200k steps, with the attacker's own score in the observation and entropy coefficient 0.05. The second arm also had
a longer credit horizon (gamma 0.999, lambda 0.99). One training seed each, 8 paired unseen markets.

| Policy | Detector score | Diff vs parent [95% CI] | P&L | Return | Policy entropy (max 4.48) | P(cancel) |
|---|---|---|---|---|---|---|
| Parent g1_a0 | 0.510 | | $1,487 | +234 | 2.36 | 0.15 |
| v2 g2_a0 (original settings) | 0.739 | +0.229 [0.065, 0.443] | $1,241 | -460 | 2.79 | 0.18 |
| Score + entropy | 0.782 | +0.272 [0.091, 0.518] | $331 | -1,535 | 4.34 | 0.70 |
| Score + entropy + horizon | 0.782 | +0.272 [0.091, 0.518] | $482 | -1,308 | 4.24 | 0.77 |

**By the success rule fixed before the run, both arms fail.** But they fail because they collapsed to nearly random
actions (uniform play has entropy 4.48 and P(cancel) 0.75), not because they tried to evade and could not.

**Likely cause: penalty spikes drown the trading signal.** In two diagnostic episodes of the parent, the 60 s penalty
steps (up to $459 and $1,159, against a per-step P&L standard deviation of about $6) made up 90-97% of the reward
variance, and they raised the advantage standard deviation 2-5 times. PPO normalises advantages, so the P&L signal
shrinks and the entropy bonus takes over. The higher entropy coefficient made this worse. The v2 generations show a
milder form (entropy 2.36, 2.79, 3.05 over g1_a0, g2_a0, g3_a0). This mechanism fits the data but has not been tested
by an intervention.

**What can be claimed:** no PPO attacker in any run lowered its detection score. **What cannot:** that evasion is hard
or impossible. The parent itself scores only 0.03-0.18 in 3 of 8 markets, so low-score behaviour is within reach.

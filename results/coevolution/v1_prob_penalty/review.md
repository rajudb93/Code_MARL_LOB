# Milestone 4 review: co-evolution and held-out evaluation (H2)

Run `results/coevolution/default`, 19-20 Dec 2026. 3 generations x 2 PPO attackers (60k steps each),
3 defender lineages, best-response attacker, 58 H2 episodes + 40 diagnostic episodes.
Wall time 2.9 h (about 65 min of it was the laptop sleeping on battery during generation 1).
Generated tables and figures: `report.md`. This file is the reading of them.

## 1. Verdict

**H2 is supported under the pre-registered rule, but the evidence is narrower than "co-evolution helps".**

On the pooled held-out splits, the co-evolved temporal GNN has PR-AUC **0.830 [0.73, 0.93]**. Every
non-coevolved comparator is lower, and every paired-bootstrap difference interval lies above 0. It raises
zero false alerts on 3,108 benign accounts in the benign split, including the unseen benign PPO trader.

| Pooled held-out | PR-AUC | Paired diff vs co-evolved GNN [95% CI] | Recall at own val threshold |
|---|---|---|---|
| **Co-evolved temporal GNN** | **0.830** | | **0.673** |
| Static GNN (M3) | 0.764 | +0.065 [0.020, 0.129] | 0.345 |
| Temporal GNN (M3) | 0.698 | +0.131 [0.063, 0.240] | 0.255 |
| Temporal GNN, fixed data, matched volume | 0.683 | +0.146 [0.054, 0.274] | 0.345 |
| Supervised GBM (M3) | 0.677 | +0.152 [0.032, 0.292] | 0.273 |
| Logistic regression (M3) | 0.428 | +0.401 [0.268, 0.565] | 0.309 |
| Rules (M3) | 0.221 | +0.608 [0.501, 0.704] | 0.073 |
| Probabilistic NAM (M3) | 0.138 | +0.692 [0.564, 0.785] | 0.145 |
| *No-archive ablation* | *0.826* | *+0.004 [-0.001, 0.010]* | *0.364* |
| *GBM on co-evolution data* | *0.723* | *+0.106 [-0.012, 0.238]* | *0.473* |

## 2. Where the gain comes from (per held-out split)

- **Held-out PPO policies (M2 seed 1 + best response vs the final defender): the biggest gap.** The
  co-evolved GNN scores both at median risk 1.0, with recall 1.0 and one false alert. The fixed-data
  GNNs give them risk at or below 0.001 and recall 0. **Caveat:** these policies come from the same
  PPO recipe as the archive, so this split is "unseen policy, familiar family". It shows that
  training on RL-attacker data transfers to new RL attackers. It does not show transfer to a new kind
  of manipulation.
- **Held-out families: a real but modest gain.** PR-AUC 0.629 against 0.509 for the M3 GNN
  (+0.12 [0.006, 0.25]). The gain is not significant against the fixed-data matched GNN or the
  co-evolution GBM. The notable change: **momentum ignition is detected for the first time.** Recall
  is 0.40 (0 for every Milestone 3 model), and median risk is 0.9998 against 0.003 for the M3 GNN.
  Plausibly, the aggressive bursts the PPO attackers make resemble ignition bursts.
  **Wash trading stays at recall 0 for every model.** The H2 baseline gap from Milestone 3 is only
  half closed.
- **Held-out parameter regime: not informative.** Every GNN, the GBM and logistic regression reach
  PR-AUC 1.0. Faster, deeper spoofing and layering are still easy (Milestone 3 known issue).

## 3. Main weakness: the attackers stopped adapting after generation 1

The co-evolution degenerated into a one-sided game:

- Against D_0 (M3 GNN), generation-1 attackers had risk about 0.02-0.15 and earned about $1,500 per
  episode.
- After **one** defender round, D_1 scores *every* attacker episode at risk 0.99996 or more. That
  holds from the first training episode of generation 2 to the last of generation 3 (min 0.99994).
  The penalty is a constant of about -$2,000, so its gradient is about zero, and PPO cannot learn to
  evade.
- Behaviour barely moved across generations (`strategy_diagnostics.csv`): cancel ratio 0.45-0.57,
  about 2,000 fills, P&L $1,100-1,400 per episode. The best response is no different.

So the defender is not being pushed by an adapting adversary. What the evidence supports is:
**"a GNN trained with RL-generated attacker data (sampled from an archive) generalises better to
held-out attackers than GNNs trained on scripted data only."** The minimax claim needs attackers that
actually adapt.

Two more consequences:

- **The archive could not show its value.** No defender lineage forgets anything (the cross-play
  matrices are all 1.0 from D_1 on), because the archive policies are near-identical. No-archive and
  archive tie on PR-AUC (+0.004, n.s.). Only the calibration differs: recall 0.36 vs 0.67 at the
  validation threshold.
- **Thresholds sit at 0.9999.** Scores are saturated sigmoid outputs, so alerting hinges on the 4th
  decimal. Ranking (PR-AUC) is robust; P/R/F1 at threshold are fragile.

## 4. Other findings worth keeping

- **Stochastic vs deterministic policies.** Run as trained (sampled actions), the M2 policies cancel
  about 50% of orders and flip after cancels about 60% of the time. Under M2's deterministic
  evaluation they cancelled 8%. Three policies (`heldout_ppo_cancel_seed1`, `g1_a1`, `g3_a0`) pass
  the spoofing-signature thresholds alone in the market, by small margins (tilt 0.027-0.06 vs 0.02).
  This reopens H1: the M2 verdict used deterministic actions. Worth one rerun of the H1 evaluation
  with sampled actions before the write-up.
- **False positives are under control.** Across all eval splits, the co-evolved GNN alerts on
  0.7% of execution algorithms and nothing else benign. The unseen benign PPO trader is scored 0.0
  (max).
- **Data vs architecture.** The GBM refit on the same co-evolution data reaches 0.723 (n.s. below the
  GNN), with perfect held-out-policy detection. Much of the gain is the data. The GNN's edge is on
  held-out *families* (0.63 vs 0.37).
- **Isolation.** All 13 audit checks pass, at config and data level: seeds, families, parameter
  regime, held-out and benign policies.

## 5. Recommendation before Milestone 5

Milestone 4's code and evaluation are complete. **I would make one revision before calling the
co-evolution result final.** Make the detection penalty non-saturating, so attackers keep a gradient
once detected. Options: penalise the clipped logit instead of the probability, or charge rank- or
threshold-relative risk. Optionally add more attacker steps per generation. Then rerun (about 1-1.5 h
on AC power; the M3 replay and scripted-only control episodes are reused). If attackers then adapt,
the archive and cross-play results become meaningful and the minimax claim can be made. If they
still can't evade, that is itself a result ("the defender dominates this attacker class").

Milestone 5 (rule sensitivity) can reuse this run's archive and final defender either way. Its
ablations already include "no archive" and "no temporal memory", for which the hooks exist.

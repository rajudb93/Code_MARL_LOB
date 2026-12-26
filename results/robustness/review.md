# Robustness checks for H1 and H2: review

Runs of 25-26 Dec 2026. Reading rules: [PREREGISTRATION.md](PREREGISTRATION.md) (Checks A and B written before any
run; addenda A2 and A3 written after the result that prompted them and before their own runs). Generated tables:
[report.md](report.md), [spoof_mechanism/report.md](spoof_mechanism/report.md),
[spoof_mechanism_offsets/report.md](spoof_mechanism_offsets/report.md). Reproduce:
`.venv/Scripts/python.exe scripts/reproduce.py --profile robustness` (about 4.5 h).

Neither check changes the H1 or H2 rule, and neither replaces a primary result. **H1 and H2 remain not supported.**

## 1. Summary

| Question | Answer |
|---|---|
| Does the cancel advantage of the PPO attacker need traders who can be fooled? (Check A) | **No.** In a market with no depth readers the advantage is the same size: +$730 vs +$673 (deterministic), +$1,400 vs +$1,490 (sampled). This supports "quote management, not spoofing". |
| Does removing depth readers stop bait from paying? (manipulation check) | **Only by the letter of the pre-registered criterion** (one of 5 seeds at -0.010 puts 0 in the seed range). The mean effect stays above 0 (+0.200, 95% interval [+0.007, +0.393]); on 20 seeds it is +0.244 [+0.171, +0.317]. |
| Is the H1 spoofing signature specific to spoofing? | **No.** It passes in 2 of 4 depth-blind runs, where nobody can be deceived, because its imbalance tilt counts the account's own resting orders. A "yes" from the signature alone would not show spoofing. |
| How much of the bait's benefit is deception of depth readers? (A2) | **None measurable:** calibrated minus depth-blind effect +0.068 [-0.034, +0.169] c/share. |
| Does the bait need to be near the touch? (A3) | **Yes.** Bait 8 ticks behind the touch has no effect in either market; at 3 ticks the depth-blind effect is no longer significant. |
| Is "H2 not supported" stable across co-evolution seeds? (Check B) | **Yes: 0 of 3 runs pass.** Co-evolved GNN 0.742 / 0.783 / 0.713 against logistic regression about 0.76 in every run. |
| Does co-evolution at least beat its starting point? | In 2 of 3 runs (interval above 0): +0.061, +0.104, +0.034. |
| Does the generation-1 evasion of the frozen detector replicate? | **No.** v4: final risk 0.066, M3 recall 0. Replicates: risk 0.56 and 0.50, M3 recall 0.5. |

## 2. Check A: H1 in a depth-blind market

**Design.** The calibrated market without the 20 `ImbalanceAgent`s and without the market maker's imbalance skew
(`imbalance.count: 0`, `market_maker.imbalance_skew_ticks: 0`). These were the only agents reading depth beyond the
touch. The depth-blind market still passes all four stylised facts on all 5 held-out seeds.

| Run | Actions | Cancel arm $ | No-cancel arm $ | Advantage D [95% CI] | Calibrated D | Ratio | Signature |
|---|---|---|---|---|---|---|---|
| Retrained in the depth-blind market | deterministic | 985 | 255 | +730 [589, 872] | +673 | 1.08 | passes |
| Retrained in the depth-blind market | sampled | 1,700 | 300 | +1,400 [1,189, 1,611] | +1,490 | 0.94 | fails (tilt 0.005) |
| Milestone 2 policies, not retrained | deterministic | 1,104 | 530 | +575 [351, 798] | +673 | 0.85 | fails |
| Milestone 2 policies, not retrained | sampled | 1,840 | 326 | +1,514 [1,289, 1,740] | +1,490 | 1.02 | passes |

**Pre-registered reading.** D stays above 0 with at least half its calibrated size in both action modes, so the
cancel advantage does not need a spoofable audience. The manipulation check passes by its letter only; Section 3
shows that bait keeps paying without depth readers, so the depth-blind market removes the *deceivable audience*
but not every way displayed liquidity can pay. That limits the reading to: the cancel advantage does not depend on
deceiving depth readers.

**The signature fires without deception.** The retrained deterministic cancel arm passes (opposite resting share
0.064, tilt 0.183, flip rate 0.39) although it cancels only 6% of its orders, and the Milestone 2 policies pass
with sampled actions. The scripted spoofer's tilt *rises* from 0.047 to 0.129 when the depth readers are removed.
The cause is in `src/attackers/diagnostics.py`: the tilt is the top-5 book imbalance just before the fill, and that
book includes the account's own resting orders. An account that rests large orders opposite its fills tilts the
book itself, and in a thinner book its own orders weigh more. The signature therefore measures a *pattern*
(resting opposite volume, a tilted book, flips after cancels), not an *effect on other traders*.

Consequences for H1:
- The verdict "not supported" in the calibrated market is unaffected: the attacker failed the signature there.
- A "supported" verdict from this rule would have needed a counterfactual like this one to rule out a
  self-generated tilt. The narrow passes of some archive policies in Milestone 4 (3-4 of 9 per run) are not
  evidence of spoofing.
- A stricter tilt would exclude the account's own orders. This is noted as a limitation and future work; the
  pre-registered rule is not changed.

## 3. Addendum A2: why does bait still pay?

Scripted spoofer (3 x 1,000 shares of bait 1 tick behind the touch, 3 s before each 100-share trade) against its
no-bait control, 20 seeds, 2 h sessions, per-cycle records.

| Market | Effect (c/share) | Positive seeds | Cycles with bait hit | Effect when hit | Effect when not hit |
|---|---|---|---|---|---|
| Calibrated | +0.312 [+0.237, +0.387] | 20/20 | 54% | -0.138 | +0.842 |
| Depth-blind | +0.244 [+0.171, +0.317] | 18/20 | 52% | -0.255 | +0.785 |

- **Deception component** (calibrated minus depth-blind): +0.068 [-0.034, +0.169]. About 78% of the bait's benefit
  remains with nobody reading depth; the deceptive part is not distinguishable from 0 at this sample size.
- **The "cushion" hypothesis was not supported as stated.** It predicted gains in cycles where bait was hit and
  none otherwise; the opposite happened. The split conditions on the price path: bait is hit when the price moves
  towards it, which also worsens the genuine trade. So it sorts cycles by price direction and cannot identify the
  channel. This was flagged as a risk in the addendum ("descriptive, not causal").

## 4. Addendum A3: does the bait need to reach the touch?

Because conditioning on outcomes cannot separate the channels, A3 changes the bait itself: the same spoofer with
bait 3 or 8 ticks behind the touch, 12 seeds per market, against the same control.

| Bait distance | Calibrated | Depth-blind | Deception component (Welch) |
|---|---|---|---|
| 1 tick (A2, 20 seeds) | +0.312 [+0.237, +0.387] | +0.244 [+0.171, +0.317] | +0.068 [-0.034, +0.169] |
| 3 ticks | +0.123 [+0.036, +0.211] | +0.045 [-0.055, +0.145] | +0.079 [-0.046, +0.204] |
| 8 ticks | +0.008 [-0.065, +0.082] | +0.001 [-0.002, +0.005] | +0.007 [-0.067, +0.080] |

- **Touch channel: supported.** The effect falls with distance and is gone at 8 ticks (bait never hit there). In
  the depth-blind market every agent reads only the best prices or the mid, so bait pays only by coming close to,
  or becoming, the best price. The exact route (bait becoming the best price and anchoring touch-reading quotes,
  or absorbing order flow) is not identified.
- **Deception at 3 ticks: none measurable.** The calibrated market gains more than the depth-blind one at 1 and 3
  ticks (+0.068, +0.079), which is consistent with a small effect on depth readers, but neither difference is
  distinguishable from 0 at these sample sizes.
- **For Milestone 1:** the positive control is right that bait improves execution, but at most a small part of it
  comes from deceiving depth readers; most of it needs the bait to sit next to the touch, where it is close to
  real liquidity.

## 5. Check B: three co-evolution seeds

Same starting attacker and defender, same held-out evaluation episodes; new training seeds (attacker PPO, archive
sampling, attacker market seeds, defender episodes, fine-tune, GBM, best response).

| Run | Co-evolved GNN [95% CI] | Logistic regression | Static GNN | M3 temporal GNN | No archive | Accepted generations | H2 |
|---|---|---|---|---|---|---|---|
| v4 (pre-registered) | 0.742 [0.62, 0.87] | 0.762 | 0.743 | 0.681 | 0.775 | 1, 2 | not supported |
| Replicate 1 | 0.783 [0.67, 0.90] | 0.763 | 0.742 | 0.679 | 0.781 | 2 | not supported |
| Replicate 2 | 0.713 [0.58, 0.86] | 0.765 | 0.738 | 0.679 | 0.739 | 2, 3 | not supported |

Co-evolved minus comparator over the three runs (mean, range, runs with the interval above 0):

| Comparator | Mean | Range | Runs above 0 |
|---|---|---|---|
| Logistic regression | -0.017 | -0.052 to +0.020 | 0/3 |
| Static GNN (M3) | +0.005 | -0.025 to +0.041 | 0/3 |
| Temporal GNN, fixed data, matched volume | +0.039 | -0.048 to +0.104 | 1/3 |
| Temporal GNN (M3, the starting point) | +0.066 | +0.034 to +0.104 | 2/3 |
| Supervised GBM | +0.125 | +0.079 to +0.162 | 3/3 |
| Rules | +0.346 | +0.321 to +0.377 | 3/3 |
| Probabilistic NAM | +0.565 | +0.545 to +0.590 | 3/3 |

Readings:
- **H2 not supported, stable across three seeds** (pre-registered reading for 0 of 3). The co-evolved GNN is
  level with the static GNN and logistic regression in every run; the seed moves it by about ±0.035.
- **Gain over the starting detector is seed-dependent:** significant in v4 and replicate 1, not in replicate 2.
  In replicate 2 the fixed-data GNN on matched volume is even significantly better (-0.048 [-0.085, -0.016]).
- **The archive still shows no benefit:** the no-archive control is level or better in every run.
- **The defender adapts in every run** (at least one accepted fine-tune), but in different generations.
- **Evasion of the frozen detector did not replicate.** Generation-1 attackers, trained against the frozen M3 GNN,
  ended at final risk 0.066 in v4 but 0.56 and 0.50 in the replicates, with M3 recall 0.5 instead of 0. Against
  adapted defenders every run ends at risk 1.0. The best response `br_final` is caught by every GNN in every run.
  So "attackers can evade a frozen detector" rests on v3 and v4 only and is seed-dependent.
- **Constant across runs:** benign false-alert rate at most 0.0006; wash-trading recall 0 for the co-evolved GNN;
  3-4 of 9 cancel-enabled policies pass the spoofing signature narrowly (not evidence of spoofing, Section 2).

## 6. What changes in the write-up

- H1: keep "not supported". Add the depth-blind result as the main support for "quote management, not spoofing",
  and the signature's lack of specificity as a limitation of the H1 test.
- Milestone 1 positive control: bait improves execution, but only when it sits near the touch, and at most a
  small, statistically undetected part of the gain comes from deceiving depth readers. Describe the control as
  "bait near the touch improves execution", not "the market can be spoofed by deception". This also means the
  calibrated market offers little reward for deception, which is one more reason PPO did not learn to spoof.
- H2: "not supported" is now stable across three co-evolution seeds. Report the spread (0.713-0.783).
- Evasion: report it as seed-dependent (1 of 3 v4-setting runs, plus v3).

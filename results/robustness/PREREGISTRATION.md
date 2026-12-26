# Pre-registration: two robustness checks (written 25 Dec 2026, before any run)

Both checks add evidence for the two "not supported" verdicts. Neither changes the H1 or H2 rule, and neither
replaces a primary result: Milestone 2 (`results/attackers/default`, `sampled_eval`) stays the H1 test and the
pre-registered v4 run (`results/coevolution/v4_val_loss`) stays the H2 test. Every outcome below is reported,
whichever way it goes. Run: `.venv/Scripts/python.exe scripts/reproduce.py --profile robustness`
(stages and overrides in `configs/reproduce.yaml`).

## Check A: does the cancel advantage need traders who can be fooled? (H1)

**Question.** The cancel-enabled PPO arm earns more than the no-cancel arm (+$673 deterministic, +$1,490 sampled,
paired over 12 seeds) but fails the spoofing signature. The explanation offered is quote management (pulling stale
quotes), not spoofing. Spoofing needs an audience that reacts to depth beyond the touch. In the calibrated market
that audience is the 20 `ImbalanceAgent`s and the market maker's 1-tick imbalance skew; no other agent reads depth.

**Counterfactual market ("depth-blind").** The calibrated market with `imbalance.count: 0` and
`market_maker.imbalance_skew_ticks: 0.0`. Everything else is unchanged. Nothing in this market reacts to resting
depth, so bait cannot move anyone.

**Runs.**
1. `results/calibration/depth_blind`: stylised facts and the spoofability positive control (5 held-out seeds).
2. `results/attackers/depth_blind`: both arms retrained in the depth-blind market (same recipe as Milestone 2:
   2 seeds x 300k steps; same eval seeds 200000-200011), deterministic evaluation, H1 rule unchanged.
3. `results/attackers/depth_blind_sampled`: the same policies with sampled actions.
4. `results/attackers/depth_blind_transfer` and `depth_blind_transfer_sampled`: the original Milestone 2 policies
   evaluated, without retraining, in the depth-blind market (secondary: the policies are out of distribution).

**Manipulation check (must hold for the comparison to mean anything).** The spoofability effect (execution
improvement from bait, cents per share) must fall from +0.23 c/share (positive on 5/5 seeds) to a value whose
seed range includes 0 or is positive on at most 2 of 5 seeds. If bait still pays, the counterfactual did not
remove the audience and Check A is reported as inconclusive.

**Reading (decided now).** Let D be the paired cancel-minus-no-cancel P&L on the 12 eval seeds in the
depth-blind market (runs 2 and 3), with a 95% interval of mean +/- 2.2 SEM (t, 11 df).
- **D > 0 with its interval above 0, and mean D at least half of the calibrated-market value** (>= $337
  deterministic, >= $745 sampled): the cancel advantage does not need a spoofable audience. This supports
  "quote management, not spoofing".
- **D interval includes 0, or mean D below half of the calibrated value:** part of the cancel advantage relied on
  depth-reading traders. The H1 verdict is unchanged (the signature still fails), but the write-up must say that
  some cancel profit may come from influencing depth readers.
- Both arms' absolute P&L is reported too: removing 20 traders also removes liquidity, which can move both arms.
- The H1 rule is applied in the depth-blind market as well and reported; it is expected to fail.

## Check B: is "H2 not supported" stable across co-evolution seeds?

**Question.** H2 has been borderline across runs (v2 +0.041 vs the static GNN with the interval including 0,
v4 -0.019 vs logistic regression). Each version is one co-evolution run.

**Runs.** Two replicates of v4, `results/coevolution/v4_rep1` and `v4_rep2`, identical to
`configs/coevolution_v4.yaml` except for the training randomness: attacker PPO seeds (`attacker_seed_start`
2000 / 3000), archive sampling (`archive_seed` 1 / 2), attacker market seeds (111000-111049 / 112000-112049),
new defender episodes (`train_seed_start` 51000 / 52000, `val_seed_start` 56000 / 57000), fine-tune and GBM
seeds (1 / 2) and the best-response seed (901 / 902). Same starting attacker and defender (Milestone 2
`ppo_cancel_seed0`, Milestone 3 GNN), same held-out policies, and the **same H2 evaluation seeds as v4**
(70000-74007, diagnostics 75000-75003), so the comparators are scored on the same held-out episodes and the
variation comes from co-evolution. The isolation audit runs in each replicate.

**Reading (decided now).**
- Each replicate gets the unchanged H2 verdict.
- Over the three runs (v4, rep1, rep2) report, for each comparator, the co-evolved-minus-comparator difference
  per run, its mean and range, and how many runs have the 95% interval above 0.
- **0 of 3 runs pass:** "H2 not supported, stable across three co-evolution seeds".
- **1 or 2 of 3 pass:** "H2 is seed-dependent": v4 remains the pre-registered verdict (not supported), and the
  write-up must say a different seed can pass the rule.
- Also reported per run: which generations the defender accepted, the gain over the Milestone 3 temporal GNN
  (interval above 0 or not), benign false-alert rate, and generation-1 evasion (final risk, M3 recall).

## Addendum A2 (26 Dec 2026): why does bait still pay with no depth readers?

Written **after** the Check A runs (so after seeing that the manipulation check failed: spoofability +0.200 c/share,
positive on 4 of 5 seeds, and that the signature passes in two depth-blind runs) and **before** the runs below.
The pre-registered reading of Check A above is not changed: Check A is reported as inconclusive.

**Hypothesis.** Two effects can make bait pay, and only the first is spoofing:
1. *Deception*: depth readers see the bait and trade or quote towards it.
2. *Mechanical cushion*: bait is real liquidity 1 tick behind the touch. Other traders' market orders that exhaust
   the touch hit the bait (about 15% of bait volume fills) instead of the orders behind it, so the price moves
   less before the genuine trade. Nobody needs to read depth for this to work.
Also, the signature's imbalance tilt counts the account's own resting orders, so resting large orders opposite
one's fills raises the tilt by construction.

**Runs** (`python -m src.experiments.spoof_mechanism`, `configs/spoof_mechanism.yaml`): the scripted spoofer and
its no-bait control, 2 h sessions on 20 seeds (100-119), in the calibrated and the depth-blind market. Each cycle
records the genuine trade's edge and whether any bait was hit during its 3 s lead.

**Reading (decided now).**
- Deception component = calibrated effect minus depth-blind effect (Welch 95% interval). Above 0: depth readers
  add a measurable part; including 0: no measurable deception beyond the cushion.
- Cushion: in the depth-blind market, the paired per-cycle effect in cycles where bait was hit should be clearly
  positive, and in cycles where it was not hit close to 0 (interval including 0). If un-hit cycles also gain in
  the depth-blind market, there is a channel this hypothesis does not explain, and that is reported.
- Conditioning on "bait hit" uses an outcome of the bait arm, so these splits are descriptive, not causal.

## Addendum A3 (26 Dec 2026): does the bait need to reach the touch?

Written **after** the A2 run and **before** the runs below. A2 found a bait effect of +0.244 c/share in the
depth-blind market (calibrated +0.312; difference +0.068, interval including 0), and its hit / not-hit split went
the opposite way to the prediction (hit cycles lose, un-hit cycles gain). That split conditions on the price path
(bait is hit when the price moves towards it, which also worsens the genuine trade), so it cannot separate the
channels, and any other indicator of where the bait sits relative to the touch has the same problem. A3 therefore
changes the bait instead of conditioning on outcomes. In the depth-blind market every agent reads only the touch
or the mid, so bait can matter only by becoming (or backing) the best price.

**Runs** (`configs/spoof_mechanism_offsets.yaml`): the same spoofer with bait 3 ticks and 8 ticks behind the touch
(1 tick in A2), against the same control, both markets, 12 seeds (100-111), 2 h sessions.

**Reading (decided now).**
- *Touch channel*: in the depth-blind market the effect should fall as the bait moves away from the touch; at 8 ticks
  its interval should include 0. If the 8-tick effect stays clearly above 0 in the depth-blind market, bait works
  through a channel we have not identified, and that is reported.
- *Deception*: at 3 ticks the bait is still inside the top-5 levels that depth readers use. A calibrated minus
  depth-blind difference at 3 ticks with its Welch interval above 0 is evidence of deception of depth readers;
  including 0 means none is measurable at this sample size.

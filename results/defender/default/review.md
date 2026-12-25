# Milestone 3 review: rerun after the layering-shortcut fix and harder validation

Run `results/defender/default/` (24 December 2026). The run before the fixes is kept unchanged in
`results/defender/before_fix/` (with its own `review.md`). The combined Milestone 2-5 report is
`results/review_fixes_m2_m5.md`.

## 1. What changed

1. **Benign agents amend orders.** Each extra market maker (`ModifyingMarketMaker`), large passive trader and
   execution algorithm (`repeg_with_modify`) re-pegs with `modify` instead of cancel-and-replace with probability
   `benign_modify_prob = 0.5`. Before, the scripted layering agent was the only account that ever modified an
   order.
2. **Harder validation split.** Validation PR-AUC was 1.000 for the GNN, GBM and logistic regression, so the
   max-F1 thresholds sat at about 0.9999 and meant little. `val` now has 12 episodes (seeds 20000-20011) in which
   every attacker is an *intermittent, low-intensity* spoofer or layerer (slow cycles and small bait inside the
   training ranges, bait in only 20-60% of cycles) that starts between 1200 s and 1740 s, with more benign
   look-alikes (`configs/defender.yaml`, `SplitConfig.episode`). Only seen attacker types and val seeds are used.
   Settings were chosen by scoring the probe models on candidate val settings, with no test data generated yet
   (the probe run trained on train/val only). Milder candidates (late starts or subtle parameters alone) left GBM
   and logistic regression at 1.000.
3. **Single-feature scan.** `single_feature_scan.csv` scores every raw feature, both directions, for each attacker
   type against all benign accounts.

Train and test settings are unchanged apart from the benign amenders; all episodes were regenerated.

## 2. Results (AUPRC at the last snapshot)

| Model | Val before | Val after | Test before | Test after | Held-out before | Held-out after |
|---|---|---|---|---|---|---|
| Temporal hetero GNN | 1.000 | 0.930 | 1.000 | 1.000 | 0.366 | 0.216 [0.11, 0.38] |
| GNN without temporal memory | 1.000 | 0.596 | 0.992 | 1.000 | 0.308 | 0.214 |
| Supervised GBM | 1.000 | 0.911 | 1.000 | 1.000 | 0.278 | 0.084 |
| Logistic regression | 1.000 | 0.978 | 1.000 | 1.000 | 0.016 | 0.458 [0.27, 0.67] |
| Probabilistic NAM | 0.938 | 0.314 | 0.846 | 0.853 | 0.005 | 0.005 |
| Rules (tuned) | 0.547 | 0.016 | 0.221 | 0.262 | 0.008 | 0.007 |

Validation thresholds (max F1): GNN 0.9996 → 0.0105, static GNN 0.9999 → 0.0004, logistic regression 1.0 → 0.9994,
GBM 0.56 → 0.9996. With the GNN's threshold now meaningful, its test recall rose from 0.89 to 1.00 and its
held-out recall from 0 to 0.09 (momentum ignition 0.17, wash trading 0).

## 3. Shortcut check

| Feature alone (AUPRC, one type vs all benign) | Before | After |
|---|---|---|
| `log_modifies` for layering, test | 1.000 | 0.329 |
| `log_modifies` for layering, val | 1.000 | 0.053 |
| Best single feature for spoofing, test | 0.54 (`flip_after_cancel_rate`) | 0.58 (`flip_after_cancel_rate`) |
| Best single feature for layering, test | 1.00 (`log_modifies`) | 0.69 (`flip_after_cancel_rate`) |
| `self_trade_frac` for wash trading (held-out) | 1.000 | 1.000 |
| `log_market_orders` for momentum ignition (held-out) | 0.882 | 0.915 |

Before values are recomputed from the archived cache (`features.npz`). After the fix no single feature identifies
spoofing or layering. Two held-out families are identified by the feature that defines them (wash traders trade
only with themselves; momentum ignition is bursts of market orders). These are properties of the behaviour, not
simulator artefacts, and no detector is trained on those families. They do show that a simple rule (self-trade
share, market-order bursts) would catch them, while the learned detectors do not (Section 4).

## 4. Issues

1. **Seen types are still easy.** Test AUPRC is 1.000 for the GNN, GBM and logistic regression, although no single
   feature exceeds 0.69. Only the deliberately hard validation set is unsaturated.
2. **Logistic regression and wash trading.** Logistic regression now flags every wash trader (held-out recall 0.45,
   AUPRC 0.46, up from 0.016). Wash traders have `self_trade_frac = 1`, far outside the training range (benign
   noise traders self-trade in about 0.1% of trades), so a small positive weight extrapolates to a high score. It
   is not a learned concept of wash trading.
3. **First false alerts on hard negatives.** With meaningful thresholds the temporal GNN flags 4-5% of execution
   algorithms (1 of 23 on test; test precision 0.95), and the static GNN 4-15% of execution algorithms and up to 10%
   of large passive traders. GBM and logistic regression raise none (their thresholds stay near 1).
4. **Validation is harder than test by design.** Thresholds are tuned to catch early, intermittent attackers, so they
   are lower than a test-like validation set would give. This is the intended trade-off (meaningful thresholds),
   but precision on test is now below 1 for the GNN.
5. **Held-out generalisation fell for the GNN and GBM** (0.37 → 0.22, 0.28 → 0.08). The training data changed (benign
   amenders), so this is a different benchmark; held-out PR-AUC was never high and its intervals are wide.
6. **The episode market still passes 7 of 8 stylised-fact checks.** Two 6.5 h sessions of the episode market (calibrated
   market + hard negatives, `benign_modify_prob` 0.5; seeds 100 and 101) pass heavy tails, volatility clustering and
   the volume-volatility link on both seeds. Seed 101 fails the lag-1 autocorrelation limit narrowly (0.102 against
   0.1; before the fix 0.119), the same 7/8 as before. Output: `episode_facts.json`
   (`results/fix_pipeline/episode_facts.py`).

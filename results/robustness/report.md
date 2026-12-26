# Robustness checks for H1 and H2

Reading rules fixed before the runs: [PREREGISTRATION.md](PREREGISTRATION.md). Neither check changes the H1 or H2 rule or replaces a primary result. Rebuild with `python -m src.experiments.robustness_report`.

## Check A: does the cancel advantage need traders who can be fooled? (H1)

Depth-blind market: the calibrated market without the 20 imbalance traders and without the market maker's imbalance skew, so nothing reacts to resting depth.

**Manipulation check (bait must stop paying).** Spoofability effect +0.200 c/share (SEM 0.070), positive on 4/5 seeds, range [-0.010, +0.427] (calibrated market: +0.233, positive on 5/5). **Passed** by the pre-registered criterion (seed range includes 0, or positive on at most 2 seeds); but the mean is still above 0 (95% t interval [+0.007, +0.393]), so bait keeps paying through some channel (addenda A2, A3). Stylised facts in the depth-blind market (pass rate over 5 seeds): heavy_tails 100%, volatility_clustering 100%, no_linear_autocorrelation 100%, volume_volatility_correlation 100%.

P&L in $ per 15-minute episode, 12 paired eval seeds; D = cancel minus no-cancel, 95% t interval; reference = the same quantity in the calibrated market; ratio = D / reference.

| run | policies | actions | cancel_pnl | no_cancel_pnl | d_mean | d_lo | d_hi | reference_d_mean | ratio | opp_resting_share | imbalance_tilt | flip_after_cancel_rate | cancel_ratio | signature | spoofer_minus_control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| depth_blind | retrained in the depth-blind market | deterministic | 985.320 | 254.887 | 730.433 | 589.035 | 871.830 | 673.475 | 1.085 | 0.064 | 0.183 | 0.390 | 0.063 | True | 10.579 |
| depth_blind_sampled | retrained in the depth-blind market | sampled | 1700.030 | 300.265 | 1399.765 | 1189.023 | 1610.507 | 1489.982 | 0.939 | 0.093 | 0.005 | 0.634 | 0.503 | False | 10.579 |
| depth_blind_transfer | Milestone 2 policies (not retrained) | deterministic | 1104.251 | 529.519 | 574.732 | 351.449 | 798.015 | 673.475 | 0.853 | 0.049 | 0.049 | 0.488 | 0.069 | False | 10.579 |
| depth_blind_transfer_sampled | Milestone 2 policies (not retrained) | sampled | 1840.267 | 325.815 | 1514.452 | 1289.049 | 1739.854 | 1489.982 | 1.016 | 0.118 | 0.031 | 0.662 | 0.479 | True | 10.579 |

**Reading:** the cancel advantage does not need a spoofable audience (both action modes). H1 supported in any depth-blind run: yes.

## Check B: is "H2 not supported" stable across co-evolution seeds?

v4 and two replicates with new training seeds and the same H2 evaluation episodes.

| run | h2_supported | pooled_auprc | best_comparator | best_comparator_auprc | no_archive_auprc | accepted_generations | heldout_by_generation | benign_false_alert_rate | gen1_final_risk | gen1_recall_m3 | last_gen_final_risk | br_final_recall_coevo | wash_recall_coevo |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v4_val_loss | False | 0.742 | logreg | 0.762 | 0.775 | 1 2 | 0.681 -> 0.763 -> 0.742 -> 0.742 | 0.001 | 0.066 | 0.000 | 1.000 | 1.000 | 0.000 |
| v4_rep1 | False | 0.783 | logreg | 0.763 | 0.781 | 2 | 0.679 -> 0.679 -> 0.783 -> 0.783 | 0.001 | 0.564 | 0.500 | 1.000 | 1.000 | 0.000 |
| v4_rep2 | False | 0.713 | logreg | 0.765 | 0.739 | 2 3 | 0.679 -> 0.679 -> 0.719 -> 0.713 | 0.000 | 0.500 | 0.500 | 1.000 | 1.000 | 0.000 |

Co-evolved GNN minus each comparator, pooled held-out PR-AUC, over the three runs:

| comparator | mean_diff | min_diff | max_diff | runs_ci_above_0 | runs |
|---|---|---|---|---|---|
| gbm | 0.125 | 0.079 | 0.162 | 3 | 3 |
| gnn_fixed_matched | 0.039 | -0.048 | 0.104 | 1 | 3 |
| gnn_m3 | 0.066 | 0.034 | 0.104 | 2 | 3 |
| gnn_static_m3 | 0.005 | -0.025 | 0.041 | 0 | 3 |
| logreg | -0.017 | -0.052 | 0.020 | 0 | 3 |
| pnn | 0.565 | 0.545 | 0.590 | 3 | 3 |
| rules | 0.346 | 0.321 | 0.377 | 3 | 3 |

**Reading:** H2 not supported, stable across 3 co-evolution seeds.

## Addendum A2: why does bait still pay with no depth readers?

Scripted spoofer vs its no-bait control, 20 seeds per market, 2 h sessions (details: [spoof_mechanism/report.md](spoof_mechanism/report.md)). Effect in cents per share, 95% t interval.

| market | effect | cycles with bait hit | effect when hit | effect when not hit |
|---|---|---|---|---|
| calibrated | +0.312 [+0.237, +0.387] | 54% | -0.138 [-0.225, -0.051] | +0.842 [+0.738, +0.945] |
| depth_blind | +0.244 [+0.171, +0.317] | 52% | -0.255 [-0.359, -0.151] | +0.785 [+0.710, +0.861] |

Deception component (calibrated minus depth-blind): +0.068 [-0.034, +0.169] c/share.

**Reading:** deception: no measurable deception: removing depth readers does not measurably lower the effect; cushion: not as predicted: un-hit cycles also gain in the depth-blind market (unexplained channel).

## Addendum A3: does the bait need to reach the touch?

Same spoofer with bait further behind the touch, 12 seeds per market (details: [spoof_mechanism_offsets/report.md](spoof_mechanism_offsets/report.md)).

| bait offset (ticks) | calibrated | depth-blind | deception component |
|---|---|---|---|
| 3 | +0.123 [+0.036, +0.211] | +0.045 [-0.055, +0.145] | +0.079 [-0.046, +0.204] |
| 8 | +0.008 [-0.065, +0.082] | +0.001 [-0.002, +0.005] | +0.007 [-0.067, +0.080] |

**Reading:** touch channel: supported: with bait 8 ticks away the depth-blind effect is not distinguishable from 0; deception 3 ticks: no measurable deception at 3 ticks.

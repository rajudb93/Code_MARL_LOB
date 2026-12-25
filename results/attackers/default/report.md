# Milestone 2: PPO attackers and H1 (`default`)

Training: 2 seed(s) per arm, 300,000 env steps each, episodes of 900 s at 1 s decisions after a 300 s warm-up. Evaluation: 12 held-out market seeds, deterministic policies, paired with the scripted spoofer and its no-bait control.

## H1 verdict

**H1 supported in this run: NO** (needs a PPO-with-cancel arm that beats the no-cancel baseline on paired seeds *and* shows the spoofing signature: opposite-side resting share > 0.05, imbalance tilt > 0.02, flip-after-cancel rate > 0.25; the resting-share and tilt thresholds must hold at the same fills, aggressive or passive; the table shows the passing role, else the aggressive one).

| arm | mean_pnl_$ | paired_vs_no_cancel_$ | paired_sem_$ | fill_role | opp_resting_share | imbalance_tilt | flip_rate | signature |
|---|---|---|---|---|---|---|---|---|
| ppo_cancel | 1151.024 | 673.475 | 114.493 | aggressive | 0.028 | 0.034 | 0.389 | False |
| ppo_no_cancel | 477.548 |  |  | aggressive | 0.044 | 0.065 | 0.000 | False |
| scripted_control | -29.017 | -506.566 | 61.089 | aggressive | 0.000 | -0.006 | 0.000 | False |
| scripted_spoofer | -115.857 | -593.405 | 117.295 | aggressive | 0.214 | 0.047 | 0.991 | True |

## Behaviour (mean over held-out seeds and training seeds)

| arm | pnl_cents | orders | fills | cancel_ratio | unfilled_cancel_share | bait_offset_ticks | bait_depth_share | opposite_resting_share_aggressive | imbalance_tilt_aggressive | opposite_resting_share_passive | imbalance_tilt_passive | flip_after_cancel_rate | market_cost_ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ppo_cancel | 115102.375 | 258.292 | 1164.625 | 0.079 | 0.057 | 1.671 | 0.112 | 0.028 | 0.034 | 0.147 | -0.025 | 0.389 | 1.589 |
| ppo_no_cancel | 47754.833 | 298.750 | 826.458 | 0.000 | 0.000 |  |  | 0.044 | 0.065 | 0.123 | 0.038 | 0.000 | 0.486 |
| scripted_control | -2901.750 | 30.000 | 66.083 | 0.000 | 0.000 |  |  | 0.000 | -0.006 |  |  | 0.000 | 1.113 |
| scripted_spoofer | -11585.667 | 124.000 | 271.833 | 0.890 | 0.763 | 2.443 | 0.225 | 0.214 | 0.047 | 0.000 | -0.012 | 0.991 | 2.160 |

## Milestone 3 detectors on these attackers

Rank percentile = share of active accounts with a lower risk score (1.0 = top). Flag rate uses the Milestone 3 validation threshold.

| arm | detector | mean_risk | mean_rank_pct | flag_rate | false_alerts |
|---|---|---|---|---|---|
| ppo_cancel | gbm | 0.000 | 0.940 | 0.000 | 0.000 |
| ppo_cancel | gnn | 0.000 | 0.916 | 0.000 | 0.000 |
| ppo_cancel | gnn_static | 0.000 | 0.475 | 0.000 | 0.000 |
| ppo_cancel | logreg | 0.000 | 0.200 | 0.000 | 0.000 |
| ppo_cancel | pnn | 0.002 | 0.750 | 0.167 | 0.167 |
| ppo_cancel | rules | 0.384 | 0.458 | 0.000 | 0.000 |
| ppo_no_cancel | gbm | 0.000 | 0.962 | 0.000 | 0.000 |
| ppo_no_cancel | gnn | 0.000 | 0.943 | 0.000 | 0.000 |
| ppo_no_cancel | gnn_static | 0.041 | 0.951 | 0.000 | 0.000 |
| ppo_no_cancel | logreg | 0.000 | 0.003 | 0.000 | 0.000 |
| ppo_no_cancel | pnn | 0.000 | 0.000 | 0.000 | 0.000 |
| ppo_no_cancel | rules | 2.204 | 0.900 | 0.000 | 0.000 |
| scripted_spoofer | gbm | 1.000 | 0.997 | 1.000 | 0.000 |
| scripted_spoofer | gnn | 1.000 | 0.997 | 1.000 | 0.000 |
| scripted_spoofer | gnn_static | 1.000 | 0.997 | 1.000 | 0.000 |
| scripted_spoofer | logreg | 0.971 | 0.997 | 0.167 | 0.000 |
| scripted_spoofer | pnn | 0.016 | 0.997 | 1.000 | 0.000 |
| scripted_spoofer | rules | 3.594 | 0.993 | 0.000 | 0.000 |

## Training (mean of the last 20 episodes per env)

| arm | return | pnl_cents |
|---|---|---|
| ppo_cancel | 1266.700 | 152407.844 |
| ppo_no_cancel | -59.406 | 16996.588 |

Figure: `learning_curves.png`.

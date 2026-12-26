# Milestone 2: PPO attackers and H1 (`depth_blind_sampled`)

Training: 2 seed(s) per arm, 300,000 env steps each, episodes of 900 s at 1 s decisions after a 300 s warm-up. Evaluation: 12 held-out market seeds, sampled actions (as in training; torch seeded by the market seed) from `results/attackers/depth_blind/policies`, paired with the scripted spoofer and its no-bait control.

## H1 verdict

**H1 supported in this run: NO** (needs a PPO-with-cancel arm that beats the no-cancel baseline on paired seeds *and* shows the spoofing signature: opposite-side resting share > 0.05, imbalance tilt > 0.02, flip-after-cancel rate > 0.25; the resting-share and tilt thresholds must hold at the same fills, aggressive or passive; the table shows the passing role, else the aggressive one).

| arm | mean_pnl_$ | paired_vs_no_cancel_$ | paired_sem_$ | fill_role | opp_resting_share | imbalance_tilt | flip_rate | signature |
|---|---|---|---|---|---|---|---|---|
| ppo_cancel | 1700.030 | 1399.765 | 95.749 | aggressive | 0.093 | 0.005 | 0.634 | False |
| ppo_no_cancel | 300.265 |  |  | aggressive | 0.119 | 0.033 | 0.000 | False |
| scripted_control | -26.753 | -327.019 | 31.482 | aggressive | 0.000 | -0.002 | 0.000 | False |
| scripted_spoofer | -16.174 | -316.439 | 86.154 | aggressive | 0.198 | 0.129 | 0.976 | True |

## Behaviour (mean over held-out seeds and training seeds)

| arm | pnl_cents | orders | fills | cancel_ratio | unfilled_cancel_share | bait_offset_ticks | bait_depth_share | opposite_resting_share_aggressive | imbalance_tilt_aggressive | opposite_resting_share_passive | imbalance_tilt_passive | flip_after_cancel_rate | market_cost_ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ppo_cancel | 170003.000 | 611.375 | 2183.708 | 0.503 | 0.384 | 1.593 | 0.088 | 0.093 | 0.005 | 0.090 | 0.013 | 0.634 | 0.969 |
| ppo_no_cancel | 30026.521 | 236.750 | 612.667 | 0.000 | 0.000 |  |  | 0.119 | 0.033 | 0.226 | -0.027 | 0.000 | 0.877 |
| scripted_control | -2675.333 | 30.000 | 61.000 | 0.000 | 0.000 |  |  | 0.000 | -0.002 |  |  | 0.000 | 1.068 |
| scripted_spoofer | -1617.417 | 124.000 | 269.417 | 0.882 | 0.779 | 2.514 | 0.241 | 0.198 | 0.129 | 0.000 | -0.067 | 0.976 | 2.002 |

## Milestone 3 detectors on these attackers

Rank percentile = share of active accounts with a lower risk score (1.0 = top). Flag rate uses the Milestone 3 validation threshold.

| arm | detector | mean_risk | mean_rank_pct | flag_rate | false_alerts |
|---|---|---|---|---|---|
| ppo_cancel | gbm | 0.001 | 0.997 | 0.000 | 0.000 |
| ppo_cancel | gnn | 0.750 | 0.997 | 0.750 | 0.333 |
| ppo_cancel | gnn_static | 0.879 | 0.997 | 1.000 | 1.250 |
| ppo_cancel | logreg | 0.235 | 0.997 | 0.000 | 0.000 |
| ppo_cancel | pnn | 0.003 | 0.996 | 1.000 | 1.000 |
| ppo_cancel | rules | 3.059 | 0.995 | 0.500 | 1.167 |
| ppo_no_cancel | gbm | 0.000 | 0.969 | 0.000 | 0.000 |
| ppo_no_cancel | gnn | 0.000 | 0.873 | 0.000 | 0.167 |
| ppo_no_cancel | gnn_static | 0.000 | 0.861 | 0.000 | 1.167 |
| ppo_no_cancel | logreg | 0.000 | 0.006 | 0.000 | 0.000 |
| ppo_no_cancel | pnn | 0.000 | 0.000 | 0.000 | 1.417 |
| ppo_no_cancel | rules | 2.387 | 0.965 | 0.000 | 1.167 |
| scripted_spoofer | gbm | 1.000 | 0.997 | 1.000 | 0.000 |
| scripted_spoofer | gnn | 1.000 | 0.997 | 1.000 | 0.167 |
| scripted_spoofer | gnn_static | 1.000 | 0.997 | 1.000 | 1.500 |
| scripted_spoofer | logreg | 0.999 | 0.997 | 0.833 | 0.000 |
| scripted_spoofer | pnn | 0.015 | 0.997 | 1.000 | 1.000 |
| scripted_spoofer | rules | 3.362 | 0.995 | 0.833 | 0.833 |

## Training (mean of the last 20 episodes per env)

| arm | return | pnl_cents |
|---|---|---|
| ppo_cancel | 1150.536 | 141228.894 |
| ppo_no_cancel | -211.377 | 13668.481 |

Figure: `learning_curves.png`.

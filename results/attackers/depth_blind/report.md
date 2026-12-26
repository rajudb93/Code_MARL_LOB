# Milestone 2: PPO attackers and H1 (`depth_blind`)

Training: 2 seed(s) per arm, 300,000 env steps each, episodes of 900 s at 1 s decisions after a 300 s warm-up. Evaluation: 12 held-out market seeds, deterministic policies, paired with the scripted spoofer and its no-bait control.

## H1 verdict

**H1 supported in this run: YES** (needs a PPO-with-cancel arm that beats the no-cancel baseline on paired seeds *and* shows the spoofing signature: opposite-side resting share > 0.05, imbalance tilt > 0.02, flip-after-cancel rate > 0.25; the resting-share and tilt thresholds must hold at the same fills, aggressive or passive; the table shows the passing role, else the aggressive one).

| arm | mean_pnl_$ | paired_vs_no_cancel_$ | paired_sem_$ | fill_role | opp_resting_share | imbalance_tilt | flip_rate | signature |
|---|---|---|---|---|---|---|---|---|
| ppo_cancel | 985.320 | 730.433 | 64.243 | aggressive | 0.064 | 0.183 | 0.390 | True |
| ppo_no_cancel | 254.887 |  |  | aggressive | 0.035 | -0.032 | 0.000 | False |
| scripted_control | -26.753 | -281.640 | 41.230 | aggressive | 0.000 | -0.002 | 0.000 | False |
| scripted_spoofer | -16.174 | -271.061 | 86.571 | aggressive | 0.198 | 0.129 | 0.976 | True |

## Behaviour (mean over held-out seeds and training seeds)

| arm | pnl_cents | orders | fills | cancel_ratio | unfilled_cancel_share | bait_offset_ticks | bait_depth_share | opposite_resting_share_aggressive | imbalance_tilt_aggressive | opposite_resting_share_passive | imbalance_tilt_passive | flip_after_cancel_rate | market_cost_ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ppo_cancel | 98531.958 | 238.917 | 1016.833 | 0.063 | 0.045 | 1.544 | 0.088 | 0.064 | 0.183 | 0.169 | -0.033 | 0.390 | 1.053 |
| ppo_no_cancel | 25488.667 | 125.250 | 409.292 | 0.000 | 0.000 |  |  | 0.035 | -0.032 | 0.100 | -0.042 | 0.000 | 0.687 |
| scripted_control | -2675.333 | 30.000 | 61.000 | 0.000 | 0.000 |  |  | 0.000 | -0.002 |  |  | 0.000 | 1.068 |
| scripted_spoofer | -1617.417 | 124.000 | 269.417 | 0.882 | 0.779 | 2.514 | 0.241 | 0.198 | 0.129 | 0.000 | -0.067 | 0.976 | 2.002 |

## Milestone 3 detectors on these attackers

Rank percentile = share of active accounts with a lower risk score (1.0 = top). Flag rate uses the Milestone 3 validation threshold.

| arm | detector | mean_risk | mean_rank_pct | flag_rate | false_alerts |
|---|---|---|---|---|---|
| ppo_cancel | gbm | 0.000 | 0.977 | 0.000 | 0.000 |
| ppo_cancel | gnn | 0.000 | 0.561 | 0.000 | 0.167 |
| ppo_cancel | gnn_static | 0.000 | 0.669 | 0.000 | 1.333 |
| ppo_cancel | logreg | 0.000 | 0.381 | 0.000 | 0.000 |
| ppo_cancel | pnn | 0.002 | 0.858 | 0.250 | 1.667 |
| ppo_cancel | rules | 0.467 | 0.452 | 0.000 | 1.167 |
| ppo_no_cancel | gbm | 0.000 | 0.966 | 0.000 | 0.000 |
| ppo_no_cancel | gnn | 0.000 | 0.888 | 0.000 | 0.167 |
| ppo_no_cancel | gnn_static | 0.000 | 0.751 | 0.000 | 1.000 |
| ppo_no_cancel | logreg | 0.000 | 0.007 | 0.000 | 0.000 |
| ppo_no_cancel | pnn | 0.000 | 0.000 | 0.000 | 1.417 |
| ppo_no_cancel | rules | 2.204 | 0.910 | 0.000 | 0.833 |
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

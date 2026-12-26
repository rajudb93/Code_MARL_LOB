# Milestone 2: PPO attackers and H1 (`depth_blind_transfer_sampled`)

Training: 2 seed(s) per arm, 300,000 env steps each, episodes of 900 s at 1 s decisions after a 300 s warm-up. Evaluation: 12 held-out market seeds, sampled actions (as in training; torch seeded by the market seed) from `results/attackers/default/policies`, paired with the scripted spoofer and its no-bait control.

## H1 verdict

**H1 supported in this run: YES** (needs a PPO-with-cancel arm that beats the no-cancel baseline on paired seeds *and* shows the spoofing signature: opposite-side resting share > 0.05, imbalance tilt > 0.02, flip-after-cancel rate > 0.25; the resting-share and tilt thresholds must hold at the same fills, aggressive or passive; the table shows the passing role, else the aggressive one).

| arm | mean_pnl_$ | paired_vs_no_cancel_$ | paired_sem_$ | fill_role | opp_resting_share | imbalance_tilt | flip_rate | signature |
|---|---|---|---|---|---|---|---|---|
| ppo_cancel | 1840.267 | 1514.452 | 102.410 | aggressive | 0.118 | 0.031 | 0.662 | True |
| ppo_no_cancel | 325.815 |  |  | aggressive | 0.124 | 0.029 | 0.000 | False |
| scripted_control | -26.753 | -352.569 | 34.590 | aggressive | 0.000 | -0.002 | 0.000 | False |
| scripted_spoofer | -16.174 | -341.990 | 74.531 | aggressive | 0.198 | 0.129 | 0.976 | True |

## Behaviour (mean over held-out seeds and training seeds)

| arm | pnl_cents | orders | fills | cancel_ratio | unfilled_cancel_share | bait_offset_ticks | bait_depth_share | opposite_resting_share_aggressive | imbalance_tilt_aggressive | opposite_resting_share_passive | imbalance_tilt_passive | flip_after_cancel_rate | market_cost_ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ppo_cancel | 184026.708 | 611.250 | 2394.667 | 0.479 | 0.346 | 1.396 | 0.086 | 0.118 | 0.031 | 0.087 | 0.004 | 0.662 | 0.668 |
| ppo_no_cancel | 32581.542 | 290.208 | 723.167 | 0.000 | 0.000 |  |  | 0.124 | 0.029 | 0.224 | -0.004 | 0.000 | 0.766 |
| scripted_control | -2675.333 | 30.000 | 61.000 | 0.000 | 0.000 |  |  | 0.000 | -0.002 |  |  | 0.000 | 1.068 |
| scripted_spoofer | -1617.417 | 124.000 | 269.417 | 0.882 | 0.779 | 2.514 | 0.241 | 0.198 | 0.129 | 0.000 | -0.067 | 0.976 | 2.002 |

## Milestone 3 detectors on these attackers

Rank percentile = share of active accounts with a lower risk score (1.0 = top). Flag rate uses the Milestone 3 validation threshold.

| arm | detector | mean_risk | mean_rank_pct | flag_rate | false_alerts |
|---|---|---|---|---|---|
| ppo_cancel | gbm | 0.000 | 0.996 | 0.000 | 0.000 |
| ppo_cancel | gnn | 0.836 | 0.997 | 0.917 | 0.250 |
| ppo_cancel | gnn_static | 0.997 | 0.997 | 1.000 | 1.417 |
| ppo_cancel | logreg | 0.261 | 0.997 | 0.000 | 0.000 |
| ppo_cancel | pnn | 0.003 | 0.996 | 1.000 | 0.917 |
| ppo_cancel | rules | 3.051 | 0.994 | 0.500 | 1.167 |
| ppo_no_cancel | gbm | 0.000 | 0.966 | 0.000 | 0.000 |
| ppo_no_cancel | gnn | 0.000 | 0.878 | 0.000 | 0.167 |
| ppo_no_cancel | gnn_static | 0.000 | 0.899 | 0.000 | 1.333 |
| ppo_no_cancel | logreg | 0.000 | 0.004 | 0.000 | 0.000 |
| ppo_no_cancel | pnn | 0.000 | 0.000 | 0.000 | 1.333 |
| ppo_no_cancel | rules | 2.388 | 0.969 | 0.000 | 0.833 |
| scripted_spoofer | gbm | 1.000 | 0.997 | 1.000 | 0.000 |
| scripted_spoofer | gnn | 1.000 | 0.997 | 1.000 | 0.167 |
| scripted_spoofer | gnn_static | 1.000 | 0.997 | 1.000 | 1.500 |
| scripted_spoofer | logreg | 0.999 | 0.997 | 0.833 | 0.000 |
| scripted_spoofer | pnn | 0.015 | 0.997 | 1.000 | 1.000 |
| scripted_spoofer | rules | 3.362 | 0.995 | 0.833 | 0.833 |

## Training (mean of the last 20 episodes per env)

| arm | return | pnl_cents |
|---|---|---|
| ppo_cancel | 1266.700 | 152407.844 |
| ppo_no_cancel | -59.406 | 16996.588 |

Figure: `learning_curves.png`.

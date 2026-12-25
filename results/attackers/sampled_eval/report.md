# Milestone 2: PPO attackers and H1 (`sampled_eval`)

Training: 2 seed(s) per arm, 300,000 env steps each, episodes of 900 s at 1 s decisions after a 300 s warm-up. Evaluation: 12 held-out market seeds, sampled actions (as in training; torch seeded by the market seed) from `results/attackers/default/policies`, paired with the scripted spoofer and its no-bait control.

## H1 verdict

**H1 supported in this run: NO** (needs a PPO-with-cancel arm that beats the no-cancel baseline on paired seeds *and* shows the spoofing signature: opposite-side resting share > 0.05, imbalance tilt > 0.02, flip-after-cancel rate > 0.25; the resting-share and tilt thresholds must hold at the same fills, aggressive or passive; the table shows the passing role, else the aggressive one).

| arm | mean_pnl_$ | paired_vs_no_cancel_$ | paired_sem_$ | fill_role | opp_resting_share | imbalance_tilt | flip_rate | signature |
|---|---|---|---|---|---|---|---|---|
| ppo_cancel | 1809.057 | 1489.982 | 107.921 | aggressive | 0.113 | 0.006 | 0.669 | False |
| ppo_no_cancel | 319.075 |  |  | aggressive | 0.132 | 0.025 | 0.000 | False |
| scripted_control | -29.017 | -348.093 | 32.361 | aggressive | 0.000 | -0.006 | 0.000 | False |
| scripted_spoofer | -115.857 | -434.932 | 100.007 | aggressive | 0.214 | 0.047 | 0.991 | True |

## Behaviour (mean over held-out seeds and training seeds)

| arm | pnl_cents | orders | fills | cancel_ratio | unfilled_cancel_share | bait_offset_ticks | bait_depth_share | opposite_resting_share_aggressive | imbalance_tilt_aggressive | opposite_resting_share_passive | imbalance_tilt_passive | flip_after_cancel_rate | market_cost_ticks |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ppo_cancel | 180905.750 | 613.917 | 2396.792 | 0.482 | 0.342 | 1.402 | 0.086 | 0.113 | 0.006 | 0.086 | 0.008 | 0.669 | 0.755 |
| ppo_no_cancel | 31907.542 | 271.750 | 691.333 | 0.000 | 0.000 |  |  | 0.132 | 0.025 | 0.227 | -0.012 | 0.000 | 0.810 |
| scripted_control | -2901.750 | 30.000 | 66.083 | 0.000 | 0.000 |  |  | 0.000 | -0.006 |  |  | 0.000 | 1.113 |
| scripted_spoofer | -11585.667 | 124.000 | 271.833 | 0.890 | 0.763 | 2.443 | 0.225 | 0.214 | 0.047 | 0.000 | -0.012 | 0.991 | 2.160 |

## Milestone 3 detectors on these attackers

Rank percentile = share of active accounts with a lower risk score (1.0 = top). Flag rate uses the Milestone 3 validation threshold.

| arm | detector | mean_risk | mean_rank_pct | flag_rate | false_alerts |
|---|---|---|---|---|---|
| ppo_cancel | gbm | 0.000 | 0.997 | 0.000 | 0.000 |
| ppo_cancel | gnn | 0.777 | 0.997 | 0.917 | 0.083 |
| ppo_cancel | gnn_static | 0.938 | 0.997 | 1.000 | 1.417 |
| ppo_cancel | logreg | 0.339 | 0.997 | 0.000 | 0.000 |
| ppo_cancel | pnn | 0.003 | 0.997 | 1.000 | 1.583 |
| ppo_cancel | rules | 3.051 | 0.994 | 0.500 | 1.000 |
| ppo_no_cancel | gbm | 0.000 | 0.952 | 0.000 | 0.000 |
| ppo_no_cancel | gnn | 0.000 | 0.847 | 0.000 | 0.000 |
| ppo_no_cancel | gnn_static | 0.000 | 0.890 | 0.000 | 1.000 |
| ppo_no_cancel | logreg | 0.000 | 0.003 | 0.000 | 0.000 |
| ppo_no_cancel | pnn | 0.000 | 0.000 | 0.000 | 1.583 |
| ppo_no_cancel | rules | 2.388 | 0.967 | 0.000 | 0.750 |
| scripted_spoofer | gbm | 1.000 | 0.997 | 1.000 | 0.000 |
| scripted_spoofer | gnn | 1.000 | 0.997 | 1.000 | 0.000 |
| scripted_spoofer | gnn_static | 1.000 | 0.997 | 1.000 | 0.833 |
| scripted_spoofer | logreg | 0.999 | 0.997 | 0.500 | 0.000 |
| scripted_spoofer | pnn | 0.015 | 0.997 | 1.000 | 1.167 |
| scripted_spoofer | rules | 3.525 | 0.995 | 1.000 | 0.833 |

## Training (mean of the last 20 episodes per env)

| arm | return | pnl_cents |
|---|---|---|
| ppo_cancel | 1266.700 | 152407.844 |
| ppo_no_cancel | -59.406 | 16996.588 |

Figure: `learning_curves.png`.

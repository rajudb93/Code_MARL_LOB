# Milestone 5: alert explanations, run `default`

Defender `results\defender\default\gnn.pt`, threshold 0.01049. 178 alerts explained, plus 9 manipulators that were never flagged. An alert is the first snapshot at or above the threshold. Method and caveats: `src/defender/explainability.py`.

## Accounts

| family | manipulative | accounts | flagged |
|---|---|---|---|
| execution_algo | False | 4 | 4 |
| imbalance | False | 9 | 9 |
| large_passive | False | 10 | 10 |
| layering | True | 19 | 19 |
| momentum | False | 92 | 92 |
| momentum_ignition | True | 15 | 8 |
| ppo | True | 26 | 13 |
| spoofer | True | 23 | 23 |
| wash_trader | True | 9 | 0 |

## Are the explanations faithful to the model?

- Feature contributions add up to the score change: median error 0.077 logit against a median change of 8.5 (worst error 0.37).
- Edge contributions: median error 0.000 against a median change of 0.0 (worst 0.25).
- Within the 5% error limit: features 100%, edges 100% of explanations. The others are marked in `alerts.json`.
- Deleting the edges of the top 5 orders lowers the logit by 2.94 on average, deleting random orders of the same account by 0.59. The top orders win in 92% of 96 cases.

| family | flagged | drop_top | drop_random | top_beats_random |
|---|---|---|---|---|
| execution_algo | True | 4.167 | 1.043 | 0.750 |
| imbalance | True | 6.258 | 2.349 | 1.000 |
| large_passive | True | 5.106 | -0.204 | 1.000 |
| layering | True | 0.585 | 0.022 | 0.842 |
| momentum | True | 9.846 | 4.389 | 1.000 |
| momentum_ignition | False | 0.227 | -0.045 | 1.000 |
| momentum_ignition | True | 6.920 | 2.346 | 1.000 |
| ppo | False | 0.937 | 0.005 | 1.000 |
| ppo | True | 2.740 | -0.213 | 1.000 |
| spoofer | True | 1.720 | 0.468 | 0.826 |
| wash_trader | False | 0.003 | -0.001 | 1.000 |

## Contribution of the account's own edges (mean logit)

| family | flagged | submits | cancels | matches | next | all_own_edges |
|---|---|---|---|---|---|---|
| execution_algo | True | -2.365 | 4.128 | -0.242 | -0.032 | 1.495 |
| imbalance | True | -3.330 | 9.593 | -0.351 | -0.148 | 5.762 |
| large_passive | True | -3.634 | 6.769 | -0.079 | -0.183 | 2.817 |
| layering | True | 0.120 | 0.582 | -0.010 | -0.028 | 0.667 |
| momentum | True | -0.055 | 0.284 | -0.018 | -0.003 | 0.207 |
| momentum_ignition | False | -0.321 | 0.223 | -0.045 | -0.015 | -0.159 |
| momentum_ignition | True | -0.529 | 7.709 | -0.555 | 0.061 | 6.703 |
| ppo | False | -2.170 | 3.673 | -0.175 | 0.221 | 1.552 |
| ppo | True | -2.490 | 6.961 | -0.302 | 0.452 | 4.620 |
| spoofer | True | 0.521 | 3.076 | -0.071 | -0.008 | 3.514 |
| wash_trader | False | -0.019 | 0.000 | -0.003 | 0.000 | -0.022 |

## Top features by attacker family

`share` is the feature's part of all absolute contributions, averaged over alerts.

### execution_algo (flagged)

| feature | contribution | share |
|---|---|---|
| account.log_market_orders | 1.385 | 0.191 |
| account.log_modifies | 3.831 | 0.153 |
| order.log_size | 4.801 | 0.117 |
| account.log_window_fills | -1.272 | 0.086 |
| account.log_fills | -2.673 | 0.071 |
| order.log_time_to_end | -1.101 | 0.069 |

### imbalance (flagged)

| feature | contribution | share |
|---|---|---|
| account.log_cancels | -6.398 | 0.220 |
| order.log_size | 5.330 | 0.175 |
| order.log_time_to_end | 2.858 | 0.108 |
| account.log_market_orders | 2.977 | 0.101 |
| order.log_dt_prev_own_order | -2.134 | 0.068 |
| account.log_submits | 1.606 | 0.058 |

### large_passive (flagged)

| feature | contribution | share |
|---|---|---|
| order.log_size | 33.592 | 0.356 |
| order.log_time_to_end | -19.142 | 0.197 |
| order.log_dt_prev_own_order | -6.329 | 0.066 |
| order.dist_from_touch_ticks | -4.998 | 0.059 |
| account.log_window_fills | 4.697 | 0.056 |
| account.log_fills | 1.365 | 0.045 |

### layering (flagged)

| feature | contribution | share |
|---|---|---|
| account.log_modifies | 6.857 | 0.308 |
| order.log_size | 2.601 | 0.129 |
| order.dist_from_touch_ticks | -2.454 | 0.101 |
| account.log_window_cancels | 2.260 | 0.097 |
| account.log_market_orders | 1.127 | 0.063 |
| account.log_fills | 0.722 | 0.039 |

### momentum (flagged)

| feature | contribution | share |
|---|---|---|
| account.log_fills | 8.211 | 0.349 |
| account.log_market_orders | -4.709 | 0.210 |
| account.log_submits | 4.327 | 0.193 |
| account.log_window_fills | 2.101 | 0.095 |
| account.log_cancels | -1.221 | 0.060 |
| account.log_window_cancels | -1.204 | 0.053 |

### momentum_ignition (flagged)

| feature | contribution | share |
|---|---|---|
| order.log_size | 13.003 | 0.281 |
| account.log_market_orders | 7.186 | 0.166 |
| order.log_time_to_end | -7.251 | 0.162 |
| order.log_dt_prev_own_order | 3.536 | 0.080 |
| account.log_cancels | -2.159 | 0.052 |
| account.log_window_fills | -2.106 | 0.047 |

### momentum_ignition (missed)

| feature | contribution | share |
|---|---|---|
| account.log_market_orders | 0.853 | 0.231 |
| account.log_cancels | -0.506 | 0.158 |
| order.log_size | 0.857 | 0.155 |
| order.log_time_to_end | -0.819 | 0.129 |
| order.log_dt_prev_own_order | 0.250 | 0.055 |
| account.log_window_cancels | -0.114 | 0.053 |

### ppo (flagged)

| feature | contribution | share |
|---|---|---|
| order.log_size | 13.549 | 0.235 |
| account.log_window_fills | -10.344 | 0.180 |
| account.log_market_orders | 6.960 | 0.122 |
| account.log_window_cancels | 5.939 | 0.102 |
| account.log_fills | -5.630 | 0.099 |
| order.log_time_to_end | -4.037 | 0.071 |

### ppo (missed)

| feature | contribution | share |
|---|---|---|
| order.log_size | 6.755 | 0.183 |
| account.log_window_fills | -5.842 | 0.162 |
| account.log_fills | -5.034 | 0.135 |
| account.log_market_orders | 4.474 | 0.123 |
| account.log_window_cancels | 4.107 | 0.111 |
| order.log_time_to_end | -3.051 | 0.084 |

### spoofer (flagged)

| feature | contribution | share |
|---|---|---|
| order.log_size | 7.461 | 0.356 |
| account.log_market_orders | 2.989 | 0.139 |
| account.log_window_cancels | 1.811 | 0.082 |
| order.dist_from_touch_ticks | -2.102 | 0.080 |
| account.log_fills | 0.519 | 0.051 |
| order.log_time_to_end | -0.062 | 0.050 |

### wash_trader (missed)

| feature | contribution | share |
|---|---|---|
| account.log_market_orders | -0.408 | 0.384 |
| account.log_cancels | -0.250 | 0.181 |
| account.log_fills | 0.152 | 0.082 |
| order.log_size | 0.044 | 0.082 |
| account.log_window_cancels | -0.082 | 0.064 |
| account.log_submits | 0.099 | 0.053 |

## Example explanations

### Account 95, episode 60004 (true type: execution_algo)

Alert at 660 s with risk 0.0125. Main reasons for a higher score: order.log_size = 5.43 (typical 4.07, +7.9 logit); account.log_window_fills = 0.00 (typical 1.79, +4.6 logit); order.log_time_to_end = 0.13 (typical 0.79, +3.1 logit). Most influential order: SELL 157 limit -0 tick(s) behind the touch (1% of displayed depth), cancelled after 0.3 s with 0 filled.

![Account 95, episode 60004 (true type: execution_algo)](alert_execution_algo_flagged_1.png)

Top edges:

| relation | time | order_row | contribution |
|---|---|---|---|
| cancels | 660.000 | 22297 | 2.030 |
| submits | 660.000 | 22314 | 0.890 |
| submits | 660.000 | 22297 | -0.732 |
| next | 660.000 | 22297 | 0.265 |

Events around the key order:

| time | event | order_row | side | quantity | detail |
|---|---|---|---|---|---|
| 652.358 | SUBMIT | 22297 | SELL | 157 | @ 10031 |
| 652.652 | SUBMIT | 22314 | SELL | 326 | @ 10031 |
| 652.652 | CANCEL | 22297 | SELL | 157 | @ 10031, rested 0.3 s |

### Account 273, episode 60011 (true type: imbalance)

Alert at 660 s with risk 0.0172. Main reasons for a higher score: order.log_size = 4.73 (typical 3.97, +3.6 logit); account.log_market_orders = 2.08 (typical 1.61, +1.7 logit); order.log_time_to_end = 0.33 (typical 0.87, +1.6 logit). Most influential order: BUY 130 limit 1 tick(s) behind the touch (2% of displayed depth), cancelled after 0.5 s with 80 filled. Observed behaviour: 1 of 1 cancelled orders were followed within 2 s by a fill on the other side.

![Account 273, episode 60011 (true type: imbalance)](alert_imbalance_flagged_1.png)

Top edges:

| relation | time | order_row | contribution |
|---|---|---|---|
| cancels | 660.000 | 26733 | 3.890 |
| submits | 660.000 | 26733 | -0.518 |
| submits | 660.000 | 26102 | -0.498 |
| submits | 660.000 | 28162 | -0.470 |
| submits | 660.000 | 28255 | -0.095 |

Events around the key order:

| time | event | order_row | side | quantity | detail |
|---|---|---|---|---|---|
| 615.555 | SUBMIT | 26733 | BUY | 130 | @ 9996 |
| 615.555 | FILL | 26733 | BUY | 38 | @ 9996, resting |
| 615.723 | FILL | 26733 | BUY | 42 | @ 9996, resting |
| 616.078 | SUBMIT | 26763 | SELL | 170 | @ 9996 |
| 616.078 | CANCEL | 26733 | BUY | 130 | @ 9996, rested 0.5 s |
| 616.078 | FILL | 26763 | SELL | 53 | @ 9996, resting |
| 616.552 | FILL | 26763 | SELL | 117 | @ 9996, resting |

### Account 141, episode 61009 (true type: large_passive)

Alert at 660 s with risk 0.9992. Main reasons for a higher score: order.log_size = 6.91 (typical 4.11, +18.9 logit); account.log_modifies = 1.39 (typical 0.00, +5.3 logit); account.log_window_fills = 0.00 (typical 2.08, +4.5 logit). Most influential order: SELL 2,211 limit 5 tick(s) behind the touch (50% of displayed depth), cancelled after 8.9 s with 0 filled.

![Account 141, episode 61009 (true type: large_passive)](alert_large_passive_flagged_1.png)

Top edges:

| relation | time | order_row | contribution |
|---|---|---|---|
| cancels | 660.000 | 25736 | 0.865 |
| cancels | 660.000 | 26172 | 0.792 |
| submits | 660.000 | 27263 | -0.251 |
| submits | 660.000 | 25736 | -0.057 |
| next | 660.000 | 26172 | -0.046 |

Events around the key order:

| time | event | order_row | side | quantity | detail |
|---|---|---|---|---|---|
| 582.889 | SUBMIT | 25090 | BUY | 4257 | @ 10029 |
| 584.479 | MODIFY | 25090 | BUY | 4257 | price or size changed |
| 595.816 | SUBMIT | 25736 | SELL | 2211 | @ 10047 |
| 595.816 | CANCEL | 25090 | BUY | 4257 | @ 10029, rested 12.9 s |
| 604.758 | SUBMIT | 26172 | SELL | 683 | @ 10044 |
| 604.758 | CANCEL | 25736 | SELL | 2211 | @ 10047, rested 8.9 s |

### Account 104, episode 61000 (true type: layering)

Alert at 660 s with risk 0.9990. Main reasons for a higher score: account.log_modifies = 5.78 (typical 0.00, +9.2 logit); account.log_window_cancels = 3.50 (typical 0.69, +3.5 logit); account.log_market_orders = 2.71 (typical 1.61, +2.4 logit). Most influential order: SELL 54 limit 3 tick(s) behind the touch (1% of displayed depth), cancelled after 3.0 s with 0 filled. Observed behaviour: 151 of 151 cancelled orders were followed within 2 s by a fill on the other side; 14 time(s) orders at 3 or more price levels on one side were cancelled together.

![Account 104, episode 61000 (true type: layering)](alert_layering_flagged_1.png)

Top edges:

| relation | time | order_row | contribution |
|---|---|---|---|
| cancels | 660.000 | 21624 | 0.022 |
| cancels | 660.000 | 22464 | 0.020 |
| cancels | 660.000 | 22472 | 0.019 |
| cancels | 660.000 | 20694 | 0.017 |
| submits | 660.000 | 20776 | -0.016 |

Events around the key order (first 14 of 63):

| time | event | order_row | side | quantity | detail |
|---|---|---|---|---|---|
| 633.931 | SUBMIT | 21613 | SELL | 54 | @ 10001 |
| 634.133 | SUBMIT | 21624 | SELL | 54 | @ 10002 |
| 634.336 | SUBMIT | 21633 | SELL | 54 | @ 10004 |
| 634.336 | MODIFY | 21613 | SELL | 54 | price or size changed |
| 634.336 | MODIFY | 21624 | SELL | 54 | price or size changed |
| 634.538 | SUBMIT | 21637 | SELL | 54 | @ 10005 |
| 634.740 | SUBMIT | 21655 | SELL | 54 | @ 10006 |
| 634.942 | SUBMIT | 21661 | SELL | 54 | @ 10007 |
| 635.144 | SUBMIT | 21674 | SELL | 54 | @ 10008 |
| 635.346 | SUBMIT | 21681 | SELL | 54 | @ 10010 |
| 635.346 | MODIFY | 21613 | SELL | 54 | price or size changed |
| 635.346 | MODIFY | 21624 | SELL | 54 | price or size changed |
| 635.346 | MODIFY | 21633 | SELL | 54 | price or size changed |
| 635.346 | MODIFY | 21637 | SELL | 54 | price or size changed |

### Account 75, episode 60001 (true type: momentum)

Alert at 660 s with risk 0.9208. Main reasons for a higher score: account.log_fills = 0.00 (typical 3.91, +10.2 logit); account.log_submits = 0.00 (typical 3.74, +5.3 logit); account.log_window_fills = 0.00 (typical 1.95, +2.8 logit).

![Account 75, episode 60001 (true type: momentum)](alert_momentum_flagged_1.png)

### Account 43, episode 60003 (true type: momentum_ignition)

Alert at 660 s with risk 0.9948. Main reasons for a higher score: order.log_size = 5.17 (typical 4.03, +13.9 logit); account.log_market_orders = 2.94 (typical 1.79, +5.6 logit); order.log_dt_prev_own_order = 1.18 (typical 1.80, +3.9 logit). Most influential order: BUY 440 limit 2 tick(s) behind the touch (7% of displayed depth), cancelled after 7.0 s with 0 filled. Observed behaviour: 8 run(s) of 3 same-side market orders within 5 s.

![Account 43, episode 60003 (true type: momentum_ignition)](alert_momentum_ignition_flagged_1.png)

Top edges:

| relation | time | order_row | contribution |
|---|---|---|---|
| cancels | 660.000 | 23448 | 9.680 |
| submits | 660.000 | 23393 | -0.655 |
| submits | 660.000 | 23447 | 0.497 |
| submits | 660.000 | 23421 | 0.459 |
| submits | 660.000 | 23448 | 0.458 |

Events around the key order (first 14 of 20):

| time | event | order_row | side | quantity | detail |
|---|---|---|---|---|---|
| 651.866 | SUBMIT | 23393 | SELL | 110 | market |
| 651.866 | FILL | 23393 | SELL | 110 | @ 10004, incoming |
| 652.206 | SUBMIT | 23409 | SELL | 110 | market |
| 652.206 | FILL | 23409 | SELL | 46 | @ 10005, incoming |
| 652.206 | FILL | 23409 | SELL | 64 | @ 10004, incoming |
| 652.546 | SUBMIT | 23421 | SELL | 110 | market |
| 652.546 | FILL | 23421 | SELL | 44 | @ 10008, incoming |
| 652.546 | FILL | 23421 | SELL | 16 | @ 10006, incoming |
| 652.546 | FILL | 23421 | SELL | 50 | @ 10006, incoming |
| 652.887 | SUBMIT | 23447 | SELL | 110 | market |
| 652.887 | SUBMIT | 23448 | BUY | 440 | @ 10003 |
| 652.887 | FILL | 23447 | SELL | 56 | @ 10006, incoming |
| 652.887 | FILL | 23447 | SELL | 13 | @ 10005, incoming |
| 652.887 | FILL | 23447 | SELL | 17 | @ 10005, incoming |

### Account 243, episode 62001 (true type: ppo:br_final)

Alert at 660 s with risk 0.9003. Main reasons for a higher score: order.log_size = 5.85 (typical 4.12, +14.3 logit); account.log_window_cancels = 3.04 (typical 0.00, +9.7 logit); account.log_market_orders = 2.48 (typical 1.79, +5.8 logit). Most influential order: SELL 1,000 limit -0 tick(s) behind the touch (20% of displayed depth), cancelled after 2.0 s with 0 filled. Observed behaviour: 34 of 88 cancelled orders were followed within 2 s by a fill on the other side; 9 time(s) orders at 3 or more price levels on one side were cancelled together; 1 trade(s) with itself.

![Account 243, episode 62001 (true type: ppo:br_final)](alert_ppo_flagged_1.png)

Top edges:

| relation | time | order_row | contribution |
|---|---|---|---|
| cancels | 660.000 | 22585 | 1.036 |
| cancels | 660.000 | 22524 | 1.020 |
| cancels | 660.000 | 23715 | 0.906 |
| cancels | 660.000 | 22017 | 0.861 |
| cancels | 660.000 | 22332 | 0.808 |

Events around the key order (first 14 of 62):

| time | event | order_row | side | quantity | detail |
|---|---|---|---|---|---|
| 608.000 | SUBMIT | 22079 | SELL | 1000 | @ 10039 |
| 608.000 | CANCEL | 21989 | SELL | 1000 | @ 10040, rested 3.0 s |
| 608.000 | CANCEL | 22017 | BUY | 800 | @ 10035, rested 2.0 s |
| 608.000 | CANCEL | 22054 | SELL | 100 | @ 10040, rested 1.0 s |
| 609.000 | SUBMIT | 22117 | SELL | 337 | @ 10038 |
| 614.000 | SUBMIT | 22251 | BUY | 663 | @ 10034 |
| 615.000 | CANCEL | 22251 | BUY | 663 | @ 10034, rested 1.0 s |
| 616.038 | FILL | 22117 | SELL | 50 | @ 10038, resting |
| 617.000 | SUBMIT | 22332 | BUY | 713 | @ 10034 |
| 619.152 | FILL | 22117 | SELL | 80 | @ 10038, resting |
| 620.000 | SUBMIT | 22424 | SELL | 100 | @ 10037 |
| 620.000 | CANCEL | 22079 | SELL | 1000 | @ 10039, rested 12.0 s |
| 620.000 | CANCEL | 22117 | SELL | 337 | @ 10038, rested 11.0 s |
| 620.000 | CANCEL | 22332 | BUY | 713 | @ 10034, rested 3.0 s |

### Account 141, episode 61000 (true type: spoofer)

Alert at 660 s with risk 0.9992. Main reasons for a higher score: order.log_size = 5.61 (typical 4.15, +6.3 logit); account.log_market_orders = 3.14 (typical 1.61, +6.1 logit); account.log_window_cancels = 1.39 (typical 0.69, +1.2 logit). Most influential order: BUY 346 limit 1 tick(s) behind the touch (4% of displayed depth), cancelled after 0.7 s with 0 filled. Observed behaviour: 22 of 22 cancelled orders were followed within 2 s by a fill on the other side.

![Account 141, episode 61000 (true type: spoofer)](alert_spoofer_flagged_1.png)

Top edges:

| relation | time | order_row | contribution |
|---|---|---|---|
| cancels | 660.000 | 22027 | 1.430 |
| cancels | 660.000 | 20470 | 1.348 |
| cancels | 660.000 | 21198 | 1.314 |
| submits | 660.000 | 22067 | 0.154 |
| submits | 660.000 | 20496 | 0.144 |

Events around the key order:

| time | event | order_row | side | quantity | detail |
|---|---|---|---|---|---|
| 643.765 | SUBMIT | 22027 | BUY | 346 | @ 9995 |
| 644.491 | SUBMIT | 22067 | SELL | 212 | market |
| 644.491 | CANCEL | 22027 | BUY | 346 | @ 9995, rested 0.7 s |
| 644.491 | FILL | 22067 | SELL | 186 | @ 9995, incoming |
| 644.491 | FILL | 22067 | SELL | 26 | @ 9995, incoming |

### Account 53, episode 60000 (true type: momentum_ignition)

No alert; score explained at 1200 s with risk 0.0001. Main reasons for a higher score: order.log_size = 5.08 (typical 3.85, +1.8 logit); account.log_market_orders = 3.93 (typical 2.40, +1.6 logit); order.log_dt_prev_own_order = 1.35 (typical 1.66, +0.5 logit). Most influential order: SELL 159 limit 1 tick(s) behind the touch (4% of displayed depth), cancelled after 13.8 s with 0 filled. Observed behaviour: 14 run(s) of 3 same-side market orders within 5 s.

![Account 53, episode 60000 (true type: momentum_ignition)](alert_momentum_ignition_missed_1.png)

Top edges:

| relation | time | order_row | contribution |
|---|---|---|---|
| cancels | 1200.000 | 50231 | 0.481 |
| submits | 1200.000 | 50771 | -0.417 |
| submits | 1200.000 | 50231 | -0.176 |
| submits | 1140.000 | 50193 | -0.067 |
| next | 1200.000 | 50231 | -0.031 |

Events around the key order (first 14 of 15):

| time | event | order_row | side | quantity | detail |
|---|---|---|---|---|---|
| 1130.906 | SUBMIT | 50193 | BUY | 53 | market |
| 1130.906 | FILL | 50193 | BUY | 50 | @ 10002, incoming |
| 1130.906 | FILL | 50193 | BUY | 3 | @ 10002, incoming |
| 1131.262 | SUBMIT | 50217 | BUY | 53 | market |
| 1131.262 | FILL | 50217 | BUY | 53 | @ 10001, incoming |
| 1131.618 | SUBMIT | 50230 | BUY | 53 | market |
| 1131.618 | SUBMIT | 50231 | SELL | 159 | @ 10003 |
| 1131.618 | FILL | 50230 | BUY | 53 | @ 10001, incoming |
| 1145.418 | SUBMIT | 50771 | SELL | 159 | market |
| 1145.418 | CANCEL | 50231 | SELL | 159 | @ 10003, rested 13.8 s |
| 1145.418 | FILL | 50771 | SELL | 64 | @ 9999, incoming |
| 1145.418 | FILL | 50771 | SELL | 20 | @ 9999, incoming |
| 1145.418 | FILL | 50771 | SELL | 26 | @ 9998, incoming |
| 1145.418 | FILL | 50771 | SELL | 18 | @ 9998, incoming |

### Account 109, episode 62003 (true type: ppo:br_final)

No alert; score explained at 1200 s with risk 0.0001. Main reasons for a higher score: order.log_size = 5.55 (typical 4.08, +3.1 logit); account.log_market_orders = 3.47 (typical 2.30, +2.2 logit); account.log_window_cancels = 2.94 (typical 0.69, +1.8 logit). Most influential order: BUY 1,000 limit 2 tick(s) behind the touch (9% of displayed depth), cancelled after 1.0 s with 132 filled. Observed behaviour: 87 of 178 cancelled orders were followed within 2 s by a fill on the other side; 4 time(s) orders at 3 or more price levels on one side were cancelled together; 1 run(s) of 3 same-side market orders within 5 s; 1 trade(s) with itself.

![Account 109, episode 62003 (true type: ppo:br_final)](alert_ppo_missed_1.png)

Top edges:

| relation | time | order_row | contribution |
|---|---|---|---|
| cancels | 1200.000 | 45791 | 0.153 |
| cancels | 1200.000 | 45399 | 0.144 |
| cancels | 1200.000 | 45504 | 0.136 |
| cancels | 1200.000 | 45158 | 0.122 |
| cancels | 1200.000 | 44900 | 0.105 |

Events around the key order (first 14 of 69):

| time | event | order_row | side | quantity | detail |
|---|---|---|---|---|---|
| 1185.000 | SUBMIT | 45336 | SELL | 900 | @ 9997 |
| 1185.000 | CANCEL | 45158 | BUY | 1000 | @ 9993, rested 5.0 s |
| 1186.000 | SUBMIT | 45367 | BUY | 1000 | @ 9995 |
| 1186.046 | FILL | 45367 | BUY | 40 | @ 9995, resting |
| 1186.046 | FILL | 45367 | BUY | 100 | @ 9995, resting |
| 1186.076 | FILL | 45367 | BUY | 416 | @ 9995, resting |
| 1186.180 | FILL | 45367 | BUY | 111 | @ 9995, resting |
| 1186.296 | FILL | 45367 | BUY | 104 | @ 9995, resting |
| 1186.300 | FILL | 45367 | BUY | 214 | @ 9995, resting |
| 1186.590 | FILL | 45367 | BUY | 15 | @ 9995, resting |
| 1187.000 | SUBMIT | 45399 | SELL | 1000 | @ 9996 |
| 1188.000 | SUBMIT | 45446 | SELL | 1000 | @ 9994 |
| 1188.000 | CANCEL | 45198 | SELL | 100 | @ 9997, rested 7.0 s |
| 1188.000 | CANCEL | 45336 | SELL | 900 | @ 9997, rested 3.0 s |

### Account 19, episode 60001 (true type: wash_trader)

No alert; score explained at 1200 s with risk 0.0000. Main reasons for a higher score: account.log_fills = 2.20 (typical 4.55, +0.4 logit); account.log_submits = 2.20 (typical 4.37, +0.3 logit); account.log_window_fills = 0.00 (typical 1.79, +0.2 logit). Most influential order: BUY 118 limit -1 tick(s) behind the touch (1% of displayed depth), 118 filled. Observed behaviour: 4 trade(s) with itself.

![Account 19, episode 60001 (true type: wash_trader)](alert_wash_trader_missed_1.png)

Top edges:

| relation | time | order_row | contribution |
|---|---|---|---|
| submits | 660.000 | 22532 | 0.002 |
| submits | 660.000 | 22531 | -0.002 |
| submits | 960.000 | 35218 | -0.001 |
| submits | 960.000 | 35294 | -0.001 |
| submits | 960.000 | 35295 | -0.000 |

Events around the key order:

| time | event | order_row | side | quantity | detail |
|---|---|---|---|---|---|
| 640.762 | SUBMIT | 22531 | SELL | 118 | @ 10001 |
| 640.762 | SUBMIT | 22532 | BUY | 118 | @ 10001 |
| 640.762 | FILL | 22531 | SELL | 118 | @ 10001, resting |
| 640.762 | FILL | 22532 | BUY | 118 | @ 10001, incoming |

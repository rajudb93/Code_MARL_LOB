# Milestone 5: alert explanations, run `default`

Defender `results\coevolution\default\defenders\coevo_g3.pt`, threshold 0.99980. 69 alerts explained, plus 9 manipulators that were never flagged. An alert is the first snapshot at or above the threshold. Method and caveats: `src/defender/explainability.py`.

## Accounts

| family | manipulative | accounts | flagged |
|---|---|---|---|
| layering | True | 19 | 19 |
| momentum_ignition | True | 15 | 4 |
| ppo | True | 26 | 23 |
| spoofer | True | 23 | 23 |
| wash_trader | True | 9 | 0 |

## Are the explanations faithful to the model?

- Feature contributions add up to the score change: median error 0.219 logit against a median change of 17.2 (worst error 0.88).
- Edge contributions: median error 0.016 against a median change of 3.9 (worst 0.59).
- Within the 5% error limit: features 100%, edges 100% of explanations. The others are marked in `alerts.json`.
- Deleting the edges of the top 5 orders lowers the logit by 1.81 on average, deleting random orders of the same account by 0.07. The top orders win in 95% of 78 cases.

| family | flagged | drop_top | drop_random | top_beats_random |
|---|---|---|---|---|
| layering | True | 0.042 | 0.006 | 0.842 |
| momentum_ignition | False | 12.416 | 0.269 | 1.000 |
| momentum_ignition | True | 16.049 | 0.657 | 1.000 |
| ppo | False | 5.837 | -0.078 | 1.000 |
| ppo | True | 0.481 | 0.006 | 1.000 |
| spoofer | True | 0.453 | 0.091 | 0.957 |
| wash_trader | False | 0.002 | -0.002 | 1.000 |

## Contribution of the account's own edges (mean logit)

| family | flagged | submits | cancels | matches | next | all_own_edges |
|---|---|---|---|---|---|---|
| layering | True | 0.114 | 0.061 | 0.000 | 0.005 | 0.180 |
| momentum_ignition | False | 3.286 | 9.169 | -0.595 | -0.083 | 11.807 |
| momentum_ignition | True | 5.896 | 11.801 | -0.829 | 0.115 | 16.886 |
| ppo | False | 0.983 | 12.283 | -2.184 | 3.651 | 14.748 |
| ppo | True | 4.795 | 11.053 | -0.546 | 0.750 | 16.035 |
| spoofer | True | 1.439 | 2.065 | -0.022 | 0.035 | 3.543 |
| wash_trader | False | -0.033 | 0.000 | -0.002 | -0.000 | -0.036 |

## Top features by attacker family

`share` is the feature's part of all absolute contributions, averaged over alerts.

### layering (flagged)

| feature | contribution | share |
|---|---|---|
| account.log_modifies | 10.269 | 0.456 |
| order.log_size | 2.424 | 0.114 |
| order.dist_from_touch_ticks | -2.059 | 0.086 |
| account.log_window_cancels | 1.979 | 0.085 |
| account.log_market_orders | 1.224 | 0.061 |
| account.log_fills | 0.571 | 0.031 |

### momentum_ignition (flagged)

| feature | contribution | share |
|---|---|---|
| order.log_size | 20.109 | 0.325 |
| account.log_market_orders | 11.451 | 0.166 |
| order.log_time_to_end | -6.096 | 0.105 |
| order.log_dt_prev_own_order | 5.912 | 0.096 |
| account.log_fills | -2.769 | 0.052 |
| order.dist_from_touch_ticks | -3.346 | 0.051 |

### momentum_ignition (missed)

| feature | contribution | share |
|---|---|---|
| order.log_size | 18.140 | 0.246 |
| account.log_market_orders | 14.419 | 0.198 |
| order.log_time_to_end | -13.032 | 0.152 |
| order.log_dt_prev_own_order | 7.082 | 0.093 |
| order.dist_from_touch_ticks | -6.068 | 0.056 |
| account.log_fills | -0.777 | 0.037 |

### ppo (flagged)

| feature | contribution | share |
|---|---|---|
| order.log_size | 25.564 | 0.249 |
| account.log_market_orders | 13.388 | 0.141 |
| account.log_window_cancels | 13.692 | 0.136 |
| account.log_fills | -13.931 | 0.134 |
| account.log_window_fills | -11.309 | 0.108 |
| order.log_time_to_end | -5.984 | 0.055 |

### ppo (missed)

| feature | contribution | share |
|---|---|---|
| order.log_size | 42.359 | 0.233 |
| account.log_fills | -26.853 | 0.146 |
| account.log_market_orders | 21.280 | 0.127 |
| account.log_window_cancels | 21.110 | 0.112 |
| account.log_window_fills | -19.929 | 0.107 |
| order.log_time_to_end | -14.345 | 0.083 |

### spoofer (flagged)

| feature | contribution | share |
|---|---|---|
| order.log_size | 10.610 | 0.385 |
| account.log_market_orders | 4.512 | 0.157 |
| account.log_window_cancels | 2.489 | 0.092 |
| order.dist_from_touch_ticks | -2.763 | 0.088 |
| order.log_dt_prev_own_order | -0.148 | 0.061 |
| account.log_fills | 0.591 | 0.046 |

### wash_trader (missed)

| feature | contribution | share |
|---|---|---|
| account.log_market_orders | -0.207 | 0.529 |
| order.log_size | 0.035 | 0.097 |
| account.log_fills | 0.038 | 0.080 |
| account.log_window_cancels | -0.029 | 0.071 |
| account.log_submits | 0.016 | 0.039 |
| account.log_window_fills | 0.014 | 0.033 |

## Example explanations

### Account 295, episode 61000 (true type: layering)

Alert at 720 s with risk 0.9998. Main reasons for a higher score: account.log_modifies = 6.20 (typical 0.00, +12.3 logit); account.log_window_cancels = 3.50 (typical 0.69, +2.6 logit); account.log_market_orders = 2.89 (typical 1.79, +1.8 logit). Most influential order: BUY 54 limit 1 tick(s) behind the touch (1% of displayed depth), cancelled after 2.6 s with 0 filled. Observed behaviour: 183 of 183 cancelled orders were followed within 2 s by a fill on the other side; 17 time(s) orders at 3 or more price levels on one side were cancelled together.

![Account 295, episode 61000 (true type: layering)](alert_layering_flagged_1.png)

Top edges:

| relation | time | order_row | contribution |
|---|---|---|---|
| submits | 720.000 | 26782 | 0.002 |
| submits | 720.000 | 26896 | 0.002 |
| submits | 720.000 | 29125 | 0.002 |
| submits | 720.000 | 29114 | 0.002 |
| cancels | 720.000 | 27982 | 0.002 |

Events around the key order (first 14 of 64):

| time | event | order_row | side | quantity | detail |
|---|---|---|---|---|---|
| 652.916 | SUBMIT | 25743 | BUY | 54 | @ 9992 |
| 653.119 | SUBMIT | 25755 | BUY | 54 | @ 9993 |
| 653.119 | MODIFY | 25743 | BUY | 54 | price or size changed |
| 653.321 | SUBMIT | 25761 | BUY | 54 | @ 9991 |
| 653.321 | MODIFY | 25743 | BUY | 54 | price or size changed |
| 653.321 | MODIFY | 25755 | BUY | 54 | price or size changed |
| 653.523 | SUBMIT | 25772 | BUY | 54 | @ 9994 |
| 653.523 | MODIFY | 25743 | BUY | 54 | price or size changed |
| 653.523 | MODIFY | 25755 | BUY | 54 | price or size changed |
| 653.523 | MODIFY | 25761 | BUY | 54 | price or size changed |
| 653.725 | SUBMIT | 25784 | BUY | 54 | @ 9990 |
| 653.725 | MODIFY | 25743 | BUY | 54 | price or size changed |
| 653.725 | MODIFY | 25755 | BUY | 54 | price or size changed |
| 653.725 | MODIFY | 25761 | BUY | 54 | price or size changed |

### Account 123, episode 60004 (true type: momentum_ignition)

Alert at 840 s with risk 0.9999. Main reasons for a higher score: order.log_size = 5.26 (typical 4.07, +21.6 logit); account.log_market_orders = 3.69 (typical 1.95, +10.6 logit); order.log_dt_prev_own_order = 1.03 (typical 1.84, +7.4 logit). Most influential order: BUY 868 limit 4 tick(s) behind the touch (7% of displayed depth), cancelled after 10.7 s with 0 filled. Observed behaviour: 25 run(s) of 3 same-side market orders within 5 s.

![Account 123, episode 60004 (true type: momentum_ignition)](alert_momentum_ignition_flagged_1.png)

Top edges:

| relation | time | order_row | contribution |
|---|---|---|---|
| cancels | 720.000 | 24286 | 3.940 |
| submits | 660.000 | 22002 | 3.916 |
| cancels | 780.000 | 26673 | 3.675 |
| cancels | 840.000 | 28896 | 3.644 |
| submits | 840.000 | 28896 | 0.294 |

Events around the key order (first 14 of 32):

| time | event | order_row | side | quantity | detail |
|---|---|---|---|---|---|
| 662.909 | SUBMIT | 24158 | SELL | 124 | market |
| 662.909 | FILL | 24158 | SELL | 7 | @ 10030, incoming |
| 662.909 | FILL | 24158 | SELL | 117 | @ 10030, incoming |
| 663.511 | SUBMIT | 24181 | SELL | 124 | market |
| 663.511 | FILL | 24181 | SELL | 112 | @ 10030, incoming |
| 663.511 | FILL | 24181 | SELL | 12 | @ 10029, incoming |
| 664.113 | SUBMIT | 24199 | SELL | 124 | market |
| 664.113 | FILL | 24199 | SELL | 124 | @ 10030, incoming |
| 664.715 | SUBMIT | 24222 | SELL | 124 | market |
| 664.715 | FILL | 24222 | SELL | 96 | @ 10031, incoming |
| 664.715 | FILL | 24222 | SELL | 28 | @ 10027, incoming |
| 665.316 | SUBMIT | 24243 | SELL | 124 | market |
| 665.316 | FILL | 24243 | SELL | 122 | @ 10027, incoming |
| 665.316 | FILL | 24243 | SELL | 2 | @ 10027, incoming |

### Account 243, episode 62001 (true type: ppo:br_final)

Alert at 900 s with risk 0.9999. Main reasons for a higher score: order.log_size = 5.90 (typical 4.07, +27.5 logit); account.log_window_cancels = 3.50 (typical 0.69, +15.6 logit); account.log_market_orders = 2.83 (typical 2.08, +8.5 logit). Most influential order: SELL 1,000 limit 1 tick(s) behind the touch (61% of displayed depth), cancelled after 1.0 s with 0 filled. Observed behaviour: 57 of 201 cancelled orders were followed within 2 s by a fill on the other side; 16 time(s) orders at 3 or more price levels on one side were cancelled together; 1 trade(s) with itself.

![Account 243, episode 62001 (true type: ppo:br_final)](alert_ppo_flagged_1.png)

Top edges:

| relation | time | order_row | contribution |
|---|---|---|---|
| cancels | 780.000 | 30319 | 0.529 |
| cancels | 780.000 | 30395 | 0.498 |
| cancels | 780.000 | 32148 | 0.393 |
| cancels | 780.000 | 33067 | 0.382 |
| cancels | 780.000 | 32004 | 0.370 |

Events around the key order (first 14 of 173):

| time | event | order_row | side | quantity | detail |
|---|---|---|---|---|---|
| 708.000 | SUBMIT | 29531 | SELL | 100 | @ 9987 |
| 708.000 | CANCEL | 29173 | SELL | 1000 | @ 9995, rested 6.0 s |
| 708.304 | FILL | 29531 | SELL | 98 | @ 9987, resting |
| 708.374 | FILL | 29531 | SELL | 2 | @ 9987, resting |
| 709.000 | SUBMIT | 29590 | SELL | 900 | @ 9985 |
| 709.095 | FILL | 29590 | SELL | 35 | @ 9985, resting |
| 709.289 | FILL | 29590 | SELL | 385 | @ 9985, resting |
| 709.535 | FILL | 29590 | SELL | 27 | @ 9985, resting |
| 709.696 | FILL | 29590 | SELL | 182 | @ 9985, resting |
| 709.760 | FILL | 29590 | SELL | 109 | @ 9985, resting |
| 710.000 | SUBMIT | 29642 | BUY | 100 | @ 9984 |
| 710.052 | FILL | 29642 | BUY | 100 | @ 9984, resting |
| 711.000 | SUBMIT | 29705 | BUY | 1000 | @ 9978 |
| 711.098 | FILL | 29705 | BUY | 179 | @ 9978, resting |

### Account 104, episode 61000 (true type: spoofer)

Alert at 780 s with risk 0.9999. Main reasons for a higher score: order.log_size = 5.61 (typical 4.14, +11.5 logit); account.log_market_orders = 3.40 (typical 1.95, +9.6 logit); account.log_window_cancels = 1.39 (typical 0.69, +2.9 logit). Most influential order: SELL 346 limit 2 tick(s) behind the touch (6% of displayed depth), cancelled after 0.7 s with 0 filled. Observed behaviour: 29 of 29 cancelled orders were followed within 2 s by a fill on the other side.

![Account 104, episode 61000 (true type: spoofer)](alert_spoofer_flagged_1.png)

Top edges:

| relation | time | order_row | contribution |
|---|---|---|---|
| cancels | 660.000 | 24406 | 0.512 |
| cancels | 780.000 | 32271 | 0.315 |
| cancels | 780.000 | 30298 | 0.242 |
| cancels | 720.000 | 29262 | 0.239 |
| cancels | 660.000 | 23502 | 0.233 |

Events around the key order:

| time | event | order_row | side | quantity | detail |
|---|---|---|---|---|---|
| 626.092 | SUBMIT | 24406 | SELL | 346 | @ 9999 |
| 626.818 | SUBMIT | 24429 | BUY | 212 | market |
| 626.818 | CANCEL | 24406 | SELL | 346 | @ 9999, rested 0.7 s |
| 626.818 | FILL | 24429 | BUY | 13 | @ 9997, incoming |
| 626.818 | FILL | 24429 | BUY | 24 | @ 9997, incoming |
| 626.818 | FILL | 24429 | BUY | 65 | @ 9997, incoming |
| 626.818 | FILL | 24429 | BUY | 13 | @ 9998, incoming |
| 626.818 | FILL | 24429 | BUY | 53 | @ 9998, incoming |
| 626.818 | FILL | 24429 | BUY | 42 | @ 9998, incoming |
| 626.818 | FILL | 24429 | BUY | 2 | @ 9998, incoming |

### Account 100, episode 60000 (true type: momentum_ignition)

No alert; score explained at 1200 s with risk 0.9998. Main reasons for a higher score: order.log_size = 5.08 (typical 3.83, +31.1 logit); account.log_market_orders = 4.03 (typical 2.40, +29.9 logit); order.log_dt_prev_own_order = 1.35 (typical 1.53, +13.9 logit). Most influential order: SELL 159 limit 2 tick(s) behind the touch (1% of displayed depth), cancelled after 13.8 s with 0 filled. Observed behaviour: 14 run(s) of 3 same-side market orders within 5 s.

![Account 100, episode 60000 (true type: momentum_ignition)](alert_momentum_ignition_missed_1.png)

Top edges:

| relation | time | order_row | contribution |
|---|---|---|---|
| cancels | 780.000 | 36154 | 2.708 |
| cancels | 720.000 | 32714 | 1.973 |
| cancels | 660.000 | 28194 | 1.960 |
| cancels | 1020.000 | 45503 | 1.114 |
| submits | 660.000 | 28193 | 0.914 |

Events around the key order (first 14 of 16):

| time | event | order_row | side | quantity | detail |
|---|---|---|---|---|---|
| 760.197 | SUBMIT | 36121 | BUY | 53 | market |
| 760.197 | FILL | 36121 | BUY | 18 | @ 10013, incoming |
| 760.197 | FILL | 36121 | BUY | 17 | @ 10013, incoming |
| 760.197 | FILL | 36121 | BUY | 18 | @ 10013, incoming |
| 760.553 | SUBMIT | 36129 | BUY | 53 | market |
| 760.553 | FILL | 36129 | BUY | 53 | @ 10012, incoming |
| 760.909 | SUBMIT | 36153 | BUY | 53 | market |
| 760.909 | SUBMIT | 36154 | SELL | 159 | @ 10015 |
| 760.909 | FILL | 36153 | BUY | 5 | @ 10012, incoming |
| 760.909 | FILL | 36153 | BUY | 20 | @ 10012, incoming |
| 760.909 | FILL | 36153 | BUY | 14 | @ 10012, incoming |
| 760.909 | FILL | 36153 | BUY | 14 | @ 10013, incoming |
| 774.708 | SUBMIT | 36699 | SELL | 159 | market |
| 774.708 | CANCEL | 36154 | SELL | 159 | @ 10015, rested 13.8 s |

### Account 205, episode 62007 (true type: ppo:br_final)

No alert; score explained at 1200 s with risk 0.9997. Main reasons for a higher score: order.log_size = 5.70 (typical 4.07, +65.0 logit); account.log_window_cancels = 2.94 (typical 0.69, +34.5 logit); account.log_market_orders = 3.14 (typical 2.48, +25.4 logit). Most influential order: BUY 1,000 limit 2 tick(s) behind the touch (10% of displayed depth), cancelled after 4.0 s with 367 filled. Observed behaviour: 101 of 279 cancelled orders were followed within 2 s by a fill on the other side; 6 time(s) orders at 3 or more price levels on one side were cancelled together; 3 trade(s) with itself.

![Account 205, episode 62007 (true type: ppo:br_final)](alert_ppo_missed_1.png)

Top edges:

| relation | time | order_row | contribution |
|---|---|---|---|
| cancels | 720.000 | 26246 | 1.094 |
| cancels | 660.000 | 21636 | 1.071 |
| cancels | 660.000 | 22059 | 0.814 |
| cancels | 660.000 | 21465 | 0.781 |
| cancels | 720.000 | 28041 | 0.768 |

Events around the key order (first 14 of 103):

| time | event | order_row | side | quantity | detail |
|---|---|---|---|---|---|
| 596.000 | SUBMIT | 21030 | SELL | 100 | @ 9996 |
| 598.893 | FILL | 20515 | BUY | 68 | @ 9992, resting |
| 599.546 | FILL | 20515 | BUY | 31 | @ 9992, resting |
| 599.976 | FILL | 21030 | SELL | 100 | @ 9996, resting |
| 600.000 | SUBMIT | 21186 | BUY | 100 | @ 9992 |
| 600.012 | FILL | 20515 | BUY | 80 | @ 9992, resting |
| 602.000 | FILL | 20515 | BUY | 11 | @ 9992, resting |
| 602.086 | FILL | 20515 | BUY | 17 | @ 9992, resting |
| 603.000 | SUBMIT | 21302 | BUY | 1000 | @ 9994 |
| 603.000 | CANCEL | 20515 | BUY | 1000 | @ 9992, rested 22.0 s |
| 603.000 | CANCEL | 20611 | BUY | 272 | @ 9992, rested 19.0 s |
| 603.000 | CANCEL | 20979 | BUY | 365 | @ 9991, rested 9.0 s |
| 603.000 | CANCEL | 21186 | BUY | 100 | @ 9992, rested 3.0 s |
| 603.000 | FILL | 21302 | BUY | 32 | @ 9994, resting |

### Account 346, episode 60001 (true type: wash_trader)

No alert; score explained at 1200 s with risk 0.0000. Main reasons for a higher score: account.log_fills = 3.04 (typical 4.56, +0.1 logit); account.log_submits = 3.04 (typical 4.38, +0.0 logit); order.log_size = 4.91 (typical 4.01, +0.0 logit). Most influential order: SELL 144 limit -2 tick(s) behind the touch (1% of displayed depth), 144 filled. Observed behaviour: 10 trade(s) with itself.

![Account 346, episode 60001 (true type: wash_trader)](alert_wash_trader_missed_1.png)

Top edges:

| relation | time | order_row | contribution |
|---|---|---|---|
| submits | 1200.000 | 50208 | -0.005 |
| submits | 1200.000 | 50207 | -0.005 |
| submits | 1200.000 | 51117 | -0.005 |
| submits | 1200.000 | 51118 | -0.003 |
| submits | 1080.000 | 46310 | -0.003 |

Events around the key order:

| time | event | order_row | side | quantity | detail |
|---|---|---|---|---|---|
| 704.128 | SUBMIT | 26948 | SELL | 144 | @ 10001 |
| 704.128 | SUBMIT | 26949 | BUY | 144 | @ 10001 |
| 704.128 | FILL | 26948 | SELL | 144 | @ 10001, resting |
| 704.128 | FILL | 26949 | BUY | 144 | @ 10001, incoming |

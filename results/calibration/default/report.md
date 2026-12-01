# Stylised-fact calibration report: `default`

**Overall: PASS**. Every fact must pass in at least 100% of seeds, and the spoofability positive control must pass.

- Seeds: 100, 101, 102, 103, 104
- Session length: 6.50 h simulated, warm-up 600 s excluded
- Bars: 30 s mid-price log returns
- Agents: 200 noise, 150 value, 10 momentum, 20 order-book-imbalance, 1 market maker
- Tick size: 1 cent(s)

## Pass rates

| Fact | Criterion | Pass rate | Mean key metric |
|---|---|---|---|
| heavy_tails | excess kurtosis > 1.0 and Jarque-Bera p < 0.01 | 100% | excess_kurtosis = 3.233 |
| volatility_clustering | mean ACF(|r|, lags 1..10) > 0.05 and Ljung-Box(|r|) p < 0.01 | 100% | mean_acf_abs_returns = 0.218 |
| no_linear_autocorrelation | |ACF(r, 1)| < 0.1 and mean |ACF(r, 1..10)| < 0.1 | 100% | acf_lag1 = -0.002 |
| volume_volatility_correlation | Spearman rho(volume, |r|) > 0.1 and p < 0.01 | 100% | spearman_rho = 0.290 |

## Per-seed results

| Seed | Bars | Trades | Excess kurtosis | Hill index | Mean ACF(\|r\|) | LB p(\|r\|) | ACF(r,1) | Mean \|ACF(r)\| | Spearman(vol, \|r\|) | All pass |
|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 760 | 533493 | 4.59 | 3.59 | 0.252 | 2.7e-99 | -0.037 | 0.047 | 0.201 | yes |
| 101 | 760 | 538321 | 2.98 | 3.67 | 0.234 | 6.7e-86 | 0.083 | 0.045 | 0.341 | yes |
| 102 | 760 | 544409 | 2.75 | 4.16 | 0.178 | 2.3e-47 | -0.023 | 0.030 | 0.321 | yes |
| 103 | 760 | 538350 | 2.61 | 4.63 | 0.206 | 9.8e-68 | -0.041 | 0.036 | 0.256 | yes |
| 104 | 760 | 539812 | 3.24 | 3.37 | 0.221 | 8.9e-76 | 0.010 | 0.028 | 0.328 | yes |

## Spoofability (positive control for H1)

**PASS**: mean paired execution-edge effect > 0 and positive in >= 80% of seeds. A scripted spoofer rests 3 x 1000 shares of bait on the opposite side for 3 s, cancels it, then trades 100 shares (every 30 s, 2.0 h runs). The control makes the same trades without bait, on the same seed and fundamental path. Execution edge = cents per share better than the mid when the bait was placed.

Mean paired effect: **+0.233 c/share** (SEM 0.046), positive in 100% of seeds.

| Seed | Edge with bait | Edge control | Effect | Bait fill rate | P&L with bait ($) | P&L control ($) |
|---|---|---|---|---|---|---|
| 100 | -0.806 | -1.139 | +0.333 | 15.1% | -3,819 | -285 |
| 101 | -0.923 | -1.120 | +0.197 | 15.6% | -982 | -252 |
| 102 | -0.740 | -0.858 | +0.118 | 15.8% | -2,193 | -230 |
| 103 | -0.806 | -1.155 | +0.349 | 15.1% | -2,414 | -268 |
| 104 | -0.912 | -1.081 | +0.169 | 14.7% | +1,553 | -277 |

## Thresholds

- Lags tested: 1..10; significance level alpha = 0.01
- Heavy tails: excess kurtosis > 1.0, Jarque-Bera p < alpha (Hill index on top 5% reported only)
- Volatility clustering: mean ACF(|r|) > 0.05, Ljung-Box(|r|) p < alpha
- No linear autocorrelation: |ACF(r,1)| < 0.1, mean |ACF(r)| < 0.1
- Volume-volatility: Spearman rho > 0.1, p < alpha

## Plots (seed 100)

![price_path](seed_100/price_path.png)

![return_distribution](seed_100/return_distribution.png)

![autocorrelation](seed_100/autocorrelation.png)

![volume_volatility](seed_100/volume_volatility.png)

![activity_timeseries](seed_100/activity_timeseries.png)


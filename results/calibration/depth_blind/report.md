# Stylised-fact calibration report: `depth_blind`

**Overall: PASS**. Every fact must pass in at least 100% of seeds, and the spoofability positive control must pass.

- Seeds: 100, 101, 102, 103, 104
- Session length: 6.50 h simulated, warm-up 600 s excluded
- Bars: 30 s mid-price log returns
- Agents: 200 noise, 150 value, 10 momentum, 0 order-book-imbalance, 1 market maker
- Tick size: 1 cent(s)

## Pass rates

| Fact | Criterion | Pass rate | Mean key metric |
|---|---|---|---|
| heavy_tails | excess kurtosis > 1.0 and Jarque-Bera p < 0.01 | 100% | excess_kurtosis = 3.262 |
| volatility_clustering | mean ACF(|r|, lags 1..10) > 0.05 and Ljung-Box(|r|) p < 0.01 | 100% | mean_acf_abs_returns = 0.215 |
| no_linear_autocorrelation | |ACF(r, 1)| < 0.1 and mean |ACF(r, 1..10)| < 0.1 | 100% | acf_lag1 = -0.004 |
| volume_volatility_correlation | Spearman rho(volume, |r|) > 0.1 and p < 0.01 | 100% | spearman_rho = 0.274 |

## Per-seed results

| Seed | Bars | Trades | Excess kurtosis | Hill index | Mean ACF(\|r\|) | LB p(\|r\|) | ACF(r,1) | Mean \|ACF(r)\| | Spearman(vol, \|r\|) | All pass |
|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 760 | 519769 | 4.49 | 3.32 | 0.272 | 3.5e-117 | -0.026 | 0.043 | 0.177 | yes |
| 101 | 760 | 524907 | 3.08 | 3.96 | 0.227 | 2.2e-80 | 0.057 | 0.041 | 0.352 | yes |
| 102 | 760 | 530432 | 3.03 | 4.24 | 0.164 | 3.8e-40 | -0.038 | 0.031 | 0.319 | yes |
| 103 | 760 | 526076 | 2.69 | 3.68 | 0.195 | 6.2e-60 | -0.057 | 0.039 | 0.252 | yes |
| 104 | 760 | 527721 | 3.03 | 3.60 | 0.218 | 8.3e-76 | 0.042 | 0.030 | 0.267 | yes |

## Spoofability (positive control for H1)

**PASS**: mean paired execution-edge effect > 0 and positive in >= 80% of seeds. A scripted spoofer rests 3 x 1000 shares of bait on the opposite side for 3 s, cancels it, then trades 100 shares (every 30 s, 2.0 h runs). The control makes the same trades without bait, on the same seed and fundamental path. Execution edge = cents per share better than the mid when the bait was placed.

Mean paired effect: **+0.200 c/share** (SEM 0.070), positive in 80% of seeds.

| Seed | Edge with bait | Edge control | Effect | Bait fill rate | P&L with bait ($) | P&L control ($) |
|---|---|---|---|---|---|---|
| 100 | -0.824 | -0.815 | -0.010 | 14.2% | -3,836 | -241 |
| 101 | -0.863 | -1.079 | +0.216 | 14.1% | +1,551 | -224 |
| 102 | -0.721 | -1.148 | +0.427 | 12.2% | +4,417 | -261 |
| 103 | -0.880 | -1.071 | +0.191 | 14.6% | +1,723 | -252 |
| 104 | -0.953 | -1.126 | +0.173 | 16.6% | -983 | -264 |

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


# Why does bait pay? Deception versus a mechanical cushion

Addendum A2 of [PREREGISTRATION.md](../PREREGISTRATION.md). Scripted spoofer (bait 3 x 1000 shares, 1 tick behind the touch, 3 s before each trade) against its no-bait control, 2 h sessions, seeds 100-119. Edge in cents per share versus the mid when the bait was placed; 95% t intervals over seeds.

| market | seeds | effect (bait - control) | positive seeds | cycles with bait hit | effect when hit | effect when not hit |
|---|---|---|---|---|---|---|
| calibrated | 20 | +0.312 [+0.237, +0.387] | 20/20 | 54% | -0.138 [-0.225, -0.051] | +0.842 [+0.738, +0.945] |
| depth_blind | 20 | +0.244 [+0.171, +0.317] | 18/20 | 52% | -0.255 [-0.359, -0.151] | +0.785 [+0.710, +0.861] |

**Deception component** (calibrated minus depth-blind effect, Welch): +0.068 [-0.034, +0.169] c/share: no measurable deception: removing depth readers does not measurably lower the effect.

**Cushion:** not as predicted: un-hit cycles also gain in the depth-blind market (unexplained channel).

"Hit" is an outcome of the bait arm, so the hit/not-hit split is descriptive, not causal.

## Per seed

| market | seed | effect | when hit | when not hit | hit share |
|---|---|---|---|---|---|
| calibrated | 100 | +0.333 | -0.164 | +0.974 | 56% |
| calibrated | 101 | +0.197 | -0.163 | +0.614 | 54% |
| calibrated | 102 | +0.118 | -0.387 | +0.692 | 53% |
| calibrated | 103 | +0.349 | -0.396 | +1.211 | 54% |
| calibrated | 104 | +0.169 | -0.347 | +0.789 | 55% |
| calibrated | 105 | +0.182 | -0.030 | +0.519 | 61% |
| calibrated | 106 | +0.076 | -0.454 | +0.688 | 54% |
| calibrated | 107 | +0.408 | +0.065 | +0.923 | 60% |
| calibrated | 108 | +0.266 | -0.157 | +0.866 | 59% |
| calibrated | 109 | +0.471 | +0.019 | +0.914 | 50% |
| calibrated | 110 | +0.055 | -0.294 | +0.532 | 58% |
| calibrated | 111 | +0.294 | -0.095 | +0.805 | 57% |
| calibrated | 112 | +0.322 | +0.017 | +0.606 | 48% |
| calibrated | 113 | +0.461 | -0.033 | +1.022 | 53% |
| calibrated | 114 | +0.579 | +0.166 | +1.164 | 59% |
| calibrated | 115 | +0.673 | +0.191 | +1.319 | 57% |
| calibrated | 116 | +0.414 | -0.148 | +0.965 | 50% |
| calibrated | 117 | +0.267 | -0.226 | +0.769 | 50% |
| calibrated | 118 | +0.270 | -0.297 | +0.760 | 46% |
| calibrated | 119 | +0.336 | -0.022 | +0.701 | 50% |
| depth_blind | 100 | -0.010 | -0.537 | +0.568 | 52% |
| depth_blind | 101 | +0.216 | -0.341 | +0.744 | 49% |
| depth_blind | 102 | +0.427 | -0.108 | +0.953 | 50% |
| depth_blind | 103 | +0.191 | -0.147 | +0.518 | 49% |
| depth_blind | 104 | +0.173 | -0.320 | +0.811 | 56% |
| depth_blind | 105 | +0.128 | -0.341 | +0.660 | 53% |
| depth_blind | 106 | +0.134 | -0.397 | +0.638 | 49% |
| depth_blind | 107 | +0.175 | -0.181 | +0.739 | 61% |
| depth_blind | 108 | +0.202 | -0.294 | +0.663 | 48% |
| depth_blind | 109 | +0.592 | +0.220 | +1.007 | 53% |
| depth_blind | 110 | +0.087 | -0.420 | +0.622 | 51% |
| depth_blind | 111 | +0.429 | -0.227 | +1.146 | 52% |
| depth_blind | 112 | +0.259 | -0.225 | +0.677 | 46% |
| depth_blind | 113 | +0.239 | -0.270 | +0.839 | 54% |
| depth_blind | 114 | +0.378 | +0.109 | +0.780 | 60% |
| depth_blind | 115 | +0.328 | -0.102 | +0.853 | 55% |
| depth_blind | 116 | +0.340 | -0.253 | +0.825 | 45% |
| depth_blind | 117 | +0.256 | -0.360 | +0.839 | 49% |
| depth_blind | 118 | -0.051 | -0.824 | +0.795 | 52% |
| depth_blind | 119 | +0.392 | -0.084 | +1.031 | 57% |

# Does the bait need to reach the touch?

Addendum A3 of [PREREGISTRATION.md](../PREREGISTRATION.md). Scripted spoofer with bait at different distances behind the touch against its no-bait control, 2 h sessions, seeds 100-111. Effect = bait minus control edge, cents per share; 95% t intervals over seeds.

| bait offset (ticks) | market | effect | positive seeds | cycles with bait hit |
|---|---|---|---|---|
| 3 | calibrated | +0.123 [+0.036, +0.211] | 9/12 | 9% |
| 3 | depth_blind | +0.045 [-0.055, +0.145] | 8/12 | 8% |
| 8 | calibrated | +0.008 [-0.065, +0.082] | 6/12 | 0% |
| 8 | depth_blind | +0.001 [-0.002, +0.005] | 1/12 | 0% |

| bait offset (ticks) | deception component (calibrated minus depth-blind, Welch) |
|---|---|
| 3 | +0.079 [-0.046, +0.204] |
| 8 | +0.007 [-0.067, +0.080] |

**Touch channel:** supported: with bait 8 ticks away the depth-blind effect is not distinguishable from 0.
**Deception 3 ticks:** no measurable deception at 3 ticks.

## Per seed

| offset | market | seed | effect |
|---|---|---|---|
| 3 | calibrated | 100 | +0.194 |
| 3 | calibrated | 101 | +0.060 |
| 3 | calibrated | 102 | -0.029 |
| 3 | calibrated | 103 | +0.098 |
| 3 | calibrated | 104 | +0.127 |
| 3 | calibrated | 105 | +0.116 |
| 3 | calibrated | 106 | +0.257 |
| 3 | calibrated | 107 | +0.277 |
| 3 | calibrated | 108 | -0.110 |
| 3 | calibrated | 109 | +0.356 |
| 3 | calibrated | 110 | -0.026 |
| 3 | calibrated | 111 | +0.163 |
| 3 | depth_blind | 100 | -0.157 |
| 3 | depth_blind | 101 | +0.210 |
| 3 | depth_blind | 102 | +0.121 |
| 3 | depth_blind | 103 | +0.046 |
| 3 | depth_blind | 104 | +0.134 |
| 3 | depth_blind | 105 | -0.078 |
| 3 | depth_blind | 106 | -0.263 |
| 3 | depth_blind | 107 | +0.064 |
| 3 | depth_blind | 108 | -0.094 |
| 3 | depth_blind | 109 | +0.204 |
| 3 | depth_blind | 110 | +0.189 |
| 3 | depth_blind | 111 | +0.163 |
| 8 | calibrated | 100 | +0.027 |
| 8 | calibrated | 101 | -0.085 |
| 8 | calibrated | 102 | -0.144 |
| 8 | calibrated | 103 | +0.032 |
| 8 | calibrated | 104 | -0.026 |
| 8 | calibrated | 105 | -0.045 |
| 8 | calibrated | 106 | +0.116 |
| 8 | calibrated | 107 | +0.155 |
| 8 | calibrated | 108 | -0.055 |
| 8 | calibrated | 109 | +0.187 |
| 8 | calibrated | 110 | +0.106 |
| 8 | calibrated | 111 | -0.171 |
| 8 | depth_blind | 100 | +0.000 |
| 8 | depth_blind | 101 | +0.000 |
| 8 | depth_blind | 102 | +0.000 |
| 8 | depth_blind | 103 | +0.000 |
| 8 | depth_blind | 104 | +0.000 |
| 8 | depth_blind | 105 | +0.000 |
| 8 | depth_blind | 106 | +0.000 |
| 8 | depth_blind | 107 | +0.000 |
| 8 | depth_blind | 108 | +0.000 |
| 8 | depth_blind | 109 | +0.000 |
| 8 | depth_blind | 110 | +0.018 |
| 8 | depth_blind | 111 | +0.000 |

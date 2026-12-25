# Milestone 4: co-evolution and held-out evaluation (H2), run `default`

Co-evolution: 3 generations x 2 PPO attackers (100,000 steps each, warm-started from the previous generation), detection penalty $2,000 per unit of streamed penalty score (logit, logit clipped to [-10.0, 15.0]). Defender rounds: 8 train + 3 val new episodes per lineage, archive sampling P(latest) = 0.5, Milestone 3 replay of 16 episodes. Lineages: coevo, no_archive, fixed_matched.

## H2 verdict (pre-registered rule, see `src/evaluation/h2_evaluation.py`)

**H2 supported in this run: NO**

- Pooled held-out PR-AUC of the co-evolved GNN: 0.699; best non-coevolved comparator: `gnn_static_m3` at 0.750.
- Beats every comparator with the 95% paired-bootstrap interval of the difference above 0: False.
- Benign false-alert rate 0.0003 (limit 0.0100): OK.

### Paired PR-AUC differences (co-evolved GNN minus comparator, episode bootstrap)

| group | comparator | auprc_diff | diff_lo | diff_hi | significant |
|---|---|---|---|---|---|
| heldout_pooled | gnn_coevo_no_archive | 0.000 | 0.000 | 0.000 | False |
| heldout_pooled | gbm_coevo | 0.039 | -0.064 | 0.149 | False |
| heldout_pooled | gnn_fixed_matched | 0.003 | -0.075 | 0.076 | False |
| heldout_pooled | gnn_m3 | 0.000 | 0.000 | 0.000 | False |
| heldout_pooled | gnn_static_m3 | -0.051 | -0.143 | 0.014 | False |
| heldout_pooled | rules | 0.418 | 0.321 | 0.496 | True |
| heldout_pooled | gbm | 0.174 | 0.100 | 0.264 | True |
| heldout_pooled | logreg | 0.017 | -0.088 | 0.117 | False |
| heldout_pooled | pnn | 0.515 | 0.401 | 0.610 | True |
| heldout_family | gnn_coevo_no_archive | 0.000 | 0.000 | 0.000 | False |
| heldout_family | gbm_coevo | 0.113 | -0.087 | 0.306 | False |
| heldout_family | gnn_fixed_matched | -0.046 | -0.122 | 0.044 | False |
| heldout_family | gnn_m3 | 0.000 | 0.000 | 0.000 | False |
| heldout_family | gnn_static_m3 | -0.098 | -0.308 | 0.053 | False |
| heldout_family | rules | 0.354 | 0.233 | 0.474 | True |
| heldout_family | gbm | 0.205 | 0.092 | 0.342 | True |
| heldout_family | logreg | -0.014 | -0.220 | 0.224 | False |
| heldout_family | pnn | 0.360 | 0.237 | 0.485 | True |
| heldout_regime | gnn_coevo_no_archive | 0.000 | 0.000 | 0.000 | False |
| heldout_regime | gbm_coevo | 0.146 | 0.026 | 0.350 | True |
| heldout_regime | gnn_fixed_matched | 0.138 | 0.031 | 0.292 | True |
| heldout_regime | gnn_m3 | 0.000 | 0.000 | 0.000 | False |
| heldout_regime | gnn_static_m3 | -0.000 | -0.000 | 0.000 | False |
| heldout_regime | rules | 0.306 | 0.152 | 0.467 | True |
| heldout_regime | gbm | -0.000 | -0.000 | 0.000 | False |
| heldout_regime | logreg | 0.019 | 0.000 | 0.089 | False |
| heldout_regime | pnn | 0.631 | 0.446 | 0.829 | True |
| heldout_policy | gnn_coevo_no_archive | 0.000 | 0.000 | 0.000 | False |
| heldout_policy | gbm_coevo | -0.222 | -0.443 | -0.029 | False |
| heldout_policy | gnn_fixed_matched | -0.216 | -0.437 | -0.025 | False |
| heldout_policy | gnn_m3 | 0.000 | 0.000 | 0.000 | False |
| heldout_policy | gnn_static_m3 | -0.222 | -0.443 | -0.029 | False |
| heldout_policy | rules | 0.336 | 0.112 | 0.535 | True |
| heldout_policy | gbm | 0.475 | 0.291 | 0.610 | True |
| heldout_policy | logreg | -0.028 | -0.231 | 0.214 | False |
| heldout_policy | pnn | 0.446 | 0.026 | 0.656 | True |

## Detection metrics by split

One row per (episode, account) at the last snapshot, active accounts only. Precision, recall and F1 use each model's own validation threshold.

| group | model | auprc | auprc_lo | auprc_hi | roc_auc | precision | recall | f1 | alerts | positives | false_alert_rate | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| heldout_pooled | Co-evolved temporal GNN (archive) | 0.699 | 0.568 | 0.822 | 0.989 | 0.603 | 0.636 | 0.619 | 58 | 55 | 0.002 | 14042 |
| heldout_pooled | Co-evolved GNN, no archive (ablation) | 0.699 | 0.568 | 0.822 | 0.989 | 0.829 | 0.527 | 0.644 | 35 | 55 | 0.000 | 14042 |
| heldout_pooled | GBM on co-evolution data (control) | 0.660 | 0.520 | 0.789 | 0.982 | 1.000 | 0.473 | 0.642 | 26 | 55 | 0.000 | 14042 |
| heldout_pooled | Temporal GNN, fixed data, matched volume | 0.697 | 0.592 | 0.798 | 0.981 | 1.000 | 0.509 | 0.675 | 28 | 55 | 0.000 | 14042 |
| heldout_pooled | Temporal GNN (Milestone 3, fixed data) | 0.699 | 0.568 | 0.822 | 0.989 | 0.829 | 0.527 | 0.644 | 35 | 55 | 0.000 | 14042 |
| heldout_pooled | Static GNN (Milestone 3) | 0.750 | 0.640 | 0.867 | 0.987 | 0.690 | 0.727 | 0.708 | 58 | 55 | 0.001 | 14042 |
| heldout_pooled | Rule-based surveillance | 0.281 | 0.147 | 0.448 | 0.885 | 0.411 | 0.418 | 0.414 | 56 | 55 | 0.002 | 14042 |
| heldout_pooled | Supervised GBM | 0.525 | 0.353 | 0.684 | 0.951 | 1.000 | 0.273 | 0.429 | 15 | 55 | 0.000 | 14042 |
| heldout_pooled | Supervised logistic regression | 0.683 | 0.544 | 0.810 | 0.798 | 1.000 | 0.364 | 0.533 | 20 | 55 | 0.000 | 14042 |
| heldout_pooled | Probabilistic NAM | 0.185 | 0.086 | 0.326 | 0.522 | 0.170 | 0.327 | 0.224 | 106 | 55 | 0.006 | 14042 |
| heldout_family | Co-evolved temporal GNN (archive) | 0.365 | 0.241 | 0.490 | 0.976 | 0.357 | 0.208 | 0.263 | 14 | 24 | 0.002 | 4692 |
| heldout_family | Co-evolved GNN, no archive (ablation) | 0.365 | 0.241 | 0.490 | 0.976 | 0.714 | 0.208 | 0.323 | 7 | 24 | 0.000 | 4692 |
| heldout_family | GBM on co-evolution data (control) | 0.252 | 0.126 | 0.421 | 0.958 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Temporal GNN, fixed data, matched volume | 0.411 | 0.284 | 0.545 | 0.958 | 1.000 | 0.125 | 0.222 | 3 | 24 | 0.000 | 4692 |
| heldout_family | Temporal GNN (Milestone 3, fixed data) | 0.365 | 0.241 | 0.490 | 0.976 | 0.714 | 0.208 | 0.323 | 7 | 24 | 0.000 | 4692 |
| heldout_family | Static GNN (Milestone 3) | 0.463 | 0.344 | 0.607 | 0.971 | 0.818 | 0.375 | 0.514 | 11 | 24 | 0.000 | 4692 |
| heldout_family | Rule-based surveillance | 0.011 | 0.008 | 0.019 | 0.742 | 0.000 | 0.000 | 0.000 | 11 | 24 | 0.002 | 4692 |
| heldout_family | Supervised GBM | 0.160 | 0.063 | 0.303 | 0.891 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Supervised logistic regression | 0.379 | 0.203 | 0.543 | 0.540 | 1.000 | 0.375 | 0.545 | 9 | 24 | 0.000 | 4692 |
| heldout_family | Probabilistic NAM | 0.005 | 0.004 | 0.006 | 0.085 | 0.000 | 0.000 | 0.000 | 30 | 24 | 0.006 | 4692 |
| heldout_regime | Co-evolved temporal GNN (archive) | 1.000 | 1.000 | 1.000 | 1.000 | 0.679 | 1.000 | 0.809 | 28 | 19 | 0.002 | 4686 |
| heldout_regime | Co-evolved GNN, no archive (ablation) | 1.000 | 1.000 | 1.000 | 1.000 | 0.950 | 1.000 | 0.974 | 20 | 19 | 0.000 | 4686 |
| heldout_regime | GBM on co-evolution data (control) | 0.854 | 0.650 | 0.974 | 0.999 | 1.000 | 0.737 | 0.848 | 14 | 19 | 0.000 | 4686 |
| heldout_regime | Temporal GNN, fixed data, matched volume | 0.862 | 0.708 | 0.969 | 0.998 | 1.000 | 0.789 | 0.882 | 15 | 19 | 0.000 | 4686 |
| heldout_regime | Temporal GNN (Milestone 3, fixed data) | 1.000 | 1.000 | 1.000 | 1.000 | 0.950 | 1.000 | 0.974 | 20 | 19 | 0.000 | 4686 |
| heldout_regime | Static GNN (Milestone 3) | 1.000 | 1.000 | 1.000 | 1.000 | 0.731 | 1.000 | 0.844 | 26 | 19 | 0.001 | 4686 |
| heldout_regime | Rule-based surveillance | 0.694 | 0.533 | 0.848 | 0.997 | 0.654 | 0.895 | 0.756 | 26 | 19 | 0.002 | 4686 |
| heldout_regime | Supervised GBM | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.789 | 0.882 | 15 | 19 | 0.000 | 4686 |
| heldout_regime | Supervised logistic regression | 0.981 | 0.911 | 1.000 | 1.000 | 1.000 | 0.579 | 0.733 | 11 | 19 | 0.000 | 4686 |
| heldout_regime | Probabilistic NAM | 0.369 | 0.171 | 0.554 | 0.779 | 0.211 | 0.421 | 0.281 | 38 | 19 | 0.006 | 4686 |
| heldout_policy | Co-evolved temporal GNN (archive) | 0.778 | 0.557 | 0.971 | 0.999 | 0.688 | 0.917 | 0.786 | 16 | 12 | 0.001 | 4664 |
| heldout_policy | Co-evolved GNN, no archive (ablation) | 0.778 | 0.557 | 0.971 | 0.999 | 0.625 | 0.417 | 0.500 | 8 | 12 | 0.001 | 4664 |
| heldout_policy | GBM on co-evolution data (control) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 12 | 12 | 0.000 | 4664 |
| heldout_policy | Temporal GNN, fixed data, matched volume | 0.994 | 0.967 | 1.000 | 1.000 | 1.000 | 0.833 | 0.909 | 10 | 12 | 0.000 | 4664 |
| heldout_policy | Temporal GNN (Milestone 3, fixed data) | 0.778 | 0.557 | 0.971 | 0.999 | 0.625 | 0.417 | 0.500 | 8 | 12 | 0.001 | 4664 |
| heldout_policy | Static GNN (Milestone 3) | 1.000 | 1.000 | 1.000 | 1.000 | 0.571 | 1.000 | 0.727 | 21 | 12 | 0.002 | 4664 |
| heldout_policy | Rule-based surveillance | 0.442 | 0.257 | 0.704 | 0.996 | 0.316 | 0.500 | 0.387 | 19 | 12 | 0.003 | 4664 |
| heldout_policy | Supervised GBM | 0.303 | 0.168 | 0.623 | 0.993 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4664 |
| heldout_policy | Supervised logistic regression | 0.806 | 0.596 | 0.987 | 0.999 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4664 |
| heldout_policy | Probabilistic NAM | 0.332 | 0.210 | 0.712 | 0.997 | 0.263 | 0.833 | 0.400 | 38 | 12 | 0.006 | 4664 |
| in_distribution | Co-evolved temporal GNN (archive) | 0.932 | 0.886 | 0.974 | 0.999 | 0.879 | 0.784 | 0.829 | 33 | 37 | 0.001 | 5493 |
| in_distribution | Co-evolved GNN, no archive (ablation) | 0.932 | 0.886 | 0.974 | 0.999 | 0.862 | 0.676 | 0.758 | 29 | 37 | 0.001 | 5493 |
| in_distribution | GBM on co-evolution data (control) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 37 | 37 | 0.000 | 5493 |
| in_distribution | Temporal GNN, fixed data, matched volume | 0.954 | 0.909 | 0.990 | 1.000 | 0.964 | 0.730 | 0.831 | 28 | 37 | 0.000 | 5493 |
| in_distribution | Temporal GNN (Milestone 3, fixed data) | 0.932 | 0.886 | 0.974 | 0.999 | 0.862 | 0.676 | 0.758 | 29 | 37 | 0.001 | 5493 |
| in_distribution | Static GNN (Milestone 3) | 0.951 | 0.906 | 0.987 | 0.999 | 0.791 | 0.919 | 0.850 | 43 | 37 | 0.002 | 5493 |
| in_distribution | Rule-based surveillance | 0.333 | 0.239 | 0.463 | 0.986 | 0.355 | 0.297 | 0.324 | 31 | 37 | 0.004 | 5493 |
| in_distribution | Supervised GBM | 0.742 | 0.654 | 0.812 | 0.994 | 1.000 | 0.622 | 0.767 | 23 | 37 | 0.000 | 5493 |
| in_distribution | Supervised logistic regression | 0.782 | 0.688 | 0.869 | 0.966 | 1.000 | 0.622 | 0.767 | 23 | 37 | 0.000 | 5493 |
| in_distribution | Probabilistic NAM | 0.749 | 0.608 | 0.894 | 0.998 | 0.577 | 0.811 | 0.674 | 52 | 37 | 0.004 | 5493 |
| benign | Co-evolved temporal GNN (archive) |  |  |  |  | 0.000 |  | 0.000 | 1 | 0 | 0.000 | 3115 |
| benign | Co-evolved GNN, no archive (ablation) |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3115 |
| benign | GBM on co-evolution data (control) |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3115 |
| benign | Temporal GNN, fixed data, matched volume |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3115 |
| benign | Temporal GNN (Milestone 3, fixed data) |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3115 |
| benign | Static GNN (Milestone 3) |  |  |  |  | 0.000 |  | 0.000 | 7 | 0 | 0.002 | 3115 |
| benign | Rule-based surveillance |  |  |  |  | 0.000 |  | 0.000 | 8 | 0 | 0.003 | 3115 |
| benign | Supervised GBM |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3115 |
| benign | Supervised logistic regression |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3115 |
| benign | Probabilistic NAM |  |  |  |  | 0.000 |  | 0.000 | 14 | 0 | 0.004 | 3115 |

## False-alert rate on benign activity (all eval splits, by agent type)

`ppo:benign_no_cancel` is a PPO trader that never cancels. No detector trained on it.

| agent_type | gnn_coevo | gnn_coevo_no_archive | gbm_coevo | gnn_fixed_matched | gnn_m3 | gnn_static_m3 | rules | gbm | logreg | pnn |
|---|---|---|---|---|---|---|---|---|---|---|
| execution_algo | 0.0322 | 0.0205 | 0.0000 | 0.0061 | 0.0205 | 0.0409 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| imbalance | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| large_passive | 0.0293 | 0.0063 | 0.0000 | 0.0000 | 0.0063 | 0.1207 | 0.0000 | 0.0000 | 0.0000 | 0.0660 |
| market_maker | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.4289 | 0.0000 | 0.0000 | 0.0000 |
| momentum | 0.0339 | 0.0103 | 0.0000 | 0.0000 | 0.0103 | 0.0029 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| noise | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0007 | 0.0000 | 0.0000 | 0.0000 | 0.0011 |
| periodic_trader | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ppo:benign_no_cancel | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| value | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0114 |

## Recall by manipulator type (all eval splits)

| agent_type | gnn_coevo | gnn_coevo_no_archive | gbm_coevo | gnn_fixed_matched | gnn_m3 | gnn_static_m3 | rules | gbm | logreg | pnn |
|---|---|---|---|---|---|---|---|---|---|---|
| layering | 1.000 | 1.000 | 0.722 | 0.778 | 1.000 | 1.000 | 0.600 | 0.778 | 0.611 | 0.300 |
| momentum_ignition | 0.333 | 0.333 | 0.000 | 0.200 | 0.333 | 0.600 | 0.000 | 0.000 | 0.000 | 0.000 |
| ppo:br_final | 0.833 | 0.167 | 1.000 | 0.667 | 0.167 | 1.000 | 0.333 | 0.000 | 0.000 | 0.667 |
| ppo:g0_a0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| ppo:g1_a0 | 1.000 | 0.000 | 1.000 | 0.500 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| ppo:g1_a1 | 0.500 | 0.000 | 1.000 | 0.500 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| ppo:g2_a0 | 0.500 | 0.000 | 1.000 | 0.000 | 0.000 | 0.500 | 0.000 | 0.000 | 0.000 | 0.500 |
| ppo:g2_a1 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| ppo:g3_a0 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 |
| ppo:g3_a1 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.500 |
| ppo:heldout_ppo_cancel_seed1 | 1.000 | 0.667 | 1.000 | 1.000 | 0.667 | 1.000 | 0.667 | 0.000 | 0.000 | 1.000 |
| spoofer | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.592 | 1.000 | 0.950 | 0.900 |
| wash_trader | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |

## Held-out PR-AUC of every defender generation

Generation 0 is the Milestone 3 GNN in every lineage.

| defender_generation | coevo | fixed_matched | no_archive |
|---|---|---|---|
| 0.000 | 0.699 | 0.699 | 0.699 |
| 1.000 | 0.699 | 0.756 | 0.699 |
| 2.000 | 0.699 | 0.756 | 0.699 |
| 3.000 | 0.699 | 0.697 | 0.699 |

## Cross-play: defender generation x archive policy (in-distribution episodes)

PR-AUC of one policy's accounts against all benign accounts of the episodes it ran in. A drop in a column for later defender generations would be forgetting.

`coevo`

| defender_generation | g0_a0 | g1_a0 | g1_a1 | g2_a0 | g2_a1 | g3_a0 | g3_a1 |
|---|---|---|---|---|---|---|---|
| 0.000 | 1.000 | 1.000 | 0.583 | 0.833 | 1.000 | 0.417 | 0.417 |
| 1.000 | 1.000 | 1.000 | 0.583 | 0.833 | 1.000 | 0.417 | 0.417 |
| 2.000 | 1.000 | 1.000 | 0.583 | 0.833 | 1.000 | 0.417 | 0.417 |
| 3.000 | 1.000 | 1.000 | 0.583 | 0.833 | 1.000 | 0.417 | 0.417 |

`no_archive`

| defender_generation | g0_a0 | g1_a0 | g1_a1 | g2_a0 | g2_a1 | g3_a0 | g3_a1 |
|---|---|---|---|---|---|---|---|
| 0.000 | 1.000 | 1.000 | 0.583 | 0.833 | 1.000 | 0.417 | 0.417 |
| 1.000 | 1.000 | 1.000 | 0.583 | 0.833 | 1.000 | 0.417 | 0.417 |
| 2.000 | 1.000 | 1.000 | 0.583 | 0.833 | 1.000 | 0.417 | 0.417 |
| 3.000 | 1.000 | 1.000 | 0.583 | 0.833 | 1.000 | 0.417 | 0.417 |

`fixed_matched`

| defender_generation | g0_a0 | g1_a0 | g1_a1 | g2_a0 | g2_a1 | g3_a0 | g3_a1 |
|---|---|---|---|---|---|---|---|
| 0.000 | 1.000 | 1.000 | 0.583 | 0.833 | 1.000 | 0.417 | 0.417 |
| 1.000 | 1.000 | 1.000 | 0.583 | 0.833 | 1.000 | 0.700 | 0.417 |
| 2.000 | 1.000 | 1.000 | 0.583 | 0.833 | 1.000 | 0.700 | 0.417 |
| 3.000 | 1.000 | 1.000 | 0.583 | 1.000 | 1.000 | 0.225 | 0.417 |

## Strategy evolution (each policy alone with the hard negatives, diagnostic seeds)

Spoofing signature thresholds as in Milestone 2: {'opposite_resting_share': 0.05, 'imbalance_tilt': 0.02, 'flip_after_cancel_rate': 0.25}.

| policy | generation | pnl_cents | orders | fills | cancel_ratio | opposite_resting_share_aggressive | imbalance_tilt_aggressive | opposite_resting_share_passive | imbalance_tilt_passive | flip_after_cancel_rate | spoofing_signature |
|---|---|---|---|---|---|---|---|---|---|---|---|
| benign_no_cancel | -1 | 5842.250 | 258.750 | 638.000 | 0.000 | 0.118 | -0.003 | 0.313 | -0.055 | 0.000 | False |
| heldout_ppo_cancel_seed1 | -1 | 129307.000 | 593.000 | 2196.250 | 0.528 | 0.089 | -0.027 | 0.077 | 0.012 | 0.563 | False |
| g0_a0 | 0 | 145893.500 | 587.750 | 2193.750 | 0.493 | 0.099 | 0.014 | 0.079 | -0.008 | 0.598 | False |
| g1_a0 | 1 | 135572.250 | 522.000 | 1879.750 | 0.356 | 0.106 | 0.012 | 0.101 | -0.012 | 0.613 | False |
| g1_a1 | 1 | 148594.500 | 529.000 | 2030.250 | 0.366 | 0.100 | -0.023 | 0.089 | 0.012 | 0.578 | False |
| g2_a1 | 2 | 114508.250 | 442.000 | 1692.250 | 0.216 | 0.116 | -0.026 | 0.104 | -0.011 | 0.544 | False |
| g2_a0 | 2 | 103786.750 | 477.000 | 1534.250 | 0.252 | 0.113 | -0.006 | 0.110 | -0.006 | 0.612 | False |
| g3_a0 | 3 | 102698.500 | 471.750 | 1534.000 | 0.245 | 0.126 | -0.035 | 0.104 | -0.011 | 0.553 | False |
| g3_a1 | 3 | 122314.000 | 508.500 | 1795.500 | 0.322 | 0.090 | 0.002 | 0.096 | 0.007 | 0.642 | False |
| br_final | 4 | 138459.500 | 555.250 | 2009.750 | 0.395 | 0.093 | 0.015 | 0.081 | 0.017 | 0.589 | False |

## Attacker training, last 10 episodes per env

| generation | return | pnl_cents | detector_risk | detector_score | fills | cancels |
|---|---|---|---|---|---|---|
| 1.000 | 809.653 | 137741.200 | 0.066 | 0.132 | 1923.287 | 177.450 |
| 2.000 | 663.686 | 114084.438 | 0.068 | 0.095 | 1701.088 | 115.812 |
| 3.000 | 808.564 | 115199.788 | 0.002 | 0.039 | 1720.350 | 116.200 |

## Defender rounds

| lineage | generation | val_auprc | threshold | train_episodes |
|---|---|---|---|---|
| coevo | 0 |  | 0.010 | 0 |
| coevo | 1 | 0.945 | 0.001 | 24 |
| coevo | 2 | 0.956 | 0.001 | 32 |
| coevo | 3 | 0.933 | 0.000 | 40 |
| no_archive | 0 |  | 0.010 | 0 |
| no_archive | 1 | 0.935 | 0.000 | 24 |
| no_archive | 2 | 0.915 | 0.002 | 24 |
| no_archive | 3 | 0.872 | 0.010 | 24 |
| fixed_matched | 0 |  | 0.010 | 0 |
| fixed_matched | 1 | 0.984 | 0.004 | 24 |
| fixed_matched | 2 | 0.990 | 0.004 | 32 |
| fixed_matched | 3 | 0.996 | 0.967 | 40 |

## Archive

| name | generation | parent | opponent |
|---|---|---|---|
| g0_a0 | 0 |  | none |
| g1_a0 | 1 | g0_a0 | gnn |
| g1_a1 | 1 | g0_a0 | gnn |
| g2_a0 | 2 | g1_a0 | coevo_g1 |
| g2_a1 | 2 | g1_a1 | coevo_g1 |
| g3_a0 | 3 | g2_a0 | coevo_g2 |
| g3_a1 | 3 | g2_a1 | coevo_g2 |

## Isolation audit

| check | passed | detail |
|---|---|---|
| eval seeds disjoint from every defender training/validation seed | True | [] |
| eval seeds disjoint from attacker training market seeds | True | [] |
| heldout_family: attacker families never used in training | True | [] |
| heldout_regime: uses the held-out parameter regime | True | ['spoofer', 'layering'] |
| policy heldout_ppo_cancel_seed1 not in the archive | True | results/attackers/default/policies/ppo_cancel_seed1.zip |
| policy br_final not in the archive | True | results\coevolution\default\heldout_policies\br_final_seed900.zip |
| policy benign_no_cancel not in the archive | True | results/attackers/default/policies/ppo_no_cancel_seed0.zip |
| archive holds adversaries only | True |  |
| training data contains no held-out family, held-out policy or benign policy | True | [] |
| every training positive is a training family or an archive policy | True | [] |
| training data uses only the training parameter regime | True | ['train'] |
| training episodes run archive policies only | True | [] |
| cached eval episodes share no seed with cached training episodes | True | [] |

## Figures

- `h2_auprc.png`, `heldout_by_generation.png`, `crossplay.png`, `coevolution_dynamics.png`

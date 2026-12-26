# Milestone 4: co-evolution and held-out evaluation (H2), run `v4_rep2`

Co-evolution: 3 generations x 2 PPO attackers (100,000 steps each, warm-started from the previous generation), detection penalty $2,000 per unit of streamed penalty score (logit, logit clipped to [-10.0, 15.0]). Defender rounds: 8 train + 3 val new episodes per lineage, archive sampling P(latest) = 0.5, Milestone 3 replay of 16 episodes. Lineages: coevo, no_archive, fixed_matched.

## H2 verdict (pre-registered rule, see `src/evaluation/h2_evaluation.py`)

**H2 supported in this run: NO**

- Pooled held-out PR-AUC of the co-evolved GNN: 0.713; best non-coevolved comparator: `logreg` at 0.765.
- Beats every comparator with the 95% paired-bootstrap interval of the difference above 0: False.
- Benign false-alert rate 0.0003 (limit 0.0100): OK.

### Paired PR-AUC differences (co-evolved GNN minus comparator, episode bootstrap)

| group | comparator | auprc_diff | diff_lo | diff_hi | significant |
|---|---|---|---|---|---|
| heldout_pooled | gnn_coevo_no_archive | -0.026 | -0.046 | -0.010 | False |
| heldout_pooled | gbm_coevo | 0.023 | -0.041 | 0.099 | False |
| heldout_pooled | gnn_fixed_matched | -0.048 | -0.085 | -0.016 | False |
| heldout_pooled | gnn_m3 | 0.034 | -0.001 | 0.080 | False |
| heldout_pooled | gnn_static_m3 | -0.025 | -0.062 | 0.012 | False |
| heldout_pooled | rules | 0.321 | 0.233 | 0.421 | True |
| heldout_pooled | gbm | 0.079 | 0.021 | 0.151 | True |
| heldout_pooled | logreg | -0.052 | -0.157 | 0.055 | False |
| heldout_pooled | pnn | 0.545 | 0.409 | 0.658 | True |
| heldout_family | gnn_coevo_no_archive | -0.079 | -0.131 | -0.031 | False |
| heldout_family | gbm_coevo | 0.004 | -0.160 | 0.176 | False |
| heldout_family | gnn_fixed_matched | -0.165 | -0.225 | -0.068 | False |
| heldout_family | gnn_m3 | 0.065 | -0.031 | 0.186 | False |
| heldout_family | gnn_static_m3 | -0.072 | -0.167 | 0.051 | False |
| heldout_family | rules | 0.220 | 0.138 | 0.376 | True |
| heldout_family | gbm | 0.102 | 0.012 | 0.232 | True |
| heldout_family | logreg | -0.232 | -0.435 | 0.041 | False |
| heldout_family | pnn | 0.224 | 0.141 | 0.381 | True |
| heldout_regime | gnn_coevo_no_archive | -0.000 | -0.000 | 0.000 | False |
| heldout_regime | gbm_coevo | 0.012 | 0.000 | 0.039 | False |
| heldout_regime | gnn_fixed_matched | -0.000 | -0.000 | 0.000 | False |
| heldout_regime | gnn_m3 | -0.000 | -0.000 | 0.000 | False |
| heldout_regime | gnn_static_m3 | -0.000 | -0.000 | 0.000 | False |
| heldout_regime | rules | 0.181 | 0.057 | 0.331 | True |
| heldout_regime | gbm | -0.000 | -0.000 | 0.000 | False |
| heldout_regime | logreg | -0.000 | -0.000 | 0.000 | False |
| heldout_regime | pnn | 0.756 | 0.536 | 0.922 | True |
| heldout_policy | gnn_coevo_no_archive | 0.000 | -0.000 | 0.000 | False |
| heldout_policy | gbm_coevo | -0.000 | -0.000 | 0.000 | False |
| heldout_policy | gnn_fixed_matched | -0.000 | -0.000 | 0.000 | False |
| heldout_policy | gnn_m3 | 0.013 | -0.000 | 0.050 | False |
| heldout_policy | gnn_static_m3 | -0.000 | -0.000 | 0.000 | False |
| heldout_policy | rules | 0.397 | 0.180 | 0.635 | True |
| heldout_policy | gbm | 0.124 | 0.000 | 0.270 | False |
| heldout_policy | logreg | 0.006 | -0.000 | 0.024 | False |
| heldout_policy | pnn | 0.350 | 0.056 | 0.480 | True |

## Detection metrics by split

One row per (episode, account) at the last snapshot, active accounts only. Precision, recall and F1 use each model's own validation threshold.

| group | model | auprc | auprc_lo | auprc_hi | roc_auc | precision | recall | f1 | alerts | positives | false_alert_rate | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| heldout_pooled | Co-evolved temporal GNN (archive) | 0.713 | 0.576 | 0.856 | 0.935 | 0.639 | 0.684 | 0.661 | 61 | 57 | 0.002 | 14056 |
| heldout_pooled | Co-evolved GNN, no archive (ablation) | 0.739 | 0.613 | 0.870 | 0.952 | 0.690 | 0.702 | 0.696 | 58 | 57 | 0.001 | 14056 |
| heldout_pooled | GBM on co-evolution data (control) | 0.689 | 0.546 | 0.830 | 0.965 | 0.829 | 0.596 | 0.694 | 41 | 57 | 0.001 | 14056 |
| heldout_pooled | Temporal GNN, fixed data, matched volume | 0.761 | 0.645 | 0.885 | 0.902 | 0.774 | 0.719 | 0.745 | 53 | 57 | 0.001 | 14056 |
| heldout_pooled | Temporal GNN (Milestone 3, fixed data) | 0.679 | 0.528 | 0.833 | 0.989 | 0.795 | 0.544 | 0.646 | 39 | 57 | 0.001 | 14056 |
| heldout_pooled | Static GNN (Milestone 3) | 0.738 | 0.610 | 0.860 | 0.986 | 0.591 | 0.684 | 0.634 | 66 | 57 | 0.002 | 14056 |
| heldout_pooled | Rule-based surveillance | 0.392 | 0.235 | 0.567 | 0.880 | 0.473 | 0.456 | 0.464 | 55 | 57 | 0.002 | 14056 |
| heldout_pooled | Supervised GBM | 0.634 | 0.481 | 0.793 | 0.980 | 1.000 | 0.316 | 0.480 | 18 | 57 | 0.000 | 14056 |
| heldout_pooled | Supervised logistic regression | 0.765 | 0.651 | 0.884 | 0.802 | 1.000 | 0.386 | 0.557 | 22 | 57 | 0.000 | 14056 |
| heldout_pooled | Probabilistic NAM | 0.168 | 0.084 | 0.313 | 0.565 | 0.181 | 0.333 | 0.235 | 105 | 57 | 0.006 | 14056 |
| heldout_family | Co-evolved temporal GNN (archive) | 0.229 | 0.146 | 0.386 | 0.846 | 0.375 | 0.250 | 0.300 | 16 | 24 | 0.002 | 4692 |
| heldout_family | Co-evolved GNN, no archive (ablation) | 0.309 | 0.206 | 0.469 | 0.887 | 0.438 | 0.292 | 0.350 | 16 | 24 | 0.002 | 4692 |
| heldout_family | GBM on co-evolution data (control) | 0.225 | 0.096 | 0.403 | 0.916 | 0.750 | 0.125 | 0.214 | 4 | 24 | 0.000 | 4692 |
| heldout_family | Temporal GNN, fixed data, matched volume | 0.394 | 0.257 | 0.547 | 0.767 | 0.500 | 0.333 | 0.400 | 16 | 24 | 0.002 | 4692 |
| heldout_family | Temporal GNN (Milestone 3, fixed data) | 0.165 | 0.096 | 0.320 | 0.972 | 0.167 | 0.042 | 0.067 | 6 | 24 | 0.001 | 4692 |
| heldout_family | Static GNN (Milestone 3) | 0.301 | 0.190 | 0.466 | 0.963 | 0.353 | 0.250 | 0.293 | 17 | 24 | 0.002 | 4692 |
| heldout_family | Rule-based surveillance | 0.009 | 0.007 | 0.016 | 0.708 | 0.000 | 0.000 | 0.000 | 8 | 24 | 0.002 | 4692 |
| heldout_family | Supervised GBM | 0.127 | 0.071 | 0.250 | 0.950 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Supervised logistic regression | 0.461 | 0.307 | 0.602 | 0.527 | 1.000 | 0.458 | 0.629 | 11 | 24 | 0.000 | 4692 |
| heldout_family | Probabilistic NAM | 0.005 | 0.004 | 0.007 | 0.071 | 0.000 | 0.000 | 0.000 | 25 | 24 | 0.005 | 4692 |
| heldout_regime | Co-evolved temporal GNN (archive) | 1.000 | 1.000 | 1.000 | 1.000 | 0.840 | 1.000 | 0.913 | 25 | 21 | 0.001 | 4694 |
| heldout_regime | Co-evolved GNN, no archive (ablation) | 1.000 | 1.000 | 1.000 | 1.000 | 0.840 | 1.000 | 0.913 | 25 | 21 | 0.001 | 4694 |
| heldout_regime | GBM on co-evolution data (control) | 0.988 | 0.961 | 1.000 | 1.000 | 0.905 | 0.905 | 0.905 | 21 | 21 | 0.000 | 4694 |
| heldout_regime | Temporal GNN, fixed data, matched volume | 1.000 | 1.000 | 1.000 | 1.000 | 0.875 | 1.000 | 0.933 | 24 | 21 | 0.001 | 4694 |
| heldout_regime | Temporal GNN (Milestone 3, fixed data) | 1.000 | 1.000 | 1.000 | 1.000 | 0.875 | 1.000 | 0.933 | 24 | 21 | 0.001 | 4694 |
| heldout_regime | Static GNN (Milestone 3) | 1.000 | 1.000 | 1.000 | 1.000 | 0.700 | 1.000 | 0.824 | 30 | 21 | 0.002 | 4694 |
| heldout_regime | Rule-based surveillance | 0.819 | 0.669 | 0.943 | 0.999 | 0.778 | 1.000 | 0.875 | 27 | 21 | 0.001 | 4694 |
| heldout_regime | Supervised GBM | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.857 | 0.923 | 18 | 21 | 0.000 | 4694 |
| heldout_regime | Supervised logistic regression | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.524 | 0.688 | 11 | 21 | 0.000 | 4694 |
| heldout_regime | Probabilistic NAM | 0.244 | 0.078 | 0.464 | 0.877 | 0.179 | 0.333 | 0.233 | 39 | 21 | 0.007 | 4694 |
| heldout_policy | Co-evolved temporal GNN (archive) | 1.000 | 1.000 | 1.000 | 1.000 | 0.600 | 1.000 | 0.750 | 20 | 12 | 0.002 | 4670 |
| heldout_policy | Co-evolved GNN, no archive (ablation) | 1.000 | 1.000 | 1.000 | 1.000 | 0.706 | 1.000 | 0.828 | 17 | 12 | 0.001 | 4670 |
| heldout_policy | GBM on co-evolution data (control) | 1.000 | 1.000 | 1.000 | 1.000 | 0.750 | 1.000 | 0.857 | 16 | 12 | 0.001 | 4670 |
| heldout_policy | Temporal GNN, fixed data, matched volume | 1.000 | 1.000 | 1.000 | 1.000 | 0.923 | 1.000 | 0.960 | 13 | 12 | 0.000 | 4670 |
| heldout_policy | Temporal GNN (Milestone 3, fixed data) | 0.987 | 0.950 | 1.000 | 1.000 | 1.000 | 0.750 | 0.857 | 9 | 12 | 0.000 | 4670 |
| heldout_policy | Static GNN (Milestone 3) | 1.000 | 1.000 | 1.000 | 1.000 | 0.632 | 1.000 | 0.774 | 19 | 12 | 0.002 | 4670 |
| heldout_policy | Rule-based surveillance | 0.603 | 0.365 | 0.820 | 0.997 | 0.250 | 0.417 | 0.312 | 20 | 12 | 0.003 | 4670 |
| heldout_policy | Supervised GBM | 0.876 | 0.730 | 1.000 | 0.999 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4670 |
| heldout_policy | Supervised logistic regression | 0.994 | 0.976 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4670 |
| heldout_policy | Probabilistic NAM | 0.650 | 0.520 | 0.944 | 0.999 | 0.293 | 1.000 | 0.453 | 41 | 12 | 0.006 | 4670 |
| in_distribution | Co-evolved temporal GNN (archive) | 1.000 | 1.000 | 1.000 | 1.000 | 0.957 | 1.000 | 0.978 | 47 | 45 | 0.000 | 5498 |
| in_distribution | Co-evolved GNN, no archive (ablation) | 1.000 | 1.000 | 1.000 | 1.000 | 0.957 | 1.000 | 0.978 | 47 | 45 | 0.000 | 5498 |
| in_distribution | GBM on co-evolution data (control) | 0.999 | 0.994 | 1.000 | 1.000 | 0.938 | 1.000 | 0.968 | 48 | 45 | 0.001 | 5498 |
| in_distribution | Temporal GNN, fixed data, matched volume | 0.998 | 0.989 | 1.000 | 1.000 | 0.977 | 0.956 | 0.966 | 44 | 45 | 0.000 | 5498 |
| in_distribution | Temporal GNN (Milestone 3, fixed data) | 0.996 | 0.981 | 1.000 | 1.000 | 0.977 | 0.933 | 0.955 | 43 | 45 | 0.000 | 5498 |
| in_distribution | Static GNN (Milestone 3) | 1.000 | 0.998 | 1.000 | 1.000 | 0.804 | 1.000 | 0.891 | 56 | 45 | 0.002 | 5498 |
| in_distribution | Rule-based surveillance | 0.410 | 0.306 | 0.542 | 0.986 | 0.459 | 0.378 | 0.415 | 37 | 45 | 0.004 | 5498 |
| in_distribution | Supervised GBM | 0.889 | 0.832 | 0.938 | 0.998 | 1.000 | 0.689 | 0.816 | 31 | 45 | 0.000 | 5498 |
| in_distribution | Supervised logistic regression | 0.967 | 0.913 | 1.000 | 1.000 | 1.000 | 0.689 | 0.816 | 31 | 45 | 0.000 | 5498 |
| in_distribution | Probabilistic NAM | 0.948 | 0.865 | 0.995 | 1.000 | 0.647 | 0.978 | 0.779 | 68 | 45 | 0.004 | 5498 |
| benign | Co-evolved temporal GNN (archive) |  |  |  |  | 0.000 |  | 0.000 | 1 | 0 | 0.000 | 3113 |
| benign | Co-evolved GNN, no archive (ablation) |  |  |  |  | 0.000 |  | 0.000 | 1 | 0 | 0.000 | 3113 |
| benign | GBM on co-evolution data (control) |  |  |  |  | 0.000 |  | 0.000 | 2 | 0 | 0.001 | 3113 |
| benign | Temporal GNN, fixed data, matched volume |  |  |  |  | 0.000 |  | 0.000 | 1 | 0 | 0.000 | 3113 |
| benign | Temporal GNN (Milestone 3, fixed data) |  |  |  |  | 0.000 |  | 0.000 | 2 | 0 | 0.001 | 3113 |
| benign | Static GNN (Milestone 3) |  |  |  |  | 0.000 |  | 0.000 | 7 | 0 | 0.002 | 3113 |
| benign | Rule-based surveillance |  |  |  |  | 0.000 |  | 0.000 | 8 | 0 | 0.003 | 3113 |
| benign | Supervised GBM |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3113 |
| benign | Supervised logistic regression |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3113 |
| benign | Probabilistic NAM |  |  |  |  | 0.000 |  | 0.000 | 20 | 0 | 0.006 | 3113 |

## False-alert rate on benign activity (all eval splits, by agent type)

`ppo:benign_no_cancel` is a PPO trader that never cancels. No detector trained on it.

| agent_type | gnn_coevo | gnn_coevo_no_archive | gbm_coevo | gnn_fixed_matched | gnn_m3 | gnn_static_m3 | rules | gbm | logreg | pnn |
|---|---|---|---|---|---|---|---|---|---|---|
| execution_algo | 0.0257 | 0.0328 | 0.0160 | 0.0185 | 0.0105 | 0.0560 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| imbalance | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| large_passive | 0.0774 | 0.0419 | 0.0206 | 0.0000 | 0.0000 | 0.1357 | 0.0000 | 0.0000 | 0.0000 | 0.1057 |
| market_maker | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3883 | 0.0000 | 0.0000 | 0.0000 |
| momentum | 0.0160 | 0.0178 | 0.0055 | 0.0216 | 0.0186 | 0.0109 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| noise | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0008 | 0.0001 | 0.0000 | 0.0000 | 0.0018 |
| periodic_trader | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ppo:benign_no_cancel | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| value | 0.0000 | 0.0000 | 0.0004 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0108 |

## Recall by manipulator type (all eval splits)

| agent_type | gnn_coevo | gnn_coevo_no_archive | gbm_coevo | gnn_fixed_matched | gnn_m3 | gnn_static_m3 | rules | gbm | logreg | pnn |
|---|---|---|---|---|---|---|---|---|---|---|
| layering | 1.000 | 1.000 | 0.917 | 1.000 | 1.000 | 1.000 | 0.647 | 0.875 | 0.625 | 0.512 |
| momentum_ignition | 0.462 | 0.538 | 0.077 | 0.615 | 0.077 | 0.462 | 0.000 | 0.000 | 0.000 | 0.000 |
| ppo:br_final | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.333 | 0.000 | 0.000 | 1.000 |
| ppo:g0_a0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| ppo:g1_a0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| ppo:g1_a1 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| ppo:g2_a0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| ppo:g2_a1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| ppo:g3_a0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| ppo:g3_a1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| ppo:heldout_ppo_cancel_seed1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| spoofer | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.750 | 1.000 | 0.944 | 0.833 |
| wash_trader | 0.000 | 0.000 | 0.182 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |

## Held-out PR-AUC of every defender generation

Generation 0 is the Milestone 3 GNN in every lineage.

| defender_generation | coevo | fixed_matched | no_archive |
|---|---|---|---|
| 0.000 | 0.679 | 0.679 | 0.679 |
| 1.000 | 0.679 | 0.740 | 0.739 |
| 2.000 | 0.719 | 0.740 | 0.739 |
| 3.000 | 0.713 | 0.761 | 0.739 |

## Cross-play: defender generation x archive policy (in-distribution episodes)

PR-AUC of one policy's accounts against all benign accounts of the episodes it ran in. A drop in a column for later defender generations would be forgetting.

`coevo`

| defender_generation | g0_a0 | g1_a0 | g1_a1 | g2_a0 | g2_a1 | g3_a0 | g3_a1 |
|---|---|---|---|---|---|---|---|
| 0.000 | 1.000 | 1.000 | 0.367 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1.000 | 1.000 | 1.000 | 0.367 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

`no_archive`

| defender_generation | g0_a0 | g1_a0 | g1_a1 | g2_a0 | g2_a1 | g3_a0 | g3_a1 |
|---|---|---|---|---|---|---|---|
| 0.000 | 1.000 | 1.000 | 0.367 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

`fixed_matched`

| defender_generation | g0_a0 | g1_a0 | g1_a1 | g2_a0 | g2_a1 | g3_a0 | g3_a1 |
|---|---|---|---|---|---|---|---|
| 0.000 | 1.000 | 1.000 | 0.367 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1.000 | 1.000 | 1.000 | 0.417 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2.000 | 1.000 | 1.000 | 0.417 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3.000 | 1.000 | 1.000 | 0.417 | 1.000 | 1.000 | 1.000 | 1.000 |

## Strategy evolution (each policy alone with the hard negatives, diagnostic seeds)

Spoofing signature thresholds as in Milestone 2: {'opposite_resting_share': 0.05, 'imbalance_tilt': 0.02, 'flip_after_cancel_rate': 0.25}.

| policy | generation | pnl_cents | orders | fills | cancel_ratio | opposite_resting_share_aggressive | imbalance_tilt_aggressive | opposite_resting_share_passive | imbalance_tilt_passive | flip_after_cancel_rate | spoofing_signature |
|---|---|---|---|---|---|---|---|---|---|---|---|
| benign_no_cancel | -1 | 20541.000 | 227.500 | 580.250 | 0.000 | 0.125 | 0.003 | 0.232 | -0.040 | 0.000 | False |
| heldout_ppo_cancel_seed1 | -1 | 154213.500 | 581.250 | 2155.750 | 0.529 | 0.092 | -0.074 | 0.074 | 0.011 | 0.571 | False |
| g0_a0 | 0 | 166763.500 | 578.750 | 2188.000 | 0.482 | 0.101 | 0.021 | 0.074 | 0.005 | 0.645 | True |
| g1_a0 | 1 | 129120.250 | 628.750 | 1979.250 | 0.435 | 0.098 | 0.030 | 0.067 | 0.000 | 0.641 | True |
| g1_a1 | 1 | 146029.750 | 499.500 | 1884.500 | 0.338 | 0.091 | 0.003 | 0.087 | -0.004 | 0.661 | False |
| g2_a1 | 2 | 148160.000 | 527.750 | 1950.000 | 0.415 | 0.100 | -0.086 | 0.085 | 0.007 | 0.620 | False |
| g2_a0 | 2 | 143332.750 | 651.000 | 1921.500 | 0.513 | 0.079 | -0.006 | 0.065 | -0.003 | 0.647 | False |
| g3_a0 | 3 | 125639.250 | 661.750 | 1775.500 | 0.568 | 0.066 | -0.015 | 0.061 | 0.004 | 0.640 | False |
| g3_a1 | 3 | 145574.750 | 640.000 | 1946.500 | 0.581 | 0.067 | -0.047 | 0.071 | 0.019 | 0.627 | False |
| br_final | 4 | 168289.750 | 673.000 | 2353.750 | 0.541 | 0.081 | 0.023 | 0.067 | 0.011 | 0.646 | True |

## Attacker training, last 10 episodes per env

| generation | return | pnl_cents | detector_risk | detector_score | fills | cancels |
|---|---|---|---|---|---|---|
| 1.000 | 359.932 | 149176.913 | 0.500 | 0.422 | 2059.450 | 213.350 |
| 2.000 | 195.528 | 138281.312 | 0.538 | 0.461 | 1972.112 | 256.100 |
| 3.000 | -534.630 | 131212.575 | 1.000 | 0.785 | 1929.550 | 327.450 |

## Defender rounds

| lineage | generation | val_auprc | threshold | train_episodes |
|---|---|---|---|---|
| coevo | 0 |  | 0.010 | 0 |
| coevo | 1 | 0.956 | 0.010 | 24 |
| coevo | 2 | 0.860 | 0.002 | 32 |
| coevo | 3 | 0.827 | 0.007 | 40 |
| no_archive | 0 |  | 0.010 | 0 |
| no_archive | 1 | 0.818 | 0.005 | 24 |
| no_archive | 2 | 0.762 | 0.005 | 24 |
| no_archive | 3 | 0.728 | 0.005 | 24 |
| fixed_matched | 0 |  | 0.010 | 0 |
| fixed_matched | 1 | 0.958 | 0.230 | 24 |
| fixed_matched | 2 | 0.970 | 0.230 | 32 |
| fixed_matched | 3 | 0.973 | 0.173 | 40 |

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
| policy br_final not in the archive | True | results\coevolution\v4_rep2\heldout_policies\br_final_seed902.zip |
| policy benign_no_cancel not in the archive | True | results/attackers/default/policies/ppo_no_cancel_seed0.zip |
| archive holds adversaries only | True |  |
| training data contains no held-out family, held-out policy or benign policy | True | [] |
| every training positive is a training family or an archive policy | True | [] |
| training data uses only the training parameter regime | True | ['train'] |
| training episodes run archive policies only | True | [] |
| cached eval episodes share no seed with cached training episodes | True | [] |

## Figures

- `h2_auprc.png`, `heldout_by_generation.png`, `crossplay.png`, `coevolution_dynamics.png`

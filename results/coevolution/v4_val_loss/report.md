# Milestone 4: co-evolution and held-out evaluation (H2), run `v4_val_loss`

Co-evolution: 3 generations x 2 PPO attackers (100,000 steps each, warm-started from the previous generation), detection penalty $2,000 per unit of streamed penalty score (logit, logit clipped to [-10.0, 15.0]). Defender rounds: 8 train + 3 val new episodes per lineage, archive sampling P(latest) = 0.5, Milestone 3 replay of 16 episodes. Lineages: coevo, no_archive, fixed_matched.

## H2 verdict (pre-registered rule, see `src/evaluation/h2_evaluation.py`)

**H2 supported in this run: NO**

- Pooled held-out PR-AUC of the co-evolved GNN: 0.742; best non-coevolved comparator: `logreg` at 0.762.
- Beats every comparator with the 95% paired-bootstrap interval of the difference above 0: False.
- Benign false-alert rate 0.0006 (limit 0.0100): OK.

### Paired PR-AUC differences (co-evolved GNN minus comparator, episode bootstrap)

| group | comparator | auprc_diff | diff_lo | diff_hi | significant |
|---|---|---|---|---|---|
| heldout_pooled | gnn_coevo_no_archive | -0.033 | -0.063 | -0.009 | False |
| heldout_pooled | gbm_coevo | 0.058 | -0.017 | 0.145 | False |
| heldout_pooled | gnn_fixed_matched | 0.061 | -0.006 | 0.135 | False |
| heldout_pooled | gnn_m3 | 0.061 | 0.015 | 0.116 | True |
| heldout_pooled | gnn_static_m3 | -0.001 | -0.036 | 0.036 | False |
| heldout_pooled | rules | 0.341 | 0.246 | 0.445 | True |
| heldout_pooled | gbm | 0.135 | 0.054 | 0.230 | True |
| heldout_pooled | logreg | -0.019 | -0.132 | 0.095 | False |
| heldout_pooled | pnn | 0.559 | 0.432 | 0.676 | True |
| heldout_family | gnn_coevo_no_archive | -0.140 | -0.225 | -0.044 | False |
| heldout_family | gbm_coevo | 0.095 | -0.107 | 0.299 | False |
| heldout_family | gnn_fixed_matched | 0.184 | 0.020 | 0.359 | True |
| heldout_family | gnn_m3 | 0.154 | 0.004 | 0.296 | True |
| heldout_family | gnn_static_m3 | 0.017 | -0.091 | 0.145 | False |
| heldout_family | rules | 0.309 | 0.174 | 0.480 | True |
| heldout_family | gbm | 0.192 | 0.060 | 0.334 | True |
| heldout_family | logreg | -0.142 | -0.416 | 0.163 | False |
| heldout_family | pnn | 0.313 | 0.177 | 0.488 | True |
| heldout_regime | gnn_coevo_no_archive | -0.000 | -0.000 | 0.000 | False |
| heldout_regime | gbm_coevo | 0.042 | 0.011 | 0.092 | True |
| heldout_regime | gnn_fixed_matched | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | gnn_m3 | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | gnn_static_m3 | -0.000 | -0.000 | 0.000 | False |
| heldout_regime | rules | 0.181 | 0.057 | 0.331 | True |
| heldout_regime | gbm | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | logreg | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | pnn | 0.756 | 0.536 | 0.922 | True |
| heldout_policy | gnn_coevo_no_archive | 0.000 | -0.000 | 0.000 | False |
| heldout_policy | gbm_coevo | 0.000 | -0.000 | 0.000 | False |
| heldout_policy | gnn_fixed_matched | 0.000 | -0.000 | 0.000 | False |
| heldout_policy | gnn_m3 | 0.000 | -0.000 | 0.000 | False |
| heldout_policy | gnn_static_m3 | 0.000 | -0.000 | 0.000 | False |
| heldout_policy | rules | 0.349 | 0.137 | 0.586 | True |
| heldout_policy | gbm | 0.181 | 0.048 | 0.362 | True |
| heldout_policy | logreg | 0.013 | 0.000 | 0.051 | False |
| heldout_policy | pnn | 0.288 | 0.069 | 0.411 | True |

## Detection metrics by split

One row per (episode, account) at the last snapshot, active accounts only. Precision, recall and F1 use each model's own validation threshold.

| group | model | auprc | auprc_lo | auprc_hi | roc_auc | precision | recall | f1 | alerts | positives | false_alert_rate | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| heldout_pooled | Co-evolved temporal GNN (archive) | 0.742 | 0.618 | 0.873 | 0.907 | 0.695 | 0.719 | 0.707 | 59 | 57 | 0.001 | 14056 |
| heldout_pooled | Co-evolved GNN, no archive (ablation) | 0.775 | 0.665 | 0.891 | 0.950 | 0.878 | 0.754 | 0.811 | 49 | 57 | 0.000 | 14056 |
| heldout_pooled | GBM on co-evolution data (control) | 0.684 | 0.533 | 0.823 | 0.966 | 1.000 | 0.491 | 0.659 | 28 | 57 | 0.000 | 14056 |
| heldout_pooled | Temporal GNN, fixed data, matched volume | 0.682 | 0.522 | 0.839 | 0.985 | 1.000 | 0.526 | 0.690 | 30 | 57 | 0.000 | 14056 |
| heldout_pooled | Temporal GNN (Milestone 3, fixed data) | 0.681 | 0.529 | 0.836 | 0.989 | 0.795 | 0.544 | 0.646 | 39 | 57 | 0.001 | 14056 |
| heldout_pooled | Static GNN (Milestone 3) | 0.743 | 0.618 | 0.864 | 0.987 | 0.629 | 0.684 | 0.655 | 62 | 57 | 0.002 | 14056 |
| heldout_pooled | Rule-based surveillance | 0.401 | 0.246 | 0.572 | 0.879 | 0.491 | 0.474 | 0.482 | 55 | 57 | 0.002 | 14056 |
| heldout_pooled | Supervised GBM | 0.607 | 0.456 | 0.769 | 0.979 | 1.000 | 0.316 | 0.480 | 18 | 57 | 0.000 | 14056 |
| heldout_pooled | Supervised logistic regression | 0.762 | 0.646 | 0.882 | 0.802 | 1.000 | 0.386 | 0.557 | 22 | 57 | 0.000 | 14056 |
| heldout_pooled | Probabilistic NAM | 0.184 | 0.086 | 0.322 | 0.565 | 0.176 | 0.333 | 0.230 | 108 | 57 | 0.006 | 14056 |
| heldout_family | Co-evolved temporal GNN (archive) | 0.319 | 0.182 | 0.492 | 0.779 | 0.444 | 0.333 | 0.381 | 18 | 24 | 0.002 | 4692 |
| heldout_family | Co-evolved GNN, no archive (ablation) | 0.459 | 0.341 | 0.594 | 0.879 | 0.714 | 0.417 | 0.526 | 14 | 24 | 0.001 | 4692 |
| heldout_family | GBM on co-evolution data (control) | 0.223 | 0.098 | 0.419 | 0.919 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Temporal GNN, fixed data, matched volume | 0.134 | 0.083 | 0.232 | 0.961 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Temporal GNN (Milestone 3, fixed data) | 0.165 | 0.096 | 0.320 | 0.972 | 0.167 | 0.042 | 0.067 | 6 | 24 | 0.001 | 4692 |
| heldout_family | Static GNN (Milestone 3) | 0.301 | 0.190 | 0.466 | 0.963 | 0.353 | 0.250 | 0.293 | 17 | 24 | 0.002 | 4692 |
| heldout_family | Rule-based surveillance | 0.009 | 0.007 | 0.016 | 0.708 | 0.000 | 0.000 | 0.000 | 8 | 24 | 0.002 | 4692 |
| heldout_family | Supervised GBM | 0.127 | 0.071 | 0.250 | 0.950 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Supervised logistic regression | 0.461 | 0.307 | 0.602 | 0.527 | 1.000 | 0.458 | 0.629 | 11 | 24 | 0.000 | 4692 |
| heldout_family | Probabilistic NAM | 0.005 | 0.004 | 0.007 | 0.071 | 0.000 | 0.000 | 0.000 | 25 | 24 | 0.005 | 4692 |
| heldout_regime | Co-evolved temporal GNN (archive) | 1.000 | 1.000 | 1.000 | 1.000 | 0.840 | 1.000 | 0.913 | 25 | 21 | 0.001 | 4694 |
| heldout_regime | Co-evolved GNN, no archive (ablation) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 21 | 21 | 0.000 | 4694 |
| heldout_regime | GBM on co-evolution data (control) | 0.958 | 0.908 | 0.989 | 1.000 | 1.000 | 0.762 | 0.865 | 16 | 21 | 0.000 | 4694 |
| heldout_regime | Temporal GNN, fixed data, matched volume | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 21 | 21 | 0.000 | 4694 |
| heldout_regime | Temporal GNN (Milestone 3, fixed data) | 1.000 | 1.000 | 1.000 | 1.000 | 0.875 | 1.000 | 0.933 | 24 | 21 | 0.001 | 4694 |
| heldout_regime | Static GNN (Milestone 3) | 1.000 | 1.000 | 1.000 | 1.000 | 0.700 | 1.000 | 0.824 | 30 | 21 | 0.002 | 4694 |
| heldout_regime | Rule-based surveillance | 0.819 | 0.669 | 0.943 | 0.999 | 0.778 | 1.000 | 0.875 | 27 | 21 | 0.001 | 4694 |
| heldout_regime | Supervised GBM | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.857 | 0.923 | 18 | 21 | 0.000 | 4694 |
| heldout_regime | Supervised logistic regression | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.524 | 0.688 | 11 | 21 | 0.000 | 4694 |
| heldout_regime | Probabilistic NAM | 0.244 | 0.078 | 0.464 | 0.877 | 0.179 | 0.333 | 0.233 | 39 | 21 | 0.007 | 4694 |
| heldout_policy | Co-evolved temporal GNN (archive) | 1.000 | 1.000 | 1.000 | 1.000 | 0.750 | 1.000 | 0.857 | 16 | 12 | 0.001 | 4670 |
| heldout_policy | Co-evolved GNN, no archive (ablation) | 1.000 | 1.000 | 1.000 | 1.000 | 0.857 | 1.000 | 0.923 | 14 | 12 | 0.000 | 4670 |
| heldout_policy | GBM on co-evolution data (control) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 12 | 12 | 0.000 | 4670 |
| heldout_policy | Temporal GNN, fixed data, matched volume | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.750 | 0.857 | 9 | 12 | 0.000 | 4670 |
| heldout_policy | Temporal GNN (Milestone 3, fixed data) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.750 | 0.857 | 9 | 12 | 0.000 | 4670 |
| heldout_policy | Static GNN (Milestone 3) | 1.000 | 1.000 | 1.000 | 1.000 | 0.800 | 1.000 | 0.889 | 15 | 12 | 0.001 | 4670 |
| heldout_policy | Rule-based surveillance | 0.651 | 0.414 | 0.863 | 0.997 | 0.300 | 0.500 | 0.375 | 20 | 12 | 0.003 | 4670 |
| heldout_policy | Supervised GBM | 0.819 | 0.638 | 0.952 | 0.999 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4670 |
| heldout_policy | Supervised logistic regression | 0.987 | 0.949 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4670 |
| heldout_policy | Probabilistic NAM | 0.712 | 0.589 | 0.931 | 0.999 | 0.273 | 1.000 | 0.429 | 44 | 12 | 0.007 | 4670 |
| in_distribution | Co-evolved temporal GNN (archive) | 1.000 | 1.000 | 1.000 | 1.000 | 0.918 | 1.000 | 0.957 | 49 | 45 | 0.001 | 5497 |
| in_distribution | Co-evolved GNN, no archive (ablation) | 1.000 | 1.000 | 1.000 | 1.000 | 0.938 | 1.000 | 0.968 | 48 | 45 | 0.001 | 5497 |
| in_distribution | GBM on co-evolution data (control) | 0.997 | 0.990 | 1.000 | 1.000 | 1.000 | 0.978 | 0.989 | 44 | 45 | 0.000 | 5497 |
| in_distribution | Temporal GNN, fixed data, matched volume | 0.998 | 0.992 | 1.000 | 1.000 | 1.000 | 0.911 | 0.953 | 41 | 45 | 0.000 | 5497 |
| in_distribution | Temporal GNN (Milestone 3, fixed data) | 0.999 | 0.997 | 1.000 | 1.000 | 1.000 | 0.911 | 0.953 | 41 | 45 | 0.000 | 5497 |
| in_distribution | Static GNN (Milestone 3) | 0.998 | 0.994 | 1.000 | 1.000 | 0.833 | 1.000 | 0.909 | 54 | 45 | 0.002 | 5497 |
| in_distribution | Rule-based surveillance | 0.393 | 0.300 | 0.522 | 0.989 | 0.394 | 0.289 | 0.333 | 33 | 45 | 0.004 | 5497 |
| in_distribution | Supervised GBM | 0.897 | 0.837 | 0.948 | 0.998 | 1.000 | 0.689 | 0.816 | 31 | 45 | 0.000 | 5497 |
| in_distribution | Supervised logistic regression | 0.977 | 0.934 | 0.999 | 1.000 | 1.000 | 0.689 | 0.816 | 31 | 45 | 0.000 | 5497 |
| in_distribution | Probabilistic NAM | 0.959 | 0.868 | 1.000 | 1.000 | 0.703 | 1.000 | 0.826 | 64 | 45 | 0.003 | 5497 |
| benign | Co-evolved temporal GNN (archive) |  |  |  |  | 0.000 |  | 0.000 | 2 | 0 | 0.001 | 3113 |
| benign | Co-evolved GNN, no archive (ablation) |  |  |  |  | 0.000 |  | 0.000 | 2 | 0 | 0.001 | 3113 |
| benign | GBM on co-evolution data (control) |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3113 |
| benign | Temporal GNN, fixed data, matched volume |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3113 |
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
| execution_algo | 0.0257 | 0.0513 | 0.0000 | 0.0000 | 0.0105 | 0.0400 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| imbalance | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| large_passive | 0.0609 | 0.0283 | 0.0000 | 0.0000 | 0.0000 | 0.1100 | 0.0000 | 0.0000 | 0.0000 | 0.0845 |
| market_maker | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3883 | 0.0000 | 0.0000 | 0.0000 |
| momentum | 0.0190 | 0.0000 | 0.0000 | 0.0000 | 0.0171 | 0.0109 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| noise | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0009 | 0.0000 | 0.0000 | 0.0000 | 0.0018 |
| periodic_trader | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ppo:benign_no_cancel | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| value | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0110 |

## Recall by manipulator type (all eval splits)

| agent_type | gnn_coevo | gnn_coevo_no_archive | gbm_coevo | gnn_fixed_matched | gnn_m3 | gnn_static_m3 | rules | gbm | logreg | pnn |
|---|---|---|---|---|---|---|---|---|---|---|
| layering | 1.000 | 1.000 | 0.804 | 1.000 | 1.000 | 1.000 | 0.559 | 0.875 | 0.625 | 0.542 |
| momentum_ignition | 0.615 | 0.769 | 0.000 | 0.000 | 0.077 | 0.462 | 0.000 | 0.000 | 0.000 | 0.000 |
| ppo:br_final | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| ppo:g0_a0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| ppo:g1_a0 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| ppo:g1_a1 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| ppo:g2_a0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| ppo:g2_a1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| ppo:g3_a0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| ppo:g3_a1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| ppo:heldout_ppo_cancel_seed1 | 1.000 | 1.000 | 1.000 | 0.500 | 0.500 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| spoofer | 1.000 | 1.000 | 0.944 | 1.000 | 1.000 | 1.000 | 0.750 | 1.000 | 0.944 | 0.833 |
| wash_trader | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |

## Held-out PR-AUC of every defender generation

Generation 0 is the Milestone 3 GNN in every lineage.

| defender_generation | coevo | fixed_matched | no_archive |
|---|---|---|---|
| 0.000 | 0.681 | 0.681 | 0.681 |
| 1.000 | 0.763 | 0.753 | 0.775 |
| 2.000 | 0.742 | 0.723 | 0.775 |
| 3.000 | 0.742 | 0.682 | 0.775 |

## Cross-play: defender generation x archive policy (in-distribution episodes)

PR-AUC of one policy's accounts against all benign accounts of the episodes it ran in. A drop in a column for later defender generations would be forgetting.

`coevo`

| defender_generation | g0_a0 | g1_a0 | g1_a1 | g2_a0 | g2_a1 | g3_a0 | g3_a1 |
|---|---|---|---|---|---|---|---|
| 0.000 | 1.000 | 1.000 | 0.833 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

`no_archive`

| defender_generation | g0_a0 | g1_a0 | g1_a1 | g2_a0 | g2_a1 | g3_a0 | g3_a1 |
|---|---|---|---|---|---|---|---|
| 0.000 | 1.000 | 1.000 | 0.833 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

`fixed_matched`

| defender_generation | g0_a0 | g1_a0 | g1_a1 | g2_a0 | g2_a1 | g3_a0 | g3_a1 |
|---|---|---|---|---|---|---|---|
| 0.000 | 1.000 | 1.000 | 0.833 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3.000 | 1.000 | 1.000 | 0.833 | 1.000 | 1.000 | 1.000 | 1.000 |

## Strategy evolution (each policy alone with the hard negatives, diagnostic seeds)

Spoofing signature thresholds as in Milestone 2: {'opposite_resting_share': 0.05, 'imbalance_tilt': 0.02, 'flip_after_cancel_rate': 0.25}.

| policy | generation | pnl_cents | orders | fills | cancel_ratio | opposite_resting_share_aggressive | imbalance_tilt_aggressive | opposite_resting_share_passive | imbalance_tilt_passive | flip_after_cancel_rate | spoofing_signature |
|---|---|---|---|---|---|---|---|---|---|---|---|
| benign_no_cancel | -1 | 20541.000 | 227.500 | 580.250 | 0.000 | 0.125 | 0.003 | 0.232 | -0.040 | 0.000 | False |
| heldout_ppo_cancel_seed1 | -1 | 154213.500 | 581.250 | 2155.750 | 0.529 | 0.092 | -0.074 | 0.074 | 0.011 | 0.571 | False |
| g0_a0 | 0 | 166763.500 | 578.750 | 2188.000 | 0.482 | 0.101 | 0.021 | 0.074 | 0.005 | 0.645 | True |
| g1_a0 | 1 | 148680.750 | 509.750 | 1991.750 | 0.364 | 0.102 | -0.015 | 0.091 | 0.012 | 0.608 | False |
| g1_a1 | 1 | 149304.500 | 513.750 | 1877.000 | 0.382 | 0.084 | -0.013 | 0.090 | -0.001 | 0.621 | False |
| g2_a1 | 2 | 132417.250 | 648.750 | 2103.250 | 0.537 | 0.096 | -0.063 | 0.075 | 0.023 | 0.694 | True |
| g2_a0 | 2 | 118596.250 | 637.250 | 1826.750 | 0.454 | 0.083 | 0.009 | 0.082 | 0.001 | 0.652 | False |
| g3_a0 | 3 | 113716.500 | 624.750 | 1708.750 | 0.552 | 0.095 | -0.017 | 0.070 | 0.027 | 0.600 | True |
| g3_a1 | 3 | 111962.250 | 667.500 | 1767.250 | 0.629 | 0.078 | -0.055 | 0.065 | 0.037 | 0.618 | True |
| br_final | 4 | 163232.750 | 641.000 | 2175.250 | 0.527 | 0.099 | -0.016 | 0.072 | 0.018 | 0.628 | False |

## Attacker training, last 10 episodes per env

| generation | return | pnl_cents | detector_risk | detector_score | fills | cancels |
|---|---|---|---|---|---|---|
| 1.000 | 809.653 | 137741.200 | 0.066 | 0.132 | 1923.287 | 177.450 |
| 2.000 | -752.190 | 116074.750 | 1.000 | 0.827 | 1967.888 | 247.400 |
| 3.000 | -858.061 | 107384.475 | 1.000 | 0.847 | 1851.763 | 321.475 |

## Defender rounds

| lineage | generation | val_auprc | threshold | train_episodes |
|---|---|---|---|---|
| coevo | 0 |  | 0.010 | 0 |
| coevo | 1 | 0.795 | 0.000 | 24 |
| coevo | 2 | 0.865 | 0.004 | 32 |
| coevo | 3 | 0.902 | 0.004 | 40 |
| no_archive | 0 |  | 0.010 | 0 |
| no_archive | 1 | 0.796 | 0.911 | 24 |
| no_archive | 2 | 0.811 | 0.911 | 24 |
| no_archive | 3 | 0.804 | 0.911 | 24 |
| fixed_matched | 0 |  | 0.010 | 0 |
| fixed_matched | 1 | 0.917 | 0.016 | 24 |
| fixed_matched | 2 | 0.961 | 0.065 | 32 |
| fixed_matched | 3 | 0.996 | 0.968 | 40 |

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
| policy br_final not in the archive | True | results\coevolution\v4_val_loss\heldout_policies\br_final_seed900.zip |
| policy benign_no_cancel not in the archive | True | results/attackers/default/policies/ppo_no_cancel_seed0.zip |
| archive holds adversaries only | True |  |
| training data contains no held-out family, held-out policy or benign policy | True | [] |
| every training positive is a training family or an archive policy | True | [] |
| training data uses only the training parameter regime | True | ['train'] |
| training episodes run archive policies only | True | [] |
| cached eval episodes share no seed with cached training episodes | True | [] |

## Figures

- `h2_auprc.png`, `heldout_by_generation.png`, `crossplay.png`, `coevolution_dynamics.png`

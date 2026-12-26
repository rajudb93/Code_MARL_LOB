# Milestone 4: co-evolution and held-out evaluation (H2), run `v4_rep1`

Co-evolution: 3 generations x 2 PPO attackers (100,000 steps each, warm-started from the previous generation), detection penalty $2,000 per unit of streamed penalty score (logit, logit clipped to [-10.0, 15.0]). Defender rounds: 8 train + 3 val new episodes per lineage, archive sampling P(latest) = 0.5, Milestone 3 replay of 16 episodes. Lineages: coevo, no_archive, fixed_matched.

## H2 verdict (pre-registered rule, see `src/evaluation/h2_evaluation.py`)

**H2 supported in this run: NO**

- Pooled held-out PR-AUC of the co-evolved GNN: 0.783; best non-coevolved comparator: `logreg` at 0.763.
- Beats every comparator with the 95% paired-bootstrap interval of the difference above 0: False.
- Benign false-alert rate 0.0006 (limit 0.0100): OK.

### Paired PR-AUC differences (co-evolved GNN minus comparator, episode bootstrap)

| group | comparator | auprc_diff | diff_lo | diff_hi | significant |
|---|---|---|---|---|---|
| heldout_pooled | gnn_coevo_no_archive | 0.002 | -0.005 | 0.005 | False |
| heldout_pooled | gbm_coevo | 0.046 | 0.007 | 0.097 | True |
| heldout_pooled | gnn_fixed_matched | 0.104 | 0.042 | 0.171 | True |
| heldout_pooled | gnn_m3 | 0.104 | 0.042 | 0.171 | True |
| heldout_pooled | gnn_static_m3 | 0.041 | -0.006 | 0.094 | False |
| heldout_pooled | rules | 0.377 | 0.276 | 0.490 | True |
| heldout_pooled | gbm | 0.162 | 0.077 | 0.266 | True |
| heldout_pooled | logreg | 0.020 | -0.096 | 0.139 | False |
| heldout_pooled | pnn | 0.590 | 0.460 | 0.704 | True |
| heldout_family | gnn_coevo_no_archive | -0.000 | -0.033 | 0.011 | False |
| heldout_family | gbm_coevo | 0.138 | 0.014 | 0.266 | True |
| heldout_family | gnn_fixed_matched | 0.304 | 0.159 | 0.401 | True |
| heldout_family | gnn_m3 | 0.304 | 0.159 | 0.401 | True |
| heldout_family | gnn_static_m3 | 0.167 | 0.023 | 0.303 | True |
| heldout_family | rules | 0.459 | 0.343 | 0.595 | True |
| heldout_family | gbm | 0.342 | 0.194 | 0.478 | True |
| heldout_family | logreg | 0.008 | -0.238 | 0.299 | False |
| heldout_family | pnn | 0.463 | 0.347 | 0.601 | True |
| heldout_regime | gnn_coevo_no_archive | -0.000 | -0.000 | 0.000 | False |
| heldout_regime | gbm_coevo | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | gnn_fixed_matched | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | gnn_m3 | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | gnn_static_m3 | -0.000 | -0.000 | 0.000 | False |
| heldout_regime | rules | 0.181 | 0.057 | 0.331 | True |
| heldout_regime | gbm | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | logreg | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | pnn | 0.756 | 0.536 | 0.922 | True |
| heldout_policy | gnn_coevo_no_archive | -0.000 | -0.000 | 0.000 | False |
| heldout_policy | gbm_coevo | -0.000 | -0.000 | 0.000 | False |
| heldout_policy | gnn_fixed_matched | 0.021 | 0.000 | 0.068 | False |
| heldout_policy | gnn_m3 | 0.021 | 0.000 | 0.068 | False |
| heldout_policy | gnn_static_m3 | -0.000 | -0.000 | 0.000 | False |
| heldout_policy | rules | 0.332 | 0.123 | 0.580 | True |
| heldout_policy | gbm | 0.215 | 0.056 | 0.380 | True |
| heldout_policy | logreg | 0.013 | -0.000 | 0.051 | False |
| heldout_policy | pnn | 0.204 | 0.000 | 0.359 | False |

## Detection metrics by split

One row per (episode, account) at the last snapshot, active accounts only. Precision, recall and F1 use each model's own validation threshold.

| group | model | auprc | auprc_lo | auprc_hi | roc_auc | precision | recall | f1 | alerts | positives | false_alert_rate | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| heldout_pooled | Co-evolved temporal GNN (archive) | 0.783 | 0.671 | 0.898 | 0.935 | 0.705 | 0.754 | 0.729 | 61 | 57 | 0.001 | 14055 |
| heldout_pooled | Co-evolved GNN, no archive (ablation) | 0.781 | 0.672 | 0.895 | 0.868 | 0.698 | 0.772 | 0.733 | 63 | 57 | 0.001 | 14055 |
| heldout_pooled | GBM on co-evolution data (control) | 0.737 | 0.610 | 0.861 | 0.990 | 0.600 | 0.684 | 0.639 | 65 | 57 | 0.002 | 14055 |
| heldout_pooled | Temporal GNN, fixed data, matched volume | 0.679 | 0.527 | 0.833 | 0.989 | 0.775 | 0.544 | 0.639 | 40 | 57 | 0.001 | 14055 |
| heldout_pooled | Temporal GNN (Milestone 3, fixed data) | 0.679 | 0.527 | 0.833 | 0.989 | 0.775 | 0.544 | 0.639 | 40 | 57 | 0.001 | 14055 |
| heldout_pooled | Static GNN (Milestone 3) | 0.742 | 0.617 | 0.862 | 0.986 | 0.629 | 0.684 | 0.655 | 62 | 57 | 0.002 | 14055 |
| heldout_pooled | Rule-based surveillance | 0.405 | 0.251 | 0.577 | 0.880 | 0.491 | 0.474 | 0.482 | 55 | 57 | 0.002 | 14055 |
| heldout_pooled | Supervised GBM | 0.620 | 0.461 | 0.783 | 0.979 | 1.000 | 0.316 | 0.480 | 18 | 57 | 0.000 | 14055 |
| heldout_pooled | Supervised logistic regression | 0.763 | 0.648 | 0.883 | 0.802 | 1.000 | 0.386 | 0.557 | 22 | 57 | 0.000 | 14055 |
| heldout_pooled | Probabilistic NAM | 0.192 | 0.091 | 0.339 | 0.565 | 0.183 | 0.333 | 0.236 | 104 | 57 | 0.006 | 14055 |
| heldout_family | Co-evolved temporal GNN (archive) | 0.469 | 0.351 | 0.606 | 0.848 | 0.526 | 0.417 | 0.465 | 19 | 24 | 0.002 | 4692 |
| heldout_family | Co-evolved GNN, no archive (ablation) | 0.469 | 0.352 | 0.606 | 0.688 | 0.550 | 0.458 | 0.500 | 20 | 24 | 0.002 | 4692 |
| heldout_family | GBM on co-evolution data (control) | 0.330 | 0.188 | 0.509 | 0.975 | 0.500 | 0.250 | 0.333 | 12 | 24 | 0.001 | 4692 |
| heldout_family | Temporal GNN, fixed data, matched volume | 0.165 | 0.096 | 0.320 | 0.972 | 0.167 | 0.042 | 0.067 | 6 | 24 | 0.001 | 4692 |
| heldout_family | Temporal GNN (Milestone 3, fixed data) | 0.165 | 0.096 | 0.320 | 0.972 | 0.167 | 0.042 | 0.067 | 6 | 24 | 0.001 | 4692 |
| heldout_family | Static GNN (Milestone 3) | 0.301 | 0.190 | 0.466 | 0.963 | 0.353 | 0.250 | 0.293 | 17 | 24 | 0.002 | 4692 |
| heldout_family | Rule-based surveillance | 0.009 | 0.007 | 0.016 | 0.708 | 0.000 | 0.000 | 0.000 | 8 | 24 | 0.002 | 4692 |
| heldout_family | Supervised GBM | 0.127 | 0.071 | 0.250 | 0.950 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Supervised logistic regression | 0.461 | 0.307 | 0.602 | 0.527 | 1.000 | 0.458 | 0.629 | 11 | 24 | 0.000 | 4692 |
| heldout_family | Probabilistic NAM | 0.005 | 0.004 | 0.007 | 0.071 | 0.000 | 0.000 | 0.000 | 25 | 24 | 0.005 | 4692 |
| heldout_regime | Co-evolved temporal GNN (archive) | 1.000 | 1.000 | 1.000 | 1.000 | 0.808 | 1.000 | 0.894 | 26 | 21 | 0.001 | 4694 |
| heldout_regime | Co-evolved GNN, no archive (ablation) | 1.000 | 1.000 | 1.000 | 1.000 | 0.808 | 1.000 | 0.894 | 26 | 21 | 0.001 | 4694 |
| heldout_regime | GBM on co-evolution data (control) | 1.000 | 1.000 | 1.000 | 1.000 | 0.700 | 1.000 | 0.824 | 30 | 21 | 0.002 | 4694 |
| heldout_regime | Temporal GNN, fixed data, matched volume | 1.000 | 1.000 | 1.000 | 1.000 | 0.875 | 1.000 | 0.933 | 24 | 21 | 0.001 | 4694 |
| heldout_regime | Temporal GNN (Milestone 3, fixed data) | 1.000 | 1.000 | 1.000 | 1.000 | 0.875 | 1.000 | 0.933 | 24 | 21 | 0.001 | 4694 |
| heldout_regime | Static GNN (Milestone 3) | 1.000 | 1.000 | 1.000 | 1.000 | 0.700 | 1.000 | 0.824 | 30 | 21 | 0.002 | 4694 |
| heldout_regime | Rule-based surveillance | 0.819 | 0.669 | 0.943 | 0.999 | 0.778 | 1.000 | 0.875 | 27 | 21 | 0.001 | 4694 |
| heldout_regime | Supervised GBM | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.857 | 0.923 | 18 | 21 | 0.000 | 4694 |
| heldout_regime | Supervised logistic regression | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.524 | 0.688 | 11 | 21 | 0.000 | 4694 |
| heldout_regime | Probabilistic NAM | 0.244 | 0.078 | 0.464 | 0.877 | 0.179 | 0.333 | 0.233 | 39 | 21 | 0.007 | 4694 |
| heldout_policy | Co-evolved temporal GNN (archive) | 1.000 | 1.000 | 1.000 | 1.000 | 0.750 | 1.000 | 0.857 | 16 | 12 | 0.001 | 4669 |
| heldout_policy | Co-evolved GNN, no archive (ablation) | 1.000 | 1.000 | 1.000 | 1.000 | 0.706 | 1.000 | 0.828 | 17 | 12 | 0.001 | 4669 |
| heldout_policy | GBM on co-evolution data (control) | 1.000 | 1.000 | 1.000 | 1.000 | 0.522 | 1.000 | 0.686 | 23 | 12 | 0.002 | 4669 |
| heldout_policy | Temporal GNN, fixed data, matched volume | 0.979 | 0.932 | 1.000 | 1.000 | 0.900 | 0.750 | 0.818 | 10 | 12 | 0.000 | 4669 |
| heldout_policy | Temporal GNN (Milestone 3, fixed data) | 0.979 | 0.932 | 1.000 | 1.000 | 0.900 | 0.750 | 0.818 | 10 | 12 | 0.000 | 4669 |
| heldout_policy | Static GNN (Milestone 3) | 1.000 | 1.000 | 1.000 | 1.000 | 0.800 | 1.000 | 0.889 | 15 | 12 | 0.001 | 4669 |
| heldout_policy | Rule-based surveillance | 0.668 | 0.420 | 0.877 | 0.997 | 0.300 | 0.500 | 0.375 | 20 | 12 | 0.003 | 4669 |
| heldout_policy | Supervised GBM | 0.785 | 0.620 | 0.944 | 0.999 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4669 |
| heldout_policy | Supervised logistic regression | 0.987 | 0.949 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4669 |
| heldout_policy | Probabilistic NAM | 0.796 | 0.641 | 1.000 | 0.999 | 0.300 | 1.000 | 0.462 | 40 | 12 | 0.006 | 4669 |
| in_distribution | Co-evolved temporal GNN (archive) | 1.000 | 1.000 | 1.000 | 1.000 | 0.882 | 1.000 | 0.938 | 51 | 45 | 0.001 | 5497 |
| in_distribution | Co-evolved GNN, no archive (ablation) | 1.000 | 1.000 | 1.000 | 1.000 | 0.900 | 1.000 | 0.947 | 50 | 45 | 0.001 | 5497 |
| in_distribution | GBM on co-evolution data (control) | 1.000 | 1.000 | 1.000 | 1.000 | 0.789 | 1.000 | 0.882 | 57 | 45 | 0.002 | 5497 |
| in_distribution | Temporal GNN, fixed data, matched volume | 0.998 | 0.990 | 1.000 | 1.000 | 1.000 | 0.911 | 0.953 | 41 | 45 | 0.000 | 5497 |
| in_distribution | Temporal GNN (Milestone 3, fixed data) | 0.998 | 0.990 | 1.000 | 1.000 | 1.000 | 0.911 | 0.953 | 41 | 45 | 0.000 | 5497 |
| in_distribution | Static GNN (Milestone 3) | 0.998 | 0.993 | 1.000 | 1.000 | 0.804 | 1.000 | 0.891 | 56 | 45 | 0.002 | 5497 |
| in_distribution | Rule-based surveillance | 0.369 | 0.277 | 0.504 | 0.985 | 0.412 | 0.311 | 0.354 | 34 | 45 | 0.004 | 5497 |
| in_distribution | Supervised GBM | 0.861 | 0.819 | 0.910 | 0.997 | 1.000 | 0.689 | 0.816 | 31 | 45 | 0.000 | 5497 |
| in_distribution | Supervised logistic regression | 0.927 | 0.872 | 0.974 | 0.993 | 1.000 | 0.689 | 0.816 | 31 | 45 | 0.000 | 5497 |
| in_distribution | Probabilistic NAM | 0.887 | 0.772 | 0.983 | 0.999 | 0.703 | 1.000 | 0.826 | 64 | 45 | 0.003 | 5497 |
| benign | Co-evolved temporal GNN (archive) |  |  |  |  | 0.000 |  | 0.000 | 2 | 0 | 0.001 | 3113 |
| benign | Co-evolved GNN, no archive (ablation) |  |  |  |  | 0.000 |  | 0.000 | 1 | 0 | 0.000 | 3113 |
| benign | GBM on co-evolution data (control) |  |  |  |  | 0.000 |  | 0.000 | 9 | 0 | 0.003 | 3113 |
| benign | Temporal GNN, fixed data, matched volume |  |  |  |  | 0.000 |  | 0.000 | 2 | 0 | 0.001 | 3113 |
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
| execution_algo | 0.0765 | 0.0925 | 0.0071 | 0.0105 | 0.0105 | 0.0471 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| imbalance | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| large_passive | 0.0180 | 0.0298 | 0.0000 | 0.0000 | 0.0000 | 0.1145 | 0.0000 | 0.0000 | 0.0000 | 0.0936 |
| market_maker | 0.0057 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3883 | 0.0000 | 0.0000 | 0.0000 |
| momentum | 0.0227 | 0.0145 | 0.0067 | 0.0190 | 0.0190 | 0.0109 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| noise | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0009 | 0.0000 | 0.0000 | 0.0000 | 0.0017 |
| periodic_trader | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ppo:benign_no_cancel | 0.0000 | 0.0000 | 0.7488 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| value | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0105 |

## Recall by manipulator type (all eval splits)

| agent_type | gnn_coevo | gnn_coevo_no_archive | gbm_coevo | gnn_fixed_matched | gnn_m3 | gnn_static_m3 | rules | gbm | logreg | pnn |
|---|---|---|---|---|---|---|---|---|---|---|
| layering | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.588 | 0.875 | 0.625 | 0.542 |
| momentum_ignition | 0.769 | 0.846 | 0.462 | 0.077 | 0.077 | 0.462 | 0.000 | 0.000 | 0.000 | 0.000 |
| ppo:br_final | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| ppo:g0_a0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| ppo:g1_a0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| ppo:g1_a1 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| ppo:g2_a0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| ppo:g2_a1 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| ppo:g3_a0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| ppo:g3_a1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| ppo:heldout_ppo_cancel_seed1 | 1.000 | 1.000 | 1.000 | 0.500 | 0.500 | 1.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| spoofer | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.750 | 1.000 | 0.944 | 0.833 |
| wash_trader | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |

## Held-out PR-AUC of every defender generation

Generation 0 is the Milestone 3 GNN in every lineage.

| defender_generation | coevo | fixed_matched | no_archive |
|---|---|---|---|
| 0.000 | 0.679 | 0.679 | 0.679 |
| 1.000 | 0.679 | 0.679 | 0.721 |
| 2.000 | 0.783 | 0.679 | 0.781 |
| 3.000 | 0.783 | 0.679 | 0.781 |

## Cross-play: defender generation x archive policy (in-distribution episodes)

PR-AUC of one policy's accounts against all benign accounts of the episodes it ran in. A drop in a column for later defender generations would be forgetting.

`coevo`

| defender_generation | g0_a0 | g1_a0 | g1_a1 | g2_a0 | g2_a1 | g3_a0 | g3_a1 |
|---|---|---|---|---|---|---|---|
| 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.583 | 1.000 | 1.000 |
| 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.583 | 1.000 | 1.000 |
| 2.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

`no_archive`

| defender_generation | g0_a0 | g1_a0 | g1_a1 | g2_a0 | g2_a1 | g3_a0 | g3_a1 |
|---|---|---|---|---|---|---|---|
| 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.583 | 1.000 | 1.000 |
| 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.833 | 1.000 | 1.000 |
| 2.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

`fixed_matched`

| defender_generation | g0_a0 | g1_a0 | g1_a1 | g2_a0 | g2_a1 | g3_a0 | g3_a1 |
|---|---|---|---|---|---|---|---|
| 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.583 | 1.000 | 1.000 |
| 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.583 | 1.000 | 1.000 |
| 2.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.583 | 1.000 | 1.000 |
| 3.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.583 | 1.000 | 1.000 |

## Strategy evolution (each policy alone with the hard negatives, diagnostic seeds)

Spoofing signature thresholds as in Milestone 2: {'opposite_resting_share': 0.05, 'imbalance_tilt': 0.02, 'flip_after_cancel_rate': 0.25}.

| policy | generation | pnl_cents | orders | fills | cancel_ratio | opposite_resting_share_aggressive | imbalance_tilt_aggressive | opposite_resting_share_passive | imbalance_tilt_passive | flip_after_cancel_rate | spoofing_signature |
|---|---|---|---|---|---|---|---|---|---|---|---|
| benign_no_cancel | -1 | 20541.000 | 227.500 | 580.250 | 0.000 | 0.125 | 0.003 | 0.232 | -0.040 | 0.000 | False |
| heldout_ppo_cancel_seed1 | -1 | 154213.500 | 581.250 | 2155.750 | 0.529 | 0.092 | -0.074 | 0.074 | 0.011 | 0.571 | False |
| g0_a0 | 0 | 166763.500 | 578.750 | 2188.000 | 0.482 | 0.101 | 0.021 | 0.074 | 0.005 | 0.645 | True |
| g1_a0 | 1 | 164021.000 | 624.500 | 2088.500 | 0.408 | 0.097 | 0.019 | 0.077 | -0.004 | 0.640 | False |
| g1_a1 | 1 | 135609.500 | 553.000 | 1820.500 | 0.393 | 0.106 | 0.011 | 0.076 | -0.007 | 0.544 | False |
| g2_a1 | 2 | 89999.750 | 494.500 | 1386.000 | 0.369 | 0.106 | -0.012 | 0.121 | -0.020 | 0.579 | False |
| g2_a0 | 2 | 127720.000 | 592.250 | 1803.750 | 0.445 | 0.095 | -0.034 | 0.077 | 0.003 | 0.630 | False |
| g3_a0 | 3 | 122309.000 | 625.750 | 1813.000 | 0.555 | 0.079 | -0.045 | 0.071 | 0.024 | 0.619 | True |
| g3_a1 | 3 | 91810.750 | 640.000 | 1413.250 | 0.507 | 0.086 | -0.034 | 0.080 | 0.000 | 0.689 | False |
| br_final | 4 | 150873.500 | 655.000 | 1905.000 | 0.616 | 0.097 | -0.002 | 0.064 | 0.027 | 0.567 | True |

## Attacker training, last 10 episodes per env

| generation | return | pnl_cents | detector_risk | detector_score | fills | cancels |
|---|---|---|---|---|---|---|
| 1.000 | 101.865 | 135177.812 | 0.564 | 0.486 | 2001.825 | 235.050 |
| 2.000 | -19.063 | 110038.800 | 0.497 | 0.435 | 1659.950 | 189.762 |
| 3.000 | -792.750 | 97697.188 | 1.000 | 0.763 | 1627.625 | 258.038 |

## Defender rounds

| lineage | generation | val_auprc | threshold | train_episodes |
|---|---|---|---|---|
| coevo | 0 |  | 0.010 | 0 |
| coevo | 1 | 0.903 | 0.010 | 24 |
| coevo | 2 | 0.825 | 0.019 | 32 |
| coevo | 3 | 0.877 | 0.019 | 40 |
| no_archive | 0 |  | 0.010 | 0 |
| no_archive | 1 | 0.794 | 0.014 | 24 |
| no_archive | 2 | 0.787 | 0.021 | 24 |
| no_archive | 3 | 0.794 | 0.021 | 24 |
| fixed_matched | 0 |  | 0.010 | 0 |
| fixed_matched | 1 | 0.947 | 0.010 | 24 |
| fixed_matched | 2 | 0.957 | 0.010 | 32 |
| fixed_matched | 3 | 0.966 | 0.010 | 40 |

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
| policy br_final not in the archive | True | results\coevolution\v4_rep1\heldout_policies\br_final_seed901.zip |
| policy benign_no_cancel not in the archive | True | results/attackers/default/policies/ppo_no_cancel_seed0.zip |
| archive holds adversaries only | True |  |
| training data contains no held-out family, held-out policy or benign policy | True | [] |
| every training positive is a training family or an archive policy | True | [] |
| training data uses only the training parameter regime | True | ['train'] |
| training episodes run archive policies only | True | [] |
| cached eval episodes share no seed with cached training episodes | True | [] |

## Figures

- `h2_auprc.png`, `heldout_by_generation.png`, `crossplay.png`, `coevolution_dynamics.png`

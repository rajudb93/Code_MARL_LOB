# Milestone 4: co-evolution and held-out evaluation (H2), run `default`

Co-evolution: 3 generations x 2 PPO attackers (100,000 steps each, warm-started from the previous generation), detection penalty $2,000 per unit of streamed penalty score (logit, logit clipped to [-10.0, 15.0]). Defender rounds: 8 train + 3 val new episodes per lineage, archive sampling P(latest) = 0.5, Milestone 3 replay of 16 episodes. Lineages: coevo, no_archive, fixed_matched.

## H2 verdict (pre-registered rule, see `src/evaluation/h2_evaluation.py`)

**H2 supported in this run: NO**

- Pooled held-out PR-AUC of the co-evolved GNN: 0.801; best non-coevolved comparator: `gnn_static_m3` at 0.760.
- Beats every comparator with the 95% paired-bootstrap interval of the difference above 0: False.
- Benign false-alert rate 0.0000 (limit 0.0100): OK.

### Paired PR-AUC differences (co-evolved GNN minus comparator, episode bootstrap)

| group | comparator | auprc_diff | diff_lo | diff_hi | significant |
|---|---|---|---|---|---|
| heldout_pooled | gnn_coevo_no_archive | -0.021 | -0.050 | -0.000 | False |
| heldout_pooled | gbm_coevo | 0.025 | -0.101 | 0.161 | False |
| heldout_pooled | gnn_fixed_matched | 0.135 | 0.051 | 0.245 | True |
| heldout_pooled | gnn_m3 | 0.123 | 0.055 | 0.224 | True |
| heldout_pooled | gnn_static_m3 | 0.041 | -0.010 | 0.108 | False |
| heldout_pooled | rules | 0.588 | 0.488 | 0.675 | True |
| heldout_pooled | gbm | 0.130 | 0.028 | 0.253 | True |
| heldout_pooled | logreg | 0.381 | 0.259 | 0.525 | True |
| heldout_pooled | pnn | 0.650 | 0.539 | 0.736 | True |
| heldout_family | gnn_coevo_no_archive | -0.050 | -0.130 | 0.005 | False |
| heldout_family | gbm_coevo | 0.045 | -0.286 | 0.416 | False |
| heldout_family | gnn_fixed_matched | 0.169 | -0.028 | 0.348 | False |
| heldout_family | gnn_m3 | 0.055 | -0.003 | 0.136 | False |
| heldout_family | gnn_static_m3 | 0.073 | -0.068 | 0.231 | False |
| heldout_family | rules | 0.548 | 0.394 | 0.725 | True |
| heldout_family | gbm | 0.336 | 0.084 | 0.592 | True |
| heldout_family | logreg | 0.533 | 0.368 | 0.700 | True |
| heldout_family | pnn | 0.559 | 0.407 | 0.741 | True |
| heldout_regime | gnn_coevo_no_archive | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | gbm_coevo | 0.072 | 0.017 | 0.167 | True |
| heldout_regime | gnn_fixed_matched | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | gnn_m3 | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | gnn_static_m3 | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | rules | 0.498 | 0.320 | 0.657 | True |
| heldout_regime | gbm | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | logreg | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | pnn | 0.763 | 0.556 | 0.904 | True |
| heldout_policy | gnn_coevo_no_archive | 0.000 | -0.000 | 0.000 | False |
| heldout_policy | gbm_coevo | 0.000 | -0.000 | 0.000 | False |
| heldout_policy | gnn_fixed_matched | 0.520 | 0.036 | 0.687 | True |
| heldout_policy | gnn_m3 | 0.695 | 0.475 | 0.773 | True |
| heldout_policy | gnn_static_m3 | 0.215 | 0.000 | 0.383 | False |
| heldout_policy | rules | 0.682 | 0.507 | 0.821 | True |
| heldout_policy | gbm | 0.044 | -0.000 | 0.161 | False |
| heldout_policy | logreg | 0.823 | 0.737 | 0.848 | True |
| heldout_policy | pnn | 0.616 | 0.267 | 0.680 | True |

## Detection metrics by split

One row per (episode, account) at the last snapshot, active accounts only. Precision, recall and F1 use each model's own validation threshold.

| group | model | auprc | auprc_lo | auprc_hi | roc_auc | precision | recall | f1 | alerts | positives | false_alert_rate | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| heldout_pooled | Co-evolved temporal GNN (archive) | 0.801 | 0.696 | 0.906 | 0.978 | 1.000 | 0.600 | 0.750 | 33 | 55 | 0.000 | 14055 |
| heldout_pooled | Co-evolved GNN, no archive (ablation) | 0.822 | 0.721 | 0.924 | 0.935 | 1.000 | 0.673 | 0.804 | 37 | 55 | 0.000 | 14055 |
| heldout_pooled | GBM on co-evolution data (control) | 0.776 | 0.661 | 0.877 | 0.976 | 1.000 | 0.400 | 0.571 | 22 | 55 | 0.000 | 14055 |
| heldout_pooled | Temporal GNN, fixed data, matched volume | 0.666 | 0.527 | 0.808 | 0.984 | 1.000 | 0.345 | 0.514 | 19 | 55 | 0.000 | 14055 |
| heldout_pooled | Temporal GNN (Milestone 3, fixed data) | 0.678 | 0.551 | 0.801 | 0.991 | 1.000 | 0.255 | 0.406 | 14 | 55 | 0.000 | 14055 |
| heldout_pooled | Static GNN (Milestone 3) | 0.760 | 0.646 | 0.873 | 0.980 | 1.000 | 0.345 | 0.514 | 19 | 55 | 0.000 | 14055 |
| heldout_pooled | Rule-based surveillance | 0.213 | 0.117 | 0.341 | 0.893 | 1.000 | 0.073 | 0.136 | 4 | 55 | 0.000 | 14055 |
| heldout_pooled | Supervised GBM | 0.671 | 0.515 | 0.821 | 0.960 | 1.000 | 0.273 | 0.429 | 15 | 55 | 0.000 | 14055 |
| heldout_pooled | Supervised logistic regression | 0.421 | 0.236 | 0.600 | 0.772 | 1.000 | 0.309 | 0.472 | 17 | 55 | 0.000 | 14055 |
| heldout_pooled | Probabilistic NAM | 0.151 | 0.080 | 0.280 | 0.528 | 0.320 | 0.145 | 0.200 | 25 | 55 | 0.001 | 14055 |
| heldout_family | Co-evolved temporal GNN (archive) | 0.564 | 0.412 | 0.746 | 0.950 | 1.000 | 0.125 | 0.222 | 3 | 24 | 0.000 | 4692 |
| heldout_family | Co-evolved GNN, no archive (ablation) | 0.613 | 0.457 | 0.789 | 0.853 | 1.000 | 0.250 | 0.400 | 6 | 24 | 0.000 | 4692 |
| heldout_family | GBM on co-evolution data (control) | 0.519 | 0.296 | 0.730 | 0.950 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Temporal GNN, fixed data, matched volume | 0.395 | 0.236 | 0.708 | 0.965 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Temporal GNN (Milestone 3, fixed data) | 0.509 | 0.349 | 0.684 | 0.982 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Static GNN (Milestone 3) | 0.490 | 0.365 | 0.623 | 0.954 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Rule-based surveillance | 0.016 | 0.010 | 0.031 | 0.760 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Supervised GBM | 0.228 | 0.101 | 0.372 | 0.922 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Supervised logistic regression | 0.030 | 0.009 | 0.124 | 0.497 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Probabilistic NAM | 0.005 | 0.004 | 0.006 | 0.088 | 0.000 | 0.000 | 0.000 | 6 | 24 | 0.001 | 4692 |
| heldout_regime | Co-evolved temporal GNN (archive) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 19 | 19 | 0.000 | 4689 |
| heldout_regime | Co-evolved GNN, no archive (ablation) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 19 | 19 | 0.000 | 4689 |
| heldout_regime | GBM on co-evolution data (control) | 0.928 | 0.833 | 0.983 | 1.000 | 1.000 | 0.632 | 0.774 | 12 | 19 | 0.000 | 4689 |
| heldout_regime | Temporal GNN, fixed data, matched volume | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 19 | 19 | 0.000 | 4689 |
| heldout_regime | Temporal GNN (Milestone 3, fixed data) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.737 | 0.848 | 14 | 19 | 0.000 | 4689 |
| heldout_regime | Static GNN (Milestone 3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 19 | 19 | 0.000 | 4689 |
| heldout_regime | Rule-based surveillance | 0.502 | 0.343 | 0.680 | 0.996 | 1.000 | 0.211 | 0.348 | 4 | 19 | 0.000 | 4689 |
| heldout_regime | Supervised GBM | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.789 | 0.882 | 15 | 19 | 0.000 | 4689 |
| heldout_regime | Supervised logistic regression | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.895 | 0.944 | 17 | 19 | 0.000 | 4689 |
| heldout_regime | Probabilistic NAM | 0.237 | 0.096 | 0.444 | 0.791 | 0.600 | 0.316 | 0.414 | 10 | 19 | 0.001 | 4689 |
| heldout_policy | Co-evolved temporal GNN (archive) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.917 | 0.957 | 11 | 12 | 0.000 | 4674 |
| heldout_policy | Co-evolved GNN, no archive (ablation) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 12 | 12 | 0.000 | 4674 |
| heldout_policy | GBM on co-evolution data (control) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.833 | 0.909 | 10 | 12 | 0.000 | 4674 |
| heldout_policy | Temporal GNN, fixed data, matched volume | 0.480 | 0.313 | 0.964 | 0.999 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4674 |
| heldout_policy | Temporal GNN (Milestone 3, fixed data) | 0.305 | 0.227 | 0.525 | 0.997 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4674 |
| heldout_policy | Static GNN (Milestone 3) | 0.785 | 0.617 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4674 |
| heldout_policy | Rule-based surveillance | 0.318 | 0.179 | 0.493 | 0.993 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4674 |
| heldout_policy | Supervised GBM | 0.956 | 0.839 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4674 |
| heldout_policy | Supervised logistic regression | 0.177 | 0.152 | 0.263 | 0.994 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4674 |
| heldout_policy | Probabilistic NAM | 0.384 | 0.320 | 0.733 | 0.998 | 0.222 | 0.167 | 0.190 | 9 | 12 | 0.002 | 4674 |
| in_distribution | Co-evolved temporal GNN (archive) | 0.999 | 0.996 | 1.000 | 1.000 | 1.000 | 0.946 | 0.972 | 35 | 37 | 0.000 | 5487 |
| in_distribution | Co-evolved GNN, no archive (ablation) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 37 | 37 | 0.000 | 5487 |
| in_distribution | GBM on co-evolution data (control) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.946 | 0.972 | 35 | 37 | 0.000 | 5487 |
| in_distribution | Temporal GNN, fixed data, matched volume | 0.963 | 0.917 | 1.000 | 1.000 | 1.000 | 0.703 | 0.825 | 26 | 37 | 0.000 | 5487 |
| in_distribution | Temporal GNN (Milestone 3, fixed data) | 0.957 | 0.912 | 0.995 | 1.000 | 1.000 | 0.622 | 0.767 | 23 | 37 | 0.000 | 5487 |
| in_distribution | Static GNN (Milestone 3) | 0.982 | 0.956 | 1.000 | 1.000 | 1.000 | 0.622 | 0.767 | 23 | 37 | 0.000 | 5487 |
| in_distribution | Rule-based surveillance | 0.448 | 0.354 | 0.548 | 0.993 | 1.000 | 0.054 | 0.103 | 2 | 37 | 0.000 | 5487 |
| in_distribution | Supervised GBM | 0.858 | 0.746 | 0.952 | 0.994 | 1.000 | 0.622 | 0.767 | 23 | 37 | 0.000 | 5487 |
| in_distribution | Supervised logistic regression | 0.789 | 0.678 | 0.871 | 0.985 | 1.000 | 0.568 | 0.724 | 21 | 37 | 0.000 | 5487 |
| in_distribution | Probabilistic NAM | 0.781 | 0.692 | 0.911 | 0.999 | 0.846 | 0.595 | 0.698 | 26 | 37 | 0.001 | 5487 |
| benign | Co-evolved temporal GNN (archive) |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3108 |
| benign | Co-evolved GNN, no archive (ablation) |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3108 |
| benign | GBM on co-evolution data (control) |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3108 |
| benign | Temporal GNN, fixed data, matched volume |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3108 |
| benign | Temporal GNN (Milestone 3, fixed data) |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3108 |
| benign | Static GNN (Milestone 3) |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3108 |
| benign | Rule-based surveillance |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3108 |
| benign | Supervised GBM |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3108 |
| benign | Supervised logistic regression |  |  |  |  | 0.000 |  | 0.000 | 0 | 0 | 0.000 | 3108 |
| benign | Probabilistic NAM |  |  |  |  | 0.000 |  | 0.000 | 2 | 0 | 0.001 | 3108 |

## False-alert rate on benign activity (all eval splits, by agent type)

`ppo:benign_no_cancel` is a PPO trader that never cancels. No detector trained on it.

| agent_type | gnn_coevo | gnn_coevo_no_archive | gbm_coevo | gnn_fixed_matched | gnn_m3 | gnn_static_m3 | rules | gbm | logreg | pnn |
|---|---|---|---|---|---|---|---|---|---|---|
| execution_algo | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| imbalance | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| large_passive | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0706 |
| market_maker | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| momentum | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| noise | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0003 |
| periodic_trader | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ppo:benign_no_cancel | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| value | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0009 |

## Recall by manipulator type (all eval splits)

| agent_type | gnn_coevo | gnn_coevo_no_archive | gbm_coevo | gnn_fixed_matched | gnn_m3 | gnn_static_m3 | rules | gbm | logreg | pnn |
|---|---|---|---|---|---|---|---|---|---|---|
| layering | 1.000 | 1.000 | 0.722 | 1.000 | 0.778 | 1.000 | 0.000 | 0.778 | 1.000 | 0.200 |
| momentum_ignition | 0.200 | 0.400 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ppo:br_final | 0.833 | 1.000 | 0.667 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.167 |
| ppo:g0_a0 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 |
| ppo:g1_a0 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ppo:g1_a1 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ppo:g2_a0 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ppo:g2_a1 | 1.000 | 1.000 | 1.000 | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 |
| ppo:g3_a0 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 |
| ppo:g3_a1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.500 | 0.000 | 0.000 | 1.000 |
| ppo:heldout_ppo_cancel_seed1 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.167 |
| spoofer | 1.000 | 1.000 | 0.900 | 1.000 | 0.950 | 1.000 | 0.238 | 1.000 | 0.823 | 0.800 |
| wash_trader | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Held-out PR-AUC of every defender generation

Generation 0 is the Milestone 3 GNN in every lineage.

| defender_generation | coevo | fixed_matched | no_archive |
|---|---|---|---|
| 0.000 | 0.678 | 0.678 | 0.678 |
| 1.000 | 0.801 | 0.678 | 0.804 |
| 2.000 | 0.801 | 0.678 | 0.804 |
| 3.000 | 0.801 | 0.666 | 0.822 |

## Cross-play: defender generation x archive policy (in-distribution episodes)

PR-AUC of one policy's accounts against all benign accounts of the episodes it ran in. A drop in a column for later defender generations would be forgetting.

`coevo`

| defender_generation | g0_a0 | g1_a0 | g1_a1 | g2_a0 | g2_a1 | g3_a0 | g3_a1 |
|---|---|---|---|---|---|---|---|
| 0.000 | 0.833 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

`no_archive`

| defender_generation | g0_a0 | g1_a0 | g1_a1 | g2_a0 | g2_a1 | g3_a0 | g3_a1 |
|---|---|---|---|---|---|---|---|
| 0.000 | 0.833 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

`fixed_matched`

| defender_generation | g0_a0 | g1_a0 | g1_a1 | g2_a0 | g2_a1 | g3_a0 | g3_a1 |
|---|---|---|---|---|---|---|---|
| 0.000 | 0.833 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1.000 | 0.833 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3.000 | 0.833 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## Strategy evolution (each policy alone with the hard negatives, diagnostic seeds)

Spoofing signature thresholds as in Milestone 2: {'opposite_resting_share': 0.05, 'imbalance_tilt': 0.02, 'flip_after_cancel_rate': 0.25}.

| policy | generation | pnl_cents | orders | fills | cancel_ratio | opposite_resting_share_aggressive | imbalance_tilt_aggressive | opposite_resting_share_passive | imbalance_tilt_passive | flip_after_cancel_rate | spoofing_signature |
|---|---|---|---|---|---|---|---|---|---|---|---|
| benign_no_cancel | -1 | 10945.500 | 268.500 | 676.000 | 0.000 | 0.110 | 0.058 | 0.340 | -0.075 | 0.000 | False |
| heldout_ppo_cancel_seed1 | -1 | 138952.250 | 598.000 | 2191.500 | 0.521 | 0.090 | 0.031 | 0.075 | 0.008 | 0.587 | True |
| g0_a0 | 0 | 133929.250 | 579.000 | 2139.500 | 0.492 | 0.098 | -0.014 | 0.085 | 0.005 | 0.605 | False |
| g1_a0 | 1 | 117641.250 | 491.000 | 1825.500 | 0.367 | 0.101 | 0.041 | 0.094 | -0.017 | 0.621 | True |
| g1_a1 | 1 | 155888.250 | 606.000 | 2353.500 | 0.455 | 0.084 | 0.042 | 0.076 | 0.001 | 0.643 | True |
| g2_a1 | 2 | 117260.000 | 658.500 | 2079.250 | 0.562 | 0.085 | 0.024 | 0.076 | 0.012 | 0.655 | True |
| g2_a0 | 2 | 90171.500 | 558.000 | 1636.500 | 0.389 | 0.088 | -0.031 | 0.087 | 0.001 | 0.558 | False |
| g3_a0 | 3 | 96410.000 | 581.750 | 1682.250 | 0.475 | 0.095 | 0.001 | 0.077 | 0.008 | 0.600 | False |
| g3_a1 | 3 | 103307.250 | 708.000 | 1926.000 | 0.644 | 0.075 | 0.013 | 0.063 | 0.024 | 0.654 | True |
| br_final | 4 | 125687.250 | 630.250 | 1942.250 | 0.519 | 0.057 | 0.051 | 0.069 | 0.011 | 0.529 | True |

## Attacker training, last 10 episodes per env

| generation | return | pnl_cents | detector_risk | detector_score | fills | cancels |
|---|---|---|---|---|---|---|
| 1.000 | 1001.905 | 149719.237 | 0.002 | 0.107 | 2134.062 | 214.537 |
| 2.000 | -555.274 | 124643.788 | 0.988 | 0.767 | 2023.675 | 245.812 |
| 3.000 | -640.250 | 114916.350 | 0.987 | 0.766 | 1910.625 | 291.325 |

## Defender rounds

| lineage | generation | val_auprc | threshold | train_episodes |
|---|---|---|---|---|
| coevo | 0 |  | 1.000 | 0 |
| coevo | 1 | 1.000 | 1.000 | 24 |
| coevo | 2 | 1.000 | 1.000 | 32 |
| coevo | 3 | 1.000 | 1.000 | 40 |
| no_archive | 0 |  | 1.000 | 0 |
| no_archive | 1 | 1.000 | 1.000 | 24 |
| no_archive | 2 | 1.000 | 1.000 | 24 |
| no_archive | 3 | 1.000 | 1.000 | 24 |
| fixed_matched | 0 |  | 1.000 | 0 |
| fixed_matched | 1 | 0.997 | 0.924 | 24 |
| fixed_matched | 2 | 1.000 | 0.997 | 32 |
| fixed_matched | 3 | 1.000 | 0.959 | 40 |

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

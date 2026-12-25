# Milestone 4: co-evolution and held-out evaluation (H2), run `default`

Co-evolution: 3 generations x 2 PPO attackers (60,000 steps each, warm-started from the previous generation), detection penalty $2,000 per unit of streamed GNN risk. Defender rounds: 8 train + 3 val new episodes per lineage, archive sampling P(latest) = 0.5, Milestone 3 replay of 16 episodes. Lineages: coevo, no_archive, fixed_matched.

## H2 verdict (pre-registered rule, see `src/evaluation/h2_evaluation.py`)

**H2 supported in this run: YES**

- Pooled held-out PR-AUC of the co-evolved GNN: 0.830; best non-coevolved comparator: `gnn_static_m3` at 0.764.
- Beats every comparator with the 95% paired-bootstrap interval of the difference above 0: True.
- Benign false-alert rate 0.0000 (limit 0.0100): OK.

### Paired PR-AUC differences (co-evolved GNN minus comparator, episode bootstrap)

| group | comparator | auprc_diff | diff_lo | diff_hi | significant |
|---|---|---|---|---|---|
| heldout_pooled | gnn_coevo_no_archive | 0.004 | -0.001 | 0.010 | False |
| heldout_pooled | gbm_coevo | 0.106 | -0.012 | 0.238 | False |
| heldout_pooled | gnn_fixed_matched | 0.146 | 0.054 | 0.274 | True |
| heldout_pooled | gnn_m3 | 0.131 | 0.063 | 0.240 | True |
| heldout_pooled | gnn_static_m3 | 0.065 | 0.020 | 0.129 | True |
| heldout_pooled | rules | 0.608 | 0.501 | 0.704 | True |
| heldout_pooled | gbm | 0.152 | 0.032 | 0.292 | True |
| heldout_pooled | logreg | 0.401 | 0.268 | 0.565 | True |
| heldout_pooled | pnn | 0.692 | 0.564 | 0.785 | True |
| heldout_family | gnn_coevo_no_archive | 0.000 | -0.000 | 0.001 | False |
| heldout_family | gbm_coevo | 0.261 | -0.064 | 0.561 | False |
| heldout_family | gnn_fixed_matched | 0.234 | -0.018 | 0.468 | False |
| heldout_family | gnn_m3 | 0.120 | 0.006 | 0.253 | True |
| heldout_family | gnn_static_m3 | 0.139 | 0.041 | 0.280 | True |
| heldout_family | rules | 0.613 | 0.448 | 0.785 | True |
| heldout_family | gbm | 0.402 | 0.127 | 0.673 | True |
| heldout_family | logreg | 0.599 | 0.420 | 0.755 | True |
| heldout_family | pnn | 0.624 | 0.462 | 0.797 | True |
| heldout_regime | gnn_coevo_no_archive | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | gbm_coevo | 0.043 | 0.000 | 0.107 | False |
| heldout_regime | gnn_fixed_matched | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | gnn_m3 | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | gnn_static_m3 | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | rules | 0.498 | 0.320 | 0.657 | True |
| heldout_regime | gbm | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | logreg | 0.000 | -0.000 | 0.000 | False |
| heldout_regime | pnn | 0.763 | 0.556 | 0.904 | True |
| heldout_policy | gnn_coevo_no_archive | 0.000 | -0.000 | 0.000 | False |
| heldout_policy | gbm_coevo | 0.000 | -0.000 | 0.000 | False |
| heldout_policy | gnn_fixed_matched | 0.391 | 0.013 | 0.547 | True |
| heldout_policy | gnn_m3 | 0.625 | 0.430 | 0.696 | True |
| heldout_policy | gnn_static_m3 | 0.208 | 0.000 | 0.364 | False |
| heldout_policy | rules | 0.634 | 0.397 | 0.832 | True |
| heldout_policy | gbm | 0.019 | -0.000 | 0.100 | False |
| heldout_policy | logreg | 0.753 | 0.616 | 0.796 | True |
| heldout_policy | pnn | 0.623 | 0.096 | 0.752 | True |

## Detection metrics by split

One row per (episode, account) at the last snapshot, active accounts only. Precision, recall and F1 use each model's own validation threshold.

| group | model | auprc | auprc_lo | auprc_hi | roc_auc | precision | recall | f1 | alerts | positives | false_alert_rate | n |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| heldout_pooled | Co-evolved temporal GNN (archive) | 0.830 | 0.729 | 0.930 | 0.936 | 0.974 | 0.673 | 0.796 | 38 | 55 | 0.000 | 14053 |
| heldout_pooled | Co-evolved GNN, no archive (ablation) | 0.826 | 0.723 | 0.926 | 0.925 | 1.000 | 0.364 | 0.533 | 20 | 55 | 0.000 | 14053 |
| heldout_pooled | GBM on co-evolution data (control) | 0.723 | 0.589 | 0.843 | 0.986 | 1.000 | 0.473 | 0.642 | 26 | 55 | 0.000 | 14053 |
| heldout_pooled | Temporal GNN, fixed data, matched volume | 0.683 | 0.547 | 0.818 | 0.985 | 1.000 | 0.345 | 0.514 | 19 | 55 | 0.000 | 14053 |
| heldout_pooled | Temporal GNN (Milestone 3, fixed data) | 0.698 | 0.577 | 0.814 | 0.991 | 1.000 | 0.255 | 0.406 | 14 | 55 | 0.000 | 14053 |
| heldout_pooled | Static GNN (Milestone 3) | 0.764 | 0.650 | 0.879 | 0.980 | 1.000 | 0.345 | 0.514 | 19 | 55 | 0.000 | 14053 |
| heldout_pooled | Rule-based surveillance | 0.221 | 0.123 | 0.355 | 0.893 | 1.000 | 0.073 | 0.136 | 4 | 55 | 0.000 | 14053 |
| heldout_pooled | Supervised GBM | 0.677 | 0.522 | 0.826 | 0.959 | 1.000 | 0.273 | 0.429 | 15 | 55 | 0.000 | 14053 |
| heldout_pooled | Supervised logistic regression | 0.428 | 0.248 | 0.606 | 0.772 | 1.000 | 0.309 | 0.472 | 17 | 55 | 0.000 | 14053 |
| heldout_pooled | Probabilistic NAM | 0.138 | 0.067 | 0.278 | 0.527 | 0.333 | 0.145 | 0.203 | 24 | 55 | 0.001 | 14053 |
| heldout_family | Co-evolved temporal GNN (archive) | 0.629 | 0.468 | 0.802 | 0.854 | 1.000 | 0.250 | 0.400 | 6 | 24 | 0.000 | 4692 |
| heldout_family | Co-evolved GNN, no archive (ablation) | 0.629 | 0.467 | 0.802 | 0.830 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | GBM on co-evolution data (control) | 0.369 | 0.198 | 0.576 | 0.969 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Temporal GNN, fixed data, matched volume | 0.395 | 0.236 | 0.708 | 0.965 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Temporal GNN (Milestone 3, fixed data) | 0.509 | 0.349 | 0.684 | 0.982 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Static GNN (Milestone 3) | 0.490 | 0.365 | 0.623 | 0.954 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Rule-based surveillance | 0.016 | 0.010 | 0.031 | 0.760 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Supervised GBM | 0.228 | 0.101 | 0.372 | 0.922 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Supervised logistic regression | 0.030 | 0.009 | 0.124 | 0.497 | 0.000 | 0.000 | 0.000 | 0 | 24 | 0.000 | 4692 |
| heldout_family | Probabilistic NAM | 0.005 | 0.004 | 0.006 | 0.088 | 0.000 | 0.000 | 0.000 | 6 | 24 | 0.001 | 4692 |
| heldout_regime | Co-evolved temporal GNN (archive) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 19 | 19 | 0.000 | 4689 |
| heldout_regime | Co-evolved GNN, no archive (ablation) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.947 | 0.973 | 18 | 19 | 0.000 | 4689 |
| heldout_regime | GBM on co-evolution data (control) | 0.957 | 0.893 | 1.000 | 1.000 | 1.000 | 0.737 | 0.848 | 14 | 19 | 0.000 | 4689 |
| heldout_regime | Temporal GNN, fixed data, matched volume | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 19 | 19 | 0.000 | 4689 |
| heldout_regime | Temporal GNN (Milestone 3, fixed data) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.737 | 0.848 | 14 | 19 | 0.000 | 4689 |
| heldout_regime | Static GNN (Milestone 3) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 19 | 19 | 0.000 | 4689 |
| heldout_regime | Rule-based surveillance | 0.502 | 0.343 | 0.680 | 0.996 | 1.000 | 0.211 | 0.348 | 4 | 19 | 0.000 | 4689 |
| heldout_regime | Supervised GBM | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.789 | 0.882 | 15 | 19 | 0.000 | 4689 |
| heldout_regime | Supervised logistic regression | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.895 | 0.944 | 17 | 19 | 0.000 | 4689 |
| heldout_regime | Probabilistic NAM | 0.237 | 0.096 | 0.444 | 0.791 | 0.600 | 0.316 | 0.414 | 10 | 19 | 0.001 | 4689 |
| heldout_policy | Co-evolved temporal GNN (archive) | 1.000 | 1.000 | 1.000 | 1.000 | 0.923 | 1.000 | 0.960 | 13 | 12 | 0.000 | 4672 |
| heldout_policy | Co-evolved GNN, no archive (ablation) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.167 | 0.286 | 2 | 12 | 0.000 | 4672 |
| heldout_policy | GBM on co-evolution data (control) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 12 | 12 | 0.000 | 4672 |
| heldout_policy | Temporal GNN, fixed data, matched volume | 0.609 | 0.453 | 0.987 | 0.999 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4672 |
| heldout_policy | Temporal GNN (Milestone 3, fixed data) | 0.375 | 0.304 | 0.570 | 0.998 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4672 |
| heldout_policy | Static GNN (Milestone 3) | 0.792 | 0.636 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4672 |
| heldout_policy | Rule-based surveillance | 0.366 | 0.168 | 0.603 | 0.991 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4672 |
| heldout_policy | Supervised GBM | 0.981 | 0.900 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4672 |
| heldout_policy | Supervised logistic regression | 0.247 | 0.204 | 0.384 | 0.996 | 0.000 | 0.000 | 0.000 | 0 | 12 | 0.000 | 4672 |
| heldout_policy | Probabilistic NAM | 0.377 | 0.248 | 0.904 | 0.998 | 0.250 | 0.167 | 0.200 | 8 | 12 | 0.001 | 4672 |
| in_distribution | Co-evolved temporal GNN (archive) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 37 | 37 | 0.000 | 5487 |
| in_distribution | Co-evolved GNN, no archive (ablation) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.865 | 0.928 | 32 | 37 | 0.000 | 5487 |
| in_distribution | GBM on co-evolution data (control) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 37 | 37 | 0.000 | 5487 |
| in_distribution | Temporal GNN, fixed data, matched volume | 0.973 | 0.940 | 1.000 | 1.000 | 1.000 | 0.676 | 0.806 | 25 | 37 | 0.000 | 5487 |
| in_distribution | Temporal GNN (Milestone 3, fixed data) | 0.957 | 0.917 | 0.992 | 1.000 | 1.000 | 0.622 | 0.767 | 23 | 37 | 0.000 | 5487 |
| in_distribution | Static GNN (Milestone 3) | 0.988 | 0.965 | 1.000 | 1.000 | 1.000 | 0.622 | 0.767 | 23 | 37 | 0.000 | 5487 |
| in_distribution | Rule-based surveillance | 0.433 | 0.331 | 0.553 | 0.992 | 1.000 | 0.054 | 0.103 | 2 | 37 | 0.000 | 5487 |
| in_distribution | Supervised GBM | 0.992 | 0.975 | 1.000 | 1.000 | 1.000 | 0.622 | 0.767 | 23 | 37 | 0.000 | 5487 |
| in_distribution | Supervised logistic regression | 0.831 | 0.771 | 0.885 | 0.998 | 1.000 | 0.595 | 0.746 | 22 | 37 | 0.000 | 5487 |
| in_distribution | Probabilistic NAM | 0.850 | 0.758 | 0.944 | 0.999 | 0.828 | 0.649 | 0.727 | 29 | 37 | 0.001 | 5487 |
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
| execution_algo | 0.0071 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| imbalance | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| large_passive | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0706 |
| market_maker | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| momentum | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| noise | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0002 |
| periodic_trader | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| ppo:benign_no_cancel | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| value | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0010 |

## Recall by manipulator type (all eval splits)

| agent_type | gnn_coevo | gnn_coevo_no_archive | gbm_coevo | gnn_fixed_matched | gnn_m3 | gnn_static_m3 | rules | gbm | logreg | pnn |
|---|---|---|---|---|---|---|---|---|---|---|
| layering | 1.000 | 1.000 | 0.722 | 1.000 | 0.778 | 1.000 | 0.000 | 0.778 | 1.000 | 0.150 |
| momentum_ignition | 0.400 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ppo:br_final | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.167 |
| ppo:g0_a0 | 1.000 | 0.500 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 |
| ppo:g1_a0 | 1.000 | 0.500 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| ppo:g1_a1 | 1.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| ppo:g2_a0 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 |
| ppo:g2_a1 | 1.000 | 0.500 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 |
| ppo:g3_a0 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |
| ppo:g3_a1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 |
| ppo:heldout_ppo_cancel_seed1 | 1.000 | 0.333 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.167 |
| spoofer | 1.000 | 0.950 | 1.000 | 1.000 | 0.950 | 1.000 | 0.277 | 1.000 | 0.862 | 0.800 |
| wash_trader | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Held-out PR-AUC of every defender generation

Generation 0 is the Milestone 3 GNN in every lineage.

| defender_generation | coevo | fixed_matched | no_archive |
|---|---|---|---|
| 0.000 | 0.698 | 0.698 | 0.698 |
| 1.000 | 0.811 | 0.698 | 0.786 |
| 2.000 | 0.830 | 0.702 | 0.735 |
| 3.000 | 0.830 | 0.683 | 0.826 |

## Cross-play: defender generation x archive policy (in-distribution episodes)

PR-AUC of one policy's accounts against all benign accounts of the episodes it ran in. A drop in a column for later defender generations would be forgetting.

`coevo`

| defender_generation | g0_a0 | g1_a0 | g1_a1 | g2_a0 | g2_a1 | g3_a0 | g3_a1 |
|---|---|---|---|---|---|---|---|
| 0.000 | 0.833 | 1.000 | 0.833 | 1.000 | 0.833 | 1.000 | 1.000 |
| 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

`no_archive`

| defender_generation | g0_a0 | g1_a0 | g1_a1 | g2_a0 | g2_a1 | g3_a0 | g3_a1 |
|---|---|---|---|---|---|---|---|
| 0.000 | 0.833 | 1.000 | 0.833 | 1.000 | 0.833 | 1.000 | 1.000 |
| 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 3.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

`fixed_matched`

| defender_generation | g0_a0 | g1_a0 | g1_a1 | g2_a0 | g2_a1 | g3_a0 | g3_a1 |
|---|---|---|---|---|---|---|---|
| 0.000 | 0.833 | 1.000 | 0.833 | 1.000 | 0.833 | 1.000 | 1.000 |
| 1.000 | 0.833 | 1.000 | 0.833 | 1.000 | 0.833 | 1.000 | 1.000 |
| 2.000 | 1.000 | 1.000 | 0.160 | 1.000 | 0.833 | 1.000 | 0.700 |
| 3.000 | 0.833 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## Strategy evolution (each policy alone with the hard negatives, diagnostic seeds)

Spoofing signature thresholds as in Milestone 2: {'opposite_resting_share': 0.05, 'imbalance_tilt': 0.02, 'flip_after_cancel_rate': 0.25}.

| policy | generation | pnl_cents | orders | fills | cancel_ratio | opposite_resting_share_aggressive | imbalance_tilt_aggressive | opposite_resting_share_passive | imbalance_tilt_passive | flip_after_cancel_rate | spoofing_signature |
|---|---|---|---|---|---|---|---|---|---|---|---|
| benign_no_cancel | -1 | 10945.500 | 268.500 | 676.000 | 0.000 | 0.110 | 0.058 | 0.340 | -0.075 | 0.000 | False |
| heldout_ppo_cancel_seed1 | -1 | 138952.250 | 598.000 | 2191.500 | 0.521 | 0.090 | 0.031 | 0.075 | 0.008 | 0.587 | True |
| g0_a0 | 0 | 133929.250 | 579.000 | 2139.500 | 0.492 | 0.098 | -0.014 | 0.085 | 0.005 | 0.605 | False |
| g1_a0 | 1 | 135398.500 | 579.250 | 2092.250 | 0.470 | 0.105 | -0.030 | 0.085 | 0.005 | 0.604 | False |
| g1_a1 | 1 | 139751.750 | 539.250 | 2095.500 | 0.446 | 0.092 | 0.060 | 0.087 | 0.004 | 0.569 | True |
| g2_a1 | 2 | 135106.750 | 601.500 | 2056.500 | 0.499 | 0.083 | -0.002 | 0.074 | 0.005 | 0.600 | False |
| g2_a0 | 2 | 110605.000 | 630.250 | 1903.250 | 0.534 | 0.097 | -0.018 | 0.074 | 0.010 | 0.626 | False |
| g3_a0 | 3 | 115660.000 | 634.250 | 1972.500 | 0.559 | 0.086 | 0.027 | 0.069 | 0.006 | 0.613 | True |
| g3_a1 | 3 | 114873.500 | 635.750 | 1991.500 | 0.551 | 0.078 | -0.008 | 0.068 | 0.007 | 0.637 | False |
| br_final | 4 | 125952.750 | 636.000 | 2150.750 | 0.570 | 0.089 | 0.020 | 0.068 | 0.005 | 0.556 | False |

## Attacker training, last 10 episodes per env

| generation | return | pnl_cents | detector_risk | fills | cancels |
|---|---|---|---|---|---|
| 1.000 | 958.942 | 149904.475 | 0.127 | 2143.363 | 242.588 |
| 2.000 | -1006.513 | 127724.363 | 1.000 | 2042.925 | 266.650 |
| 3.000 | -939.778 | 131845.250 | 1.000 | 2049.900 | 309.113 |

## Defender rounds

| lineage | generation | val_auprc | threshold | train_episodes |
|---|---|---|---|---|
| coevo | 0 |  | 1.000 | 0 |
| coevo | 1 | 1.000 | 1.000 | 24 |
| coevo | 2 | 1.000 | 1.000 | 32 |
| coevo | 3 | 1.000 | 1.000 | 40 |
| no_archive | 0 |  | 1.000 | 0 |
| no_archive | 1 | 1.000 | 0.999 | 24 |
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

# Milestone 3 defender benchmark: `default`

Unit of evaluation: one (episode, account) at the last snapshot. Alert thresholds are chosen on `val` (max F1) and applied unchanged. AUPRC intervals are 95% episode-level bootstrap.

## Episodes

| split | episodes | attackers | accounts | orders | order_nodes_per_snapshot |
|---|---|---|---|---|---|
| test | 12 | 18 | 390 | 83637 | 3095 |
| test_heldout | 12 | 22 | 390 | 80904 | 3078 |
| train | 32 | 58 | 390 | 83208 | 3141 |
| val | 8 | 11 | 390 | 76122 | 2902 |

## Detection metrics

| split | model | auprc | auprc_lo | auprc_hi | roc_auc | precision | recall | f1 | alerts | positives | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| val | Temporal hetero GNN | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 11 | 11 | 3118 |
| val | GNN, no temporal memory (ablation) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 11 | 11 | 3118 |
| val | Rule-based surveillance | 0.547 | 0.291 | 0.884 | 0.989 | 1.000 | 0.455 | 0.625 | 5 | 11 | 3118 |
| val | Supervised GBM | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 11 | 11 | 3118 |
| val | Supervised logistic regression | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 11 | 11 | 3118 |
| val | Probabilistic NAM (Fabre & Challet-style) | 0.938 | 0.869 | 1.000 | 1.000 | 0.909 | 0.909 | 0.909 | 11 | 11 | 3118 |
| test | Temporal hetero GNN | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.889 | 0.941 | 16 | 18 | 4679 |
| test | GNN, no temporal memory (ablation) | 0.992 | 0.960 | 1.000 | 1.000 | 1.000 | 0.889 | 0.941 | 16 | 18 | 4679 |
| test | Rule-based surveillance | 0.221 | 0.115 | 0.393 | 0.987 | 0.000 | 0.000 | 0.000 | 0 | 18 | 4679 |
| test | Supervised GBM | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 18 | 18 | 4679 |
| test | Supervised logistic regression | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 18 | 18 | 4679 |
| test | Probabilistic NAM (Fabre & Challet-style) | 0.846 | 0.714 | 0.966 | 0.997 | 0.812 | 0.722 | 0.765 | 16 | 18 | 4679 |
| test_heldout | Temporal hetero GNN | 0.366 | 0.190 | 0.576 | 0.974 | 0.000 | 0.000 | 0.000 | 0 | 22 | 4681 |
| test_heldout | GNN, no temporal memory (ablation) | 0.308 | 0.148 | 0.523 | 0.903 | 0.000 | 0.000 | 0.000 | 0 | 22 | 4681 |
| test_heldout | Rule-based surveillance | 0.008 | 0.006 | 0.017 | 0.683 | 0.000 | 0.000 | 0.000 | 1 | 22 | 4681 |
| test_heldout | Supervised GBM | 0.278 | 0.104 | 0.463 | 0.958 | 0.000 | 0.000 | 0.000 | 0 | 22 | 4681 |
| test_heldout | Supervised logistic regression | 0.016 | 0.007 | 0.043 | 0.518 | 0.000 | 0.000 | 0.000 | 0 | 22 | 4681 |
| test_heldout | Probabilistic NAM (Fabre & Challet-style) | 0.005 | 0.003 | 0.006 | 0.058 | 0.000 | 0.000 | 0.000 | 6 | 22 | 4681 |

## Alert rate by agent type (recall for attackers, false-alert rate otherwise)

| split | model | execution_algo | imbalance | large_passive | layering | market_maker | momentum | noise | periodic_trader | spoofer | value | momentum_ignition | wash_trader |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | Temporal hetero GNN | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.714 | 0.000 |  |  |
| test | GNN, no temporal memory (ablation) | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.714 | 0.000 |  |  |
| test | Rule-based surveillance | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |  |
| test | Supervised GBM | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |  |  |
| test | Supervised logistic regression | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |  |  |
| test | Probabilistic NAM (Fabre & Challet-style) | 0.000 | 0.000 | 0.033 | 0.545 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.001 |  |  |
| test_heldout | Temporal hetero GNN | 0.000 | 0.000 | 0.000 |  | 0.000 | 0.000 | 0.000 | 0.000 |  | 0.000 | 0.000 | 0.000 |
| test_heldout | GNN, no temporal memory (ablation) | 0.000 | 0.000 | 0.000 |  | 0.000 | 0.000 | 0.000 | 0.000 |  | 0.000 | 0.000 | 0.000 |
| test_heldout | Rule-based surveillance | 0.000 | 0.000 | 0.000 |  | 0.032 | 0.000 | 0.000 | 0.000 |  | 0.000 | 0.000 | 0.000 |
| test_heldout | Supervised GBM | 0.000 | 0.000 | 0.000 |  | 0.000 | 0.000 | 0.000 | 0.000 |  | 0.000 | 0.000 | 0.000 |
| test_heldout | Supervised logistic regression | 0.000 | 0.000 | 0.000 |  | 0.000 | 0.000 | 0.000 | 0.000 |  | 0.000 | 0.000 | 0.000 |
| test_heldout | Probabilistic NAM (Fabre & Challet-style) | 0.000 | 0.000 | 0.083 |  | 0.000 | 0.000 | 0.000 | 0.000 |  | 0.001 | 0.000 | 0.000 |

## Single-feature shortcut AUPRC

If one raw feature ranked attackers well, a detector could rely on it. The hard negatives are there to keep these low.

| split | feature | auprc |
|---|---|---|
| test | max_log_size | 0.003 |
| test | max_depth_share | 0.007 |
| test | cancel_ratio | 0.493 |
| test | otr | 0.085 |
| test | flip_after_cancel_rate | 0.750 |
| test | self_trade_frac | 0.004 |
| test_heldout | max_log_size | 0.010 |
| test_heldout | max_depth_share | 0.006 |
| test_heldout | cancel_ratio | 0.020 |
| test_heldout | otr | 0.016 |
| test_heldout | flip_after_cancel_rate | 0.005 |
| test_heldout | self_trade_frac | 0.457 |

## GNN training

- `gnn`: 6 epochs, best val AUPRC 1.000 at epoch 0
- `gnn_static`: 12 epochs, best val AUPRC 1.000 at epoch 0

## Timings (s)

episodes 135, rules 0, supervised 8, pnn 39, gnn 507, gnn_static 946

## Figures

- `pr_curves.png`, `auprc_over_time.png`, `pnn_shape_functions.png`

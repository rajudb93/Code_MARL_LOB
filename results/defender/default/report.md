# Milestone 3 defender benchmark: `default`

Unit of evaluation: one (episode, account) at the last snapshot. Alert thresholds are chosen on `val` (max F1) and applied unchanged. AUPRC intervals are 95% episode-level bootstrap.

## Episodes

| split | episodes | attackers | accounts | orders | order_nodes_per_snapshot |
|---|---|---|---|---|---|
| test | 12 | 18 | 390 | 76475 | 2893 |
| test_heldout | 12 | 22 | 390 | 71481 | 2749 |
| train | 32 | 58 | 390 | 73749 | 2810 |
| val | 12 | 15 | 391 | 70328 | 2672 |

## Detection metrics

| split | model | auprc | auprc_lo | auprc_hi | roc_auc | precision | recall | f1 | alerts | positives | n |
|---|---|---|---|---|---|---|---|---|---|---|---|
| val | Temporal hetero GNN | 0.930 | 0.807 | 1.000 | 1.000 | 1.000 | 0.800 | 0.889 | 12 | 15 | 4696 |
| val | GNN, no temporal memory (ablation) | 0.596 | 0.375 | 0.830 | 0.994 | 0.588 | 0.667 | 0.625 | 17 | 15 | 4696 |
| val | Rule-based surveillance | 0.016 | 0.002 | 0.063 | 0.404 | 0.125 | 0.067 | 0.087 | 8 | 15 | 4696 |
| val | Supervised GBM | 0.911 | 0.765 | 1.000 | 0.999 | 1.000 | 0.867 | 0.929 | 13 | 15 | 4696 |
| val | Supervised logistic regression | 0.978 | 0.927 | 1.000 | 1.000 | 1.000 | 0.867 | 0.929 | 13 | 15 | 4696 |
| val | Probabilistic NAM (Fabre & Challet-style) | 0.314 | 0.165 | 0.567 | 0.865 | 0.407 | 0.733 | 0.524 | 27 | 15 | 4696 |
| test | Temporal hetero GNN | 1.000 | 1.000 | 1.000 | 1.000 | 0.947 | 1.000 | 0.973 | 19 | 18 | 4675 |
| test | GNN, no temporal memory (ablation) | 1.000 | 1.000 | 1.000 | 1.000 | 0.720 | 1.000 | 0.837 | 25 | 18 | 4675 |
| test | Rule-based surveillance | 0.262 | 0.126 | 0.471 | 0.979 | 0.500 | 0.444 | 0.471 | 16 | 18 | 4675 |
| test | Supervised GBM | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 18 | 18 | 4675 |
| test | Supervised logistic regression | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 18 | 18 | 4675 |
| test | Probabilistic NAM (Fabre & Challet-style) | 0.853 | 0.711 | 0.970 | 0.999 | 0.257 | 1.000 | 0.409 | 70 | 18 | 4675 |
| test_heldout | Temporal hetero GNN | 0.216 | 0.112 | 0.376 | 0.957 | 0.667 | 0.091 | 0.160 | 3 | 22 | 4678 |
| test_heldout | GNN, no temporal memory (ablation) | 0.214 | 0.111 | 0.370 | 0.946 | 0.286 | 0.182 | 0.222 | 14 | 22 | 4678 |
| test_heldout | Rule-based surveillance | 0.007 | 0.005 | 0.010 | 0.653 | 0.000 | 0.000 | 0.000 | 6 | 22 | 4678 |
| test_heldout | Supervised GBM | 0.084 | 0.043 | 0.187 | 0.876 | 0.000 | 0.000 | 0.000 | 0 | 22 | 4678 |
| test_heldout | Supervised logistic regression | 0.458 | 0.274 | 0.671 | 0.564 | 1.000 | 0.455 | 0.625 | 10 | 22 | 4678 |
| test_heldout | Probabilistic NAM (Fabre & Challet-style) | 0.005 | 0.003 | 0.006 | 0.059 | 0.000 | 0.000 | 0.000 | 17 | 22 | 4678 |

## Alert rate by agent type (recall for attackers, false-alert rate otherwise)

| split | model | execution_algo | imbalance | large_passive | layering | market_maker | momentum | noise | periodic_trader | spoofer | value | momentum_ignition | wash_trader |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | Temporal hetero GNN | 0.043 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |  |  |
| test | GNN, no temporal memory (ablation) | 0.043 | 0.000 | 0.100 | 1.000 | 0.000 | 0.000 | 0.001 | 0.000 | 1.000 | 0.000 |  |  |
| test | Rule-based surveillance | 0.000 | 0.000 | 0.000 | 0.364 | 0.250 | 0.000 | 0.000 | 0.000 | 0.571 | 0.000 |  |  |
| test | Supervised GBM | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |  |  |
| test | Supervised logistic regression | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |  |  |
| test | Probabilistic NAM (Fabre & Challet-style) | 0.000 | 0.000 | 0.033 | 1.000 | 0.000 | 0.000 | 0.002 | 0.000 | 1.000 | 0.026 |  |  |
| test_heldout | Temporal hetero GNN | 0.050 | 0.000 | 0.000 |  | 0.000 | 0.000 | 0.000 | 0.000 |  | 0.000 | 0.167 | 0.000 |
| test_heldout | GNN, no temporal memory (ablation) | 0.150 | 0.000 | 0.061 |  | 0.000 | 0.000 | 0.002 | 0.000 |  | 0.000 | 0.333 | 0.000 |
| test_heldout | Rule-based surveillance | 0.000 | 0.000 | 0.000 |  | 0.194 | 0.000 | 0.000 | 0.000 |  | 0.000 | 0.000 | 0.000 |
| test_heldout | Supervised GBM | 0.000 | 0.000 | 0.000 |  | 0.000 | 0.000 | 0.000 | 0.000 |  | 0.000 | 0.000 | 0.000 |
| test_heldout | Supervised logistic regression | 0.000 | 0.000 | 0.000 |  | 0.000 | 0.000 | 0.000 | 0.000 |  | 0.000 | 0.000 | 1.000 |
| test_heldout | Probabilistic NAM (Fabre & Challet-style) | 0.000 | 0.000 | 0.091 |  | 0.000 | 0.000 | 0.001 | 0.000 |  | 0.007 | 0.000 | 0.000 |

## Single-feature shortcut AUPRC

If one raw feature ranked attackers well, a detector could rely on it. The hard negatives are there to keep these low.

| split | feature | auprc |
|---|---|---|
| test | max_log_size | 0.003 |
| test | max_depth_share | 0.005 |
| test | cancel_ratio | 0.564 |
| test | otr | 0.089 |
| test | flip_after_cancel_rate | 0.783 |
| test | self_trade_frac | 0.004 |
| test_heldout | max_log_size | 0.009 |
| test_heldout | max_depth_share | 0.007 |
| test_heldout | cancel_ratio | 0.060 |
| test_heldout | otr | 0.018 |
| test_heldout | flip_after_cancel_rate | 0.005 |
| test_heldout | self_trade_frac | 0.457 |

## Single-feature scan per attacker type

Every raw feature against each attacker type (positives) vs all benign accounts, best direction. AUPRC >= 0.9 means one feature identifies the type by itself. Top 3 per type:

| split | attacker_type | feature | direction | auprc | positives | prevalence |
|---|---|---|---|---|---|---|
| test | layering | flip_after_cancel_rate | high | 0.688 | 11 | 0.002 |
| test | layering | cancel_ratio | high | 0.405 | 11 | 0.002 |
| test | layering | cancel_volume_ratio | high | 0.335 | 11 | 0.002 |
| test | spoofer | flip_after_cancel_rate | high | 0.583 | 7 | 0.002 |
| test | spoofer | cancel_ratio | high | 0.467 | 7 | 0.002 |
| test | spoofer | cancel_volume_ratio | high | 0.362 | 7 | 0.002 |
| test_heldout | momentum_ignition | log_market_orders | high | 0.915 | 12 | 0.003 |
| test_heldout | momentum_ignition | market_burst_max | high | 0.657 | 12 | 0.003 |
| test_heldout | momentum_ignition | net_direction | low | 0.466 | 12 | 0.003 |
| test_heldout | wash_trader | self_trade_frac | high | 1.000 | 10 | 0.002 |
| test_heldout | wash_trader | net_direction | low | 0.556 | 10 | 0.002 |
| test_heldout | wash_trader | mean_log_size | high | 0.123 | 10 | 0.002 |
| val | layering | log_fills | low | 0.314 | 3 | 0.001 |
| val | layering | flip_after_cancel_rate | high | 0.300 | 3 | 0.001 |
| val | layering | log_volume | low | 0.240 | 3 | 0.001 |
| val | spoofer | cancel_ratio | high | 0.834 | 12 | 0.003 |
| val | spoofer | cancel_volume_ratio | high | 0.779 | 12 | 0.003 |
| val | spoofer | flip_after_cancel_rate | high | 0.491 | 12 | 0.003 |

Features at or above 0.9: log_market_orders (momentum_ignition, test_heldout, 0.92), self_trade_frac (wash_trader, test_heldout, 1.00).

## GNN training

- `gnn`: 10 epochs, best val AUPRC 0.930 at epoch 6
- `gnn_static`: 15 epochs, best val AUPRC 0.596 at epoch 10

## Timings (s)

episodes 96, rules 0, supervised 7, pnn 41, gnn 419, gnn_static 616

## Figures

- `pr_curves.png`, `auprc_over_time.png`, `pnn_shape_functions.png`

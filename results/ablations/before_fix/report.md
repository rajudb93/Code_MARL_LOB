# Milestone 5: ablation matrix, run `default`

6 variants x 3 training seeds, trained from scratch on the same episode seeds, evaluated on the Milestone 4 H2 episodes. Definitions: `src/experiments/ablations.py`.

`full_minus` is the PR-AUC of the full model minus the variant, averaged over training seeds, with a 95% paired episode bootstrap. `component_helps` means the interval lies above 0.

## All held-out splits

| variant | auprc | auprc_min | auprc_max | recall | precision | full_minus | diff_lo | diff_hi | component_helps |
|---|---|---|---|---|---|---|---|---|---|
| full | 0.824 | 0.821 | 0.826 | 0.612 | 1.000 |  |  |  |  |
| no_archive | 0.793 | 0.778 | 0.805 | 0.527 | 0.989 | 0.031 | 0.007 | 0.067 | True |
| no_temporal | 0.795 | 0.771 | 0.811 | 0.588 | 1.000 | 0.029 | -0.008 | 0.077 | False |
| homogeneous | 0.815 | 0.803 | 0.838 | 0.558 | 1.000 | 0.009 | -0.011 | 0.033 | False |
| homogeneous_wide | 0.799 | 0.765 | 0.817 | 0.612 | 1.000 | 0.026 | -0.001 | 0.061 | False |
| no_modifies | 0.764 | 0.718 | 0.790 | 0.606 | 0.990 | 0.060 | 0.021 | 0.114 | True |

## Held-out families

| variant | auprc | auprc_min | auprc_max | recall | precision | full_minus | diff_lo | diff_hi | component_helps |
|---|---|---|---|---|---|---|---|---|---|
| full | 0.631 | 0.629 | 0.634 | 0.111 | 1.000 |  |  |  |  |
| no_archive | 0.547 | 0.499 | 0.575 | 0.056 | 0.667 | 0.084 | -0.005 | 0.193 | False |
| no_temporal | 0.527 | 0.438 | 0.572 | 0.069 | 0.667 | 0.104 | -0.008 | 0.195 | False |
| homogeneous | 0.602 | 0.566 | 0.648 | 0.028 | 0.667 | 0.029 | -0.022 | 0.089 | False |
| homogeneous_wide | 0.569 | 0.475 | 0.618 | 0.111 | 1.000 | 0.062 | -0.000 | 0.138 | False |
| no_modifies | 0.505 | 0.333 | 0.592 | 0.097 | 1.000 | 0.125 | 0.029 | 0.229 | True |

## Held-out PPO policies

| variant | auprc | auprc_min | auprc_max | recall | precision | full_minus | diff_lo | diff_hi | component_helps |
|---|---|---|---|---|---|---|---|---|---|
| full | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |  |  |  |  |
| no_archive | 0.973 | 0.934 | 1.000 | 0.722 | 0.967 | 0.027 | 0.000 | 0.071 | False |
| no_temporal | 1.000 | 1.000 | 1.000 | 0.972 | 1.000 | 0.000 | 0.000 | 0.000 | False |
| homogeneous | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | False |
| homogeneous_wide | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | False |
| no_modifies | 1.000 | 1.000 | 1.000 | 1.000 | 0.974 | 0.000 | 0.000 | 0.000 | False |

## Archive policies

| variant | auprc | auprc_min | auprc_max | recall | precision | full_minus | diff_lo | diff_hi | component_helps |
|---|---|---|---|---|---|---|---|---|---|
| full | 1.000 | 1.000 | 1.000 | 0.991 | 1.000 |  |  |  |  |
| no_archive | 1.000 | 0.999 | 1.000 | 0.928 | 1.000 | 0.000 | -0.000 | 0.001 | False |
| no_temporal | 1.000 | 0.999 | 1.000 | 1.000 | 0.982 | 0.000 | -0.000 | 0.001 | False |
| homogeneous | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | -0.000 | -0.000 | 0.000 | False |
| homogeneous_wide | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | -0.000 | -0.000 | 0.000 | False |
| no_modifies | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | -0.000 | -0.000 | 0.000 | False |

## Benign false-alert rate (benign split)

| variant | false_alert_rate |
|---|---|
| full | 0.0000 |
| no_archive | 0.0000 |
| no_temporal | 0.0000 |
| homogeneous | 0.0000 |
| homogeneous_wide | 0.0000 |
| no_modifies | 0.0000 |

## Recall by attacker type (mean over training seeds, own validation threshold)

| agent_type | full | no_archive | no_temporal | homogeneous | homogeneous_wide | no_modifies |
|---|---|---|---|---|---|---|
| layering | 1.000 | 1.000 | 1.000 | 0.947 | 1.000 | 1.000 |
| momentum_ignition | 0.178 | 0.089 | 0.111 | 0.044 | 0.178 | 0.156 |
| ppo:br_final | 1.000 | 0.722 | 0.944 | 1.000 | 1.000 | 1.000 |
| ppo:g0_a0 | 1.000 | 0.833 | 1.000 | 1.000 | 1.000 | 1.000 |
| ppo:g1_a0 | 0.833 | 0.167 | 1.000 | 1.000 | 1.000 | 1.000 |
| ppo:g1_a1 | 1.000 | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 |
| ppo:g2_a0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ppo:g2_a1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ppo:g3_a0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ppo:g3_a1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ppo:heldout_ppo_cancel_seed1 | 1.000 | 0.722 | 1.000 | 1.000 | 1.000 | 1.000 |
| spoofer | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| wash_trader | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Models

| variant | parameters | val_auprc | epochs | train_episodes |
|---|---|---|---|---|
| full | 197121 | 1.000 | 10.667 | 40 |
| no_archive | 197121 | 1.000 | 10.667 | 40 |
| no_temporal | 172161 | 1.000 | 10.667 | 40 |
| homogeneous | 47041 | 1.000 | 12.667 | 40 |
| homogeneous_wide | 195757 | 1.000 | 7.000 | 40 |
| no_modifies | 197121 | 1.000 | 8.000 | 40 |

## Shortcut check: finished defenders with the modify counts hidden

Only layering agents ever modify orders, so these two features identify them. No retraining here.

| defender | modify_counts | auprc_heldout_pooled | auprc_heldout_family | auprc_heldout_policy | auprc_in_distribution | recall_layering | recall_spoofer |
|---|---|---|---|---|---|---|---|
| Milestone 3 GNN | visible | 0.678 | 0.509 | 0.305 | 0.957 | 0.789 | 0.957 |
| Milestone 3 GNN | hidden | 0.629 | 0.509 | 0.305 | 0.957 | 0.158 | 0.957 |
| Milestone 4 co-evolved GNN | visible | 0.801 | 0.564 | 1.000 | 0.999 | 1.000 | 1.000 |
| Milestone 4 co-evolved GNN | hidden | 0.793 | 0.564 | 1.000 | 0.999 | 0.789 | 1.000 |

## For comparison: archive ablation inside the Milestone 4 loop

Co-evolved GNN minus its `no_archive` lineage. That lineage also trained on fewer new episodes.

| group | auprc_diff | diff_lo | diff_hi |
|---|---|---|---|
| heldout_pooled | -0.021 | -0.050 | -0.000 |
| heldout_family | -0.050 | -0.130 | 0.005 |
| heldout_regime | 0.000 | -0.000 | 0.000 |
| heldout_policy | 0.000 | -0.000 | 0.000 |

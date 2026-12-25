# Milestone 5: ablation matrix, run `default`

6 variants x 3 training seeds, trained from scratch on the same episode seeds, evaluated on the Milestone 4 H2 episodes. Definitions: `src/experiments/ablations.py`.

`full_minus` is the PR-AUC of the full model minus the variant, averaged over training seeds, with a 95% paired episode bootstrap. `component_helps` means the interval lies above 0.

## All held-out splits

| variant | auprc | auprc_min | auprc_max | recall | precision | full_minus | diff_lo | diff_hi | component_helps |
|---|---|---|---|---|---|---|---|---|---|
| full | 0.801 | 0.799 | 0.805 | 0.727 | 0.864 |  |  |  |  |
| no_archive | 0.819 | 0.764 | 0.876 | 0.782 | 0.792 | -0.018 | -0.037 | -0.003 | False |
| no_temporal | 0.815 | 0.800 | 0.828 | 0.691 | 0.951 | -0.015 | -0.053 | 0.023 | False |
| homogeneous | 0.813 | 0.790 | 0.825 | 0.752 | 0.875 | -0.012 | -0.035 | 0.005 | False |
| homogeneous_wide | 0.839 | 0.829 | 0.850 | 0.824 | 0.866 | -0.038 | -0.068 | -0.011 | False |
| no_modifies | 0.825 | 0.790 | 0.845 | 0.806 | 0.776 | -0.024 | -0.050 | -0.002 | False |

## Held-out families

| variant | auprc | auprc_min | auprc_max | recall | precision | full_minus | diff_lo | diff_hi | component_helps |
|---|---|---|---|---|---|---|---|---|---|
| full | 0.533 | 0.499 | 0.568 | 0.403 | 0.837 |  |  |  |  |
| no_archive | 0.570 | 0.443 | 0.708 | 0.500 | 0.735 | -0.037 | -0.061 | 0.004 | False |
| no_temporal | 0.559 | 0.527 | 0.588 | 0.292 | 0.871 | -0.026 | -0.134 | 0.070 | False |
| homogeneous | 0.568 | 0.528 | 0.596 | 0.431 | 0.883 | -0.035 | -0.070 | 0.030 | False |
| homogeneous_wide | 0.625 | 0.598 | 0.644 | 0.597 | 0.915 | -0.092 | -0.142 | -0.021 | False |
| no_modifies | 0.608 | 0.550 | 0.639 | 0.556 | 0.760 | -0.075 | -0.111 | -0.019 | False |

## Held-out PPO policies

| variant | auprc | auprc_min | auprc_max | recall | precision | full_minus | diff_lo | diff_hi | component_helps |
|---|---|---|---|---|---|---|---|---|---|
| full | 1.000 | 1.000 | 1.000 | 1.000 | 0.793 |  |  |  |  |
| no_archive | 1.000 | 1.000 | 1.000 | 1.000 | 0.816 | 0.000 | 0.000 | 0.000 | False |
| no_temporal | 1.000 | 1.000 | 1.000 | 1.000 | 0.974 | 0.000 | 0.000 | 0.000 | False |
| homogeneous | 1.000 | 1.000 | 1.000 | 1.000 | 0.838 | 0.000 | 0.000 | 0.000 | False |
| homogeneous_wide | 1.000 | 1.000 | 1.000 | 1.000 | 0.780 | 0.000 | 0.000 | 0.000 | False |
| no_modifies | 1.000 | 1.000 | 1.000 | 1.000 | 0.765 | 0.000 | 0.000 | 0.000 | False |

## Archive policies

| variant | auprc | auprc_min | auprc_max | recall | precision | full_minus | diff_lo | diff_hi | component_helps |
|---|---|---|---|---|---|---|---|---|---|
| full | 0.981 | 0.962 | 0.998 | 1.000 | 0.917 |  |  |  |  |
| no_archive | 0.979 | 0.958 | 0.997 | 1.000 | 0.917 | 0.002 | -0.002 | 0.012 | False |
| no_temporal | 0.994 | 0.987 | 1.000 | 1.000 | 0.965 | -0.013 | -0.035 | 0.000 | False |
| homogeneous | 0.995 | 0.994 | 0.995 | 1.000 | 0.910 | -0.014 | -0.040 | 0.000 | False |
| homogeneous_wide | 0.993 | 0.988 | 0.996 | 1.000 | 0.888 | -0.012 | -0.037 | 0.004 | False |
| no_modifies | 0.979 | 0.960 | 0.990 | 1.000 | 0.897 | 0.002 | -0.003 | 0.016 | False |

## Benign false-alert rate (benign split)

| variant | false_alert_rate |
|---|---|
| full | 0.0002 |
| no_archive | 0.0004 |
| no_temporal | 0.0002 |
| homogeneous | 0.0003 |
| homogeneous_wide | 0.0004 |
| no_modifies | 0.0005 |

## Recall by attacker type (mean over training seeds, own validation threshold)

| agent_type | full | no_archive | no_temporal | homogeneous | homogeneous_wide | no_modifies |
|---|---|---|---|---|---|---|
| layering | 0.965 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| momentum_ignition | 0.644 | 0.800 | 0.467 | 0.689 | 0.956 | 0.889 |
| ppo:br_final | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ppo:g0_a0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ppo:g1_a0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ppo:g1_a1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ppo:g2_a0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ppo:g2_a1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ppo:g3_a0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ppo:g3_a1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| ppo:heldout_ppo_cancel_seed1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| spoofer | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| wash_trader | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Models

| variant | parameters | val_auprc | epochs | train_episodes |
|---|---|---|---|---|
| full | 197121 | 0.965 | 9.667 | 40 |
| no_archive | 197121 | 0.955 | 11.000 | 40 |
| no_temporal | 172161 | 0.798 | 11.667 | 40 |
| homogeneous | 47041 | 0.956 | 8.333 | 40 |
| homogeneous_wide | 195757 | 0.979 | 9.000 | 40 |
| no_modifies | 197121 | 0.958 | 11.000 | 40 |

## Shortcut check: finished defenders with the modify counts hidden

Benign market makers, execution algorithms and large passive traders amend orders too, so a large drop here would mean the defenders still lean on modify counts. No retraining here.

| defender | modify_counts | auprc_heldout_pooled | auprc_heldout_family | auprc_heldout_policy | auprc_in_distribution | recall_layering | recall_spoofer |
|---|---|---|---|---|---|---|---|
| Milestone 3 GNN | visible | 0.699 | 0.365 | 0.778 | 0.932 | 1.000 | 1.000 |
| Milestone 3 GNN | hidden | 0.711 | 0.379 | 0.809 | 0.942 | 1.000 | 1.000 |
| Milestone 4 co-evolved GNN | visible | 0.699 | 0.365 | 0.778 | 0.932 | 1.000 | 1.000 |
| Milestone 4 co-evolved GNN | hidden | 0.711 | 0.379 | 0.809 | 0.942 | 1.000 | 1.000 |

## For comparison: archive ablation inside the Milestone 4 loop

Co-evolved GNN minus its `no_archive` lineage. That lineage also trained on fewer new episodes.

| group | auprc_diff | diff_lo | diff_hi |
|---|---|---|---|
| heldout_pooled | 0.000 | 0.000 | 0.000 |
| heldout_family | 0.000 | 0.000 | 0.000 |
| heldout_regime | 0.000 | 0.000 | 0.000 |
| heldout_policy | 0.000 | 0.000 | 0.000 |

# Verification report (Milestone 6)

Generated 2026-12-25T20:24:49 by `python -m src.experiments.verify_results`.
Python 3.13.7 on Windows-11-10.0.26300-SP0; git commit e8c22a9cd7 (uncommitted changes).

| Check | Passed | Failed |
|---|---|---|
| configs | 12 | 0 |
| claims | 48 | 0 |
| hygiene | 4 | 0 |
| smoke | 9 | 0 |
| pytest | 1 | 0 |

**Overall: PASS**

## configs

| Item | Chapter | Result | Detail |
|---|---|---|---|
| ablations.yaml |  | pass | loads |
| attacker.yaml |  | pass | loads |
| attacker_sampled.yaml |  | pass | loads |
| calibration.yaml |  | pass | loads |
| coevolution.yaml |  | pass | loads |
| coevolution_v4.yaml |  | pass | loads |
| defender.yaml |  | pass | loads |
| evasion_pilot.yaml |  | pass | loads |
| expected_results.yaml |  | pass | loads |
| explainability.yaml |  | pass | loads |
| reproduce.yaml |  | pass | loads |
| wind_tunnel.yaml |  | pass | loads |

## claims

| Item | Chapter | Result | Detail |
|---|---|---|---|
| m1_all_facts_pass | 3 | pass | All four stylised facts pass on all 5 held-out seeds: quoted True, file True |
| m1_heavy_tails | 3 | pass | Heavy tails pass rate: quoted 1.0, file 1.0000 |
| m1_clustering | 3 | pass | Volatility clustering pass rate: quoted 1.0, file 1.0000 |
| m1_spoofability_effect | 3 | pass | Spoofability control: bait improves execution by 0.23 c/share: quoted 0.233, file 0.2332 |
| m1_spoofability_seeds | 3 | pass | Spoofability effect positive on 5/5 seeds: quoted 1.0, file 1.0000 |
| m2_h1_deterministic | 4 | pass | H1 not supported (deterministic actions): quoted False, file False |
| m2_cancel_pnl_det | 4 | pass | ppo_cancel earns $1,151 per episode (deterministic): quoted 115102, file 115102.3750 |
| m2_resting_share_det | 4 | pass | Aggressive-fill opposite resting share 0.028 (threshold 0.05): quoted 0.028, file 0.0275 |
| m2_h1_sampled | 4 | pass | H1 not supported (sampled actions): quoted False, file False |
| m2_paired_pnl_sampled | 4 | pass | Sampled: cancel minus no-cancel +$1,490 per episode: quoted 148998, file 148998.2083 |
| m2_tilt_sampled | 4 | pass | Sampled: imbalance tilt 0.006 < 0.02 (fails): quoted 0.006, file 0.0061 |
| m2_flip_sampled | 4 | pass | Sampled: flip-after-cancel rate 0.67 > 0.25: quoted 0.669, file 0.6688 |
| m2_scripted_spoofer_signature | 4 | pass | Positive control: the scripted spoofer passes the signature: quoted True, file True |
| m3_gnn_val | 5 | pass | Temporal GNN val AUPRC 0.930: quoted 0.93, file 0.9295 |
| m3_gnn_test | 5 | pass | Temporal GNN test AUPRC 1.000: quoted 1.0, file 1.0000 |
| m3_gnn_heldout | 5 | pass | Temporal GNN held-out types AUPRC 0.22: quoted 0.216, file 0.2160 |
| m3_static_val | 5 | pass | GNN without temporal memory val AUPRC 0.596: quoted 0.596, file 0.5957 |
| m3_gbm_val | 5 | pass | GBM val AUPRC 0.911: quoted 0.911, file 0.9111 |
| m3_logreg_val | 5 | pass | Logistic regression val AUPRC 0.978: quoted 0.978, file 0.9776 |
| m3_logreg_heldout | 5 | pass | Logistic regression held-out AUPRC 0.46 (extrapolation on self_trade_frac): quoted 0.458, file 0.4582 |
| m3_pnn_test | 5 | pass | Probabilistic NAM test AUPRC 0.85: quoted 0.853, file 0.8526 |
| m3_rules_test | 5 | pass | Tuned rules test AUPRC 0.26: quoted 0.262, file 0.2616 |
| m3_gnn_threshold | 5 | pass | GNN alert threshold (val, max F1) 0.0105: quoted 0.0105, file 0.0105 |
| m4_v1_h2 | 6 | pass | v1 (saturated probability penalty): H2 supported: quoted True, file True |
| m4_v1_pooled | 6 | pass | v1 co-evolved pooled held-out PR-AUC 0.830: quoted 0.83, file 0.8296 |
| m4_v2_h2 | 6 | pass | v2 (clipped logit penalty): H2 not supported: quoted False, file False |
| m4_v2_pooled | 6 | pass | v2 co-evolved pooled held-out PR-AUC 0.801: quoted 0.801, file 0.8011 |
| m4_v3_h2 | 6 | pass | v3 (after the M3 fixes): H2 not supported: quoted False, file False |
| m4_v3_pooled | 6 | pass | v3 co-evolved pooled held-out PR-AUC 0.699: quoted 0.699, file 0.6993 |
| m4_v3_static | 6 | pass | v3 best comparator: static M3 GNN 0.750: quoted 0.75, file 0.7504 |
| m4_v3_equals_m3 | 6 | pass | v3 co-evolved GNN = M3 GNN (paired difference exactly 0): quoted 0.0, file 0.0000 |
| m4_v4_h2 | 6 | pass | v4 (pre-registered val-loss selection): H2 not supported: quoted False, file False |
| m4_v4_pooled | 6 | pass | v4 co-evolved pooled held-out PR-AUC 0.742: quoted 0.742, file 0.7423 |
| m4_v4_best | 6 | pass | v4 best comparator: logistic regression 0.762: quoted logreg, file logreg |
| m4_v4_best_auprc | 6 | pass | v4 logistic regression pooled held-out PR-AUC 0.762: quoted 0.762, file 0.7615 |
| m4_v4_vs_m3 | 6 | pass | v4 co-evolved minus M3 GNN +0.061: quoted 0.061, file 0.0610 |
| m4_v4_vs_m3_lo | 6 | pass | v4 vs M3 GNN: CI lower bound 0.015 > 0: quoted 0.015, file 0.0150 |
| m4_v4_far | 6 | pass | v4 benign false-alert rate 0.0006 (limit 0.01): quoted 0.0006, file 0.0006 |
| m4_v4_gen1_evades_m3 | 6 | pass | v4 gen 1 policy evades the frozen M3 GNN (recall 0): quoted 0.0, file 0.0000 |
| m4_v4_gen1_caught_coevo | 6 | pass | v4 co-evolved GNN catches the gen 1 policy (recall 1): quoted 1.0, file 1.0000 |
| m4_v4_adapted | 6 | pass | v4 defender adapted: gen 1 held-out PR-AUC 0.763 (gen 0 = M3: 0.681): quoted 0.763, file 0.7628 |
| m5_wt_baseline | 7 | pass | Spoofer net gain $74 per 2 h in the baseline market: quoted 74.32, file 74.3167 |
| m5_wt_tick5 | 7 | pass | 5c tick (rescaled offsets): spoofer gain about $10: quoted 9.84, file 9.8417 |
| m5_abl_full | 7 | pass | Ablations: full model 0.801 pooled held-out PR-AUC: quoted 0.801, file 0.8009 |
| m5_abl_no_archive | 7 | pass | Ablations: full minus no-archive -0.018 (archive does not help): quoted -0.018, file -0.0183 |
| m5_abl_homog_wide | 7 | pass | Ablations: full minus matched-size homogeneous -0.038: quoted -0.038, file -0.0378 |
| m5_expl_alerts | 7 | pass | Explanations: 178 alerts at the M3 threshold: quoted 178, file 178 |
| m5_expl_wash | 7 | pass | Explanations: wash trading never flagged (0 of 9): quoted 0, file 0 |

## hygiene

| Item | Chapter | Result | Detail |
|---|---|---|---|
| no personal or third-party contact details |  | pass | 351 files scanned, deny-list of 8 local strings |
| no weights, policies, pickles, caches or docs/ files |  | pass | none |
| no file above 3 MB |  | pass | none |
| tracked total at most 20 MB |  | pass | 14.2 MB in 351 files |

## smoke

| Item | Chapter | Result | Detail |
|---|---|---|---|
| profile smoke complete |  | pass | updated 2026-12-25T20:06:36 |
| stage calibration |  | pass | ok, exit 0, 0.12 min, 12 files written |
| stage defender |  | pass | ok, exit 0, 1.55 min, 58 files written |
| stage attackers |  | pass | ok, exit 0, 3.3 min, 20 files written |
| stage attackers_sampled |  | pass | ok, exit 0, 1.0 min, 7 files written |
| stage coevolution |  | pass | ok, exit 0, 2.75 min, 159 files written |
| stage wind_tunnel |  | pass | ok, exit 0, 2.25 min, 15 files written |
| stage ablations |  | pass | ok, exit 0, 0.69 min, 36 files written |
| stage explanations |  | pass | ok, exit 0, 0.63 min, 20 files written |

## pytest

| Item | Chapter | Result | Detail |
|---|---|---|---|
| pytest (full) |  | pass | 248 passed, 2 warnings in 124.09s (0:02:04) |

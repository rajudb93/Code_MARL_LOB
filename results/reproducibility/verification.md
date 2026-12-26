# Verification report (Milestone 6)

Generated 2026-12-26T15:15:17 by `python -m src.experiments.verify_results`.
Python 3.13.7 on Windows-11-10.0.26300-SP0; git commit 5d992340a6 (uncommitted changes).

| Check | Passed | Failed |
|---|---|---|
| configs | 15 | 0 |
| claims | 163 | 0 |
| documents | 1 | 0 |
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
| robustness.yaml |  | pass | loads |
| spoof_mechanism.yaml |  | pass | loads |
| spoof_mechanism_offsets.yaml |  | pass | loads |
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
| m2_nocancel_pnl_det | 4 | pass | ppo_no_cancel earns $478 per episode (deterministic): quoted 47755, file 47754.8333 |
| m2_paired_pnl_det | 4 | pass | Deterministic: cancel minus no-cancel +$673: quoted 67348, file 67347.5417 |
| m2_cancel_pnl_sampled | 4 | pass | Sampled: ppo_cancel $1,809 per episode: quoted 180906, file 180905.7500 |
| m2_nocancel_pnl_sampled | 4 | pass | Sampled: ppo_no_cancel $319 per episode: quoted 31908, file 31907.5417 |
| m2_resting_share_sampled | 4 | pass | Sampled: resting share 0.113 > 0.05: quoted 0.113, file 0.1129 |
| m3_pnn_val | 5 | pass | pnn val AUPRC 0.314: quoted 0.314, file 0.3140 |
| m3_rules_val | 5 | pass | rules val AUPRC 0.016: quoted 0.016, file 0.0157 |
| m3_gnn_static_test | 5 | pass | gnn_static test AUPRC 1.0: quoted 1.0, file 1.0000 |
| m3_gbm_test | 5 | pass | gbm test AUPRC 1.0: quoted 1.0, file 1.0000 |
| m3_logreg_test | 5 | pass | logreg test AUPRC 1.0: quoted 1.0, file 1.0000 |
| m3_gnn_static_test_heldout | 5 | pass | gnn_static test_heldout AUPRC 0.214: quoted 0.214, file 0.2141 |
| m3_gbm_test_heldout | 5 | pass | gbm test_heldout AUPRC 0.084: quoted 0.084, file 0.0841 |
| m3_pnn_test_heldout | 5 | pass | pnn test_heldout AUPRC 0.005: quoted 0.005, file 0.0047 |
| m3_rules_test_heldout | 5 | pass | rules test_heldout AUPRC 0.007: quoted 0.007, file 0.0067 |
| m4_v4_gnn_coevo_no_archive | 6 | pass | v4 pooled held-out PR-AUC of gnn_coevo_no_archive 0.775: quoted 0.775, file 0.7754 |
| m4_v4_gbm_coevo | 6 | pass | v4 pooled held-out PR-AUC of gbm_coevo 0.684: quoted 0.684, file 0.6844 |
| m4_v4_gnn_fixed_matched | 6 | pass | v4 pooled held-out PR-AUC of gnn_fixed_matched 0.682: quoted 0.682, file 0.6818 |
| m4_v4_gnn_m3 | 6 | pass | v4 pooled held-out PR-AUC of gnn_m3 0.681: quoted 0.681, file 0.6813 |
| m4_v4_gnn_static_m3 | 6 | pass | v4 pooled held-out PR-AUC of gnn_static_m3 0.743: quoted 0.743, file 0.7434 |
| m4_v4_rules | 6 | pass | v4 pooled held-out PR-AUC of rules 0.401: quoted 0.401, file 0.4015 |
| m4_v4_gbm | 6 | pass | v4 pooled held-out PR-AUC of gbm 0.607: quoted 0.607, file 0.6069 |
| m4_v4_pnn | 6 | pass | v4 pooled held-out PR-AUC of pnn 0.184: quoted 0.184, file 0.1837 |
| m4_v2_static | 6 | pass | v2 best comparator (static GNN) 0.760: quoted 0.76, file 0.7600 |
| m4_v3_vs_static | 6 | pass | v3 co-evolved minus static GNN -0.051: quoted -0.051, file -0.0511 |
| m4_v4_vs_m3_hi | 6 | pass | v4 vs M3 GNN: CI upper bound 0.116: quoted 0.116, file 0.1161 |
| m4_v4_gen2 | 6 | pass | v4 gen 2 held-out PR-AUC 0.742: quoted 0.742, file 0.7423 |
| m5_wt_spoof_baseline | 7 | pass | spoofer net gain, baseline: quoted 74.317, file 74.3167 |
| m5_wt_adapt_baseline | 7 | pass | spoofer_adapted net gain, baseline: quoted 74.317, file 74.3167 |
| m5_wt_spread_baseline | 7 | pass | spread, baseline: quoted 1.668, file 1.6680 |
| m5_wt_spoof_tick_2 | 7 | pass | spoofer net gain, tick_2: quoted 28.228, file 28.2283 |
| m5_wt_adapt_tick_2 | 7 | pass | spoofer_adapted net gain, tick_2: quoted 28.228, file 28.2283 |
| m5_wt_spread_tick_2 | 7 | pass | spread, tick_2: quoted 2.31, file 2.3103 |
| m5_wt_spoof_tick_5 | 7 | pass | spoofer net gain, tick_5: quoted 7.258, file 7.2583 |
| m5_wt_adapt_tick_5 | 7 | pass | spoofer_adapted net gain, tick_5: quoted 7.258, file 7.2583 |
| m5_wt_spread_tick_5 | 7 | pass | spread, tick_5: quoted 5.186, file 5.1864 |
| m5_wt_spoof_tick_2_rescaled | 7 | pass | spoofer net gain, tick_2_rescaled: quoted 29.097, file 29.0967 |
| m5_wt_adapt_tick_2_rescaled | 7 | pass | spoofer_adapted net gain, tick_2_rescaled: quoted 29.097, file 29.0967 |
| m5_wt_spread_tick_2_rescaled | 7 | pass | spread, tick_2_rescaled: quoted 2.311, file 2.3111 |
| m5_wt_spoof_tick_5_rescaled | 7 | pass | spoofer net gain, tick_5_rescaled: quoted 9.842, file 9.8417 |
| m5_wt_adapt_tick_5_rescaled | 7 | pass | spoofer_adapted net gain, tick_5_rescaled: quoted 9.842, file 9.8417 |
| m5_wt_spread_tick_5_rescaled | 7 | pass | spread, tick_5_rescaled: quoted 5.06, file 5.0603 |
| m5_wt_spoof_cap_20 | 7 | pass | spoofer net gain, cap_20: quoted 66.43, file 66.4300 |
| m5_wt_adapt_cap_20 | 7 | pass | spoofer_adapted net gain, cap_20: quoted 66.43, file 66.4300 |
| m5_wt_spread_cap_20 | 7 | pass | spread, cap_20: quoted 1.686, file 1.6858 |
| m5_wt_spoof_cap_10 | 7 | pass | spoofer net gain, cap_10: quoted 46.922, file 46.9223 |
| m5_wt_adapt_cap_10 | 7 | pass | spoofer_adapted net gain, cap_10: quoted 46.922, file 46.9223 |
| m5_wt_spread_cap_10 | 7 | pass | spread, cap_10: quoted 1.687, file 1.6872 |
| m5_wt_spoof_cap_4 | 7 | pass | spoofer net gain, cap_4: quoted 70.56, file 70.5600 |
| m5_wt_adapt_cap_4 | 7 | pass | spoofer_adapted net gain, cap_4: quoted 73.632, file 73.6325 |
| m5_wt_spread_cap_4 | 7 | pass | spread, cap_4: quoted 1.683, file 1.6835 |
| m5_wt_spoof_cap_4_mm_exempt | 7 | pass | spoofer net gain, cap_4_mm_exempt: quoted 76.269, file 76.2690 |
| m5_wt_adapt_cap_4_mm_exempt | 7 | pass | spoofer_adapted net gain, cap_4_mm_exempt: quoted 81.565, file 81.5650 |
| m5_wt_spread_cap_4_mm_exempt | 7 | pass | spread, cap_4_mm_exempt: quoted 1.67, file 1.6699 |
| m5_wt_spoof_fee_5 | 7 | pass | spoofer net gain, fee_5: quoted 44.229, file 44.2292 |
| m5_wt_adapt_fee_5 | 7 | pass | spoofer_adapted net gain, fee_5: quoted 81.623, file 81.6233 |
| m5_wt_spread_fee_5 | 7 | pass | spread, fee_5: quoted 1.668, file 1.6680 |
| m5_wt_spoof_fee_25 | 7 | pass | spoofer net gain, fee_25: quoted -76.121, file -76.1208 |
| m5_wt_adapt_fee_25 | 7 | pass | spoofer_adapted net gain, fee_25: quoted 39.04, file 39.0400 |
| m5_wt_spread_fee_25 | 7 | pass | spread, fee_25: quoted 1.668, file 1.6680 |
| m5_wt_spoof_rest_1 | 7 | pass | spoofer net gain, rest_1: quoted 54.096, file 54.0958 |
| m5_wt_adapt_rest_1 | 7 | pass | spoofer_adapted net gain, rest_1: quoted 54.096, file 54.0958 |
| m5_wt_spread_rest_1 | 7 | pass | spread, rest_1: quoted 1.636, file 1.6356 |
| m5_wt_spoof_rest_5 | 7 | pass | spoofer net gain, rest_5: quoted 60.858, file 60.8581 |
| m5_wt_adapt_rest_5 | 7 | pass | spoofer_adapted net gain, rest_5: quoted 37.507, file 37.5067 |
| m5_wt_spread_rest_5 | 7 | pass | spread, rest_5: quoted 1.611, file 1.6110 |
| m5_wt_spoof_rest_15 | 7 | pass | spoofer net gain, rest_15: quoted 45.915, file 45.9150 |
| m5_wt_adapt_rest_15 | 7 | pass | spoofer_adapted net gain, rest_15: quoted 15.628, file 15.6283 |
| m5_wt_spread_rest_15 | 7 | pass | spread, rest_15: quoted 1.592, file 1.5924 |
| m5_abl_no_temporal | 7 | pass | Ablations: full minus no_temporal -0.015: quoted -0.015, file -0.0146 |
| m5_abl_homogeneous | 7 | pass | Ablations: full minus homogeneous -0.012: quoted -0.012, file -0.0123 |
| m5_abl_no_modifies | 7 | pass | Ablations: full minus no_modifies -0.024: quoted -0.024, file -0.0237 |
| m5_expl_spoofer | 7 | pass | Explanations: 23 spoofer alerts: quoted 23, file 23 |
| m5_expl_layering | 7 | pass | Explanations: 19 layering alerts: quoted 19, file 19 |
| rb_a_d_det | 4 | pass | Depth-blind: cancel advantage +$730 (deterministic, retrained): quoted 730.43, file 730.4329 |
| rb_a_d_det_lo | 4 | pass | Depth-blind deterministic advantage, CI lower bound $589: quoted 589.04, file 589.0354 |
| rb_a_ratio_det | 4 | pass | Depth-blind / calibrated advantage 1.08 (deterministic): quoted 1.085, file 1.0846 |
| rb_a_d_samp | 4 | pass | Depth-blind: cancel advantage +$1,400 (sampled, retrained): quoted 1399.77, file 1399.7648 |
| rb_a_ratio_samp | 4 | pass | Depth-blind / calibrated advantage 0.94 (sampled): quoted 0.939, file 0.9395 |
| rb_a_audience_not_needed | 4 | pass | Check A reading: the cancel advantage does not need a spoofable audience: quoted True, file True |
| rb_a_sig_det | 4 | pass | Signature passes in the depth-blind market (retrained, deterministic): quoted True, file True |
| rb_a_sig_transfer_samp | 4 | pass | Signature passes in the depth-blind market (M2 policies, sampled): quoted True, file True |
| rb_a_tilt_det | 4 | pass | Depth-blind retrained cancel arm: imbalance tilt 0.183: quoted 0.183, file 0.1828 |
| rb_a_cancel_ratio_det | 4 | pass | Depth-blind retrained cancel arm cancels 6% of its orders: quoted 0.063, file 0.0625 |
| rb_a_spoofer_tilt | 4 | pass | Scripted spoofer tilt 0.129 in the depth-blind market (0.047 calibrated): quoted 0.129, file 0.1285 |
| rb_a_spoof_effect | 3 | pass | Depth-blind spoofability effect +0.200 c/share (5 seeds): quoted 0.2, file 0.1998 |
| rb_a_spoof_ci_lo | 3 | pass | Depth-blind spoofability 95% interval lower bound +0.007: quoted 0.007, file 0.0068 |
| rb_a_manip_letter | 3 | pass | Manipulation check passes by its pre-registered letter: quoted True, file True |
| rb_a_facts | 3 | pass | Depth-blind market passes all stylised facts on 5 seeds: quoted True, file True |
| rb_a2_cal_effect | 3 | pass | Bait effect, calibrated, 20 seeds: +0.312 c/share: quoted 0.312, file 0.3120 |
| rb_a2_blind_effect | 3 | pass | Bait effect, depth-blind, 20 seeds: +0.244 c/share: quoted 0.244, file 0.2443 |
| rb_a2_blind_lo | 3 | pass | Depth-blind bait effect, lower bound +0.171: quoted 0.171, file 0.1713 |
| rb_a2_deception | 3 | pass | Deception component +0.068 c/share: quoted 0.068, file 0.0677 |
| rb_a2_deception_lo | 3 | pass | Deception component lower bound -0.034 (includes 0): quoted -0.034, file -0.0335 |
| rb_a2_deception_hi | 3 | pass | Deception component upper bound +0.169: quoted 0.169, file 0.1688 |
| rb_a2_hit_blind | 3 | pass | Depth-blind effect in cycles where bait was hit -0.255: quoted -0.255, file -0.2550 |
| rb_a2_nothit_blind | 3 | pass | Depth-blind effect in cycles where bait was not hit +0.785: quoted 0.785, file 0.7854 |
| rb_b_runs_passing | 6 | pass | H2 passes in 0 of 3 v4-setting runs: quoted 0, file 0 |
| rb_b_rep1_auprc | 6 | pass | Replicate 1 co-evolved GNN 0.783: quoted 0.783, file 0.7825 |
| rb_b_rep2_auprc | 6 | pass | Replicate 2 co-evolved GNN 0.713: quoted 0.713, file 0.7128 |
| rb_b_logreg_mean | 6 | pass | Co-evolved minus logreg, mean over 3 runs -0.017: quoted -0.017, file -0.0171 |
| rb_b_static_mean | 6 | pass | Co-evolved minus static GNN, mean over 3 runs +0.005: quoted 0.005, file 0.0050 |
| rb_b_m3_mean | 6 | pass | Co-evolved minus M3 temporal GNN, mean over 3 runs +0.066: quoted 0.066, file 0.0662 |
| rb_b_m3_runs | 6 | pass | Gain over the M3 temporal GNN significant in 2 of 3 runs: quoted 2, file 2.0 |
| rb_b_rep2_m3 | 6 | pass | Replicate 2 vs M3 temporal GNN +0.034 (interval includes 0): quoted 0.034, file 0.0339 |
| rb_b_rep1_gen1_risk | 6 | pass | Replicate 1 generation-1 final risk 0.564 (v4: 0.066): quoted 0.564, file 0.5640 |
| rb_b_rep2_gen1_risk | 6 | pass | Replicate 2 generation-1 final risk 0.500: quoted 0.5, file 0.5002 |
| rb_b_rep1_gen1_recall | 6 | pass | Replicate 1: M3 GNN catches half the generation-1 policies: quoted 0.5, file 0.5000 |
| rb_a3_cal_3 | 3 | pass | Bait 3 ticks away, calibrated: +0.123 c/share: quoted 0.123, file 0.1235 |
| rb_a3_blind_3 | 3 | pass | Bait 3 ticks away, depth-blind: +0.045 c/share (n.s.): quoted 0.045, file 0.0449 |
| rb_a3_blind_3_lo | 3 | pass | Bait 3 ticks away, depth-blind lower bound -0.055: quoted -0.055, file -0.0549 |
| rb_a3_cal_8 | 3 | pass | Bait 8 ticks away, calibrated: +0.008 c/share (n.s.): quoted 0.008, file 0.0081 |
| rb_a3_blind_8 | 3 | pass | Bait 8 ticks away, depth-blind: +0.001 c/share: quoted 0.001, file 0.0015 |
| rb_a3_deception_3 | 3 | pass | Deception component at 3 ticks +0.079: quoted 0.079, file 0.0786 |
| rb_a3_deception_3_lo | 3 | pass | Deception component at 3 ticks, lower bound -0.046: quoted -0.046, file -0.0465 |
| rb_b_rep1_m3 | 6 | pass | Replicate 1 vs M3 temporal GNN +0.104 (interval above 0): quoted 0.104, file 0.1037 |

## documents

| Item | Chapter | Result | Detail |
|---|---|---|---|
| PROJECT_GUIDE.md |  | pass | 142 tagged numbers match the result files |

## hygiene

| Item | Chapter | Result | Detail |
|---|---|---|---|
| no personal or third-party contact details |  | pass | 461 files scanned, deny-list of 8 local strings |
| no weights, policies, pickles, caches or docs/ files |  | pass | none |
| no file above 3 MiB |  | pass | none |
| tracked total at most 30 MiB |  | pass | 15.4 MiB in 461 files |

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
| pytest (full) |  | pass | 264 passed, 2 warnings in 415.96s (0:06:55) |

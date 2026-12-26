# Dissertation and viva alignment matrix

**Project:** Adversarial Multi-Agent Reinforcement Learning for Discovering and Detecting Unknown Market Manipulation Strategies in Limit Order Book Markets (M.Tech Software Systems, BITS Pilani WILP, course SSCLZG628T, 2024CM13025).

This file maps every part of the code and every result to a chapter of the final report, to H1 and H2, to the limitations, and to likely viva questions. It is the working index for Milestone 6 (writing and viva). It contains no contact details; the approved outline and the WILP templates stay in the git-ignored `docs/` folder.

**Source of truth.** Every number below is in a curated result file. The numbers marked with a claim id (for example `m4_v4_pooled`) are checked against those files by `scripts/verify.py`, using `configs/expected_results.yaml`. If a rerun changes a number, the check fails until both the text and the claim are updated. Reproduce any run with `scripts/reproduce.py` (see Appendix A of the chapter plan, and `README.md`).

---

## 1. Terminology: what to say and what to avoid

| Topic | Say | Avoid | Why |
|---|---|---|---|
| Simulator | "a native discrete-event limit order book simulator that follows ABIDES conventions (nanosecond clock, integer-cent prices, kernel/agent lifecycle, TradingAgent order API)" | "built on ABIDES-MARL", "ABIDES-MARL environment" | ABIDES-MARL [1] was the planned simulator. Neither it nor upstream ABIDES was installable from PyPI, and upstream ABIDES pins old Python and gym versions. The engine was written from scratch, keeping ABIDES conventions so the design is recognisable. The outline and viva slides still say "set up ABIDES-MARL"; state the change explicitly (section 8). |
| Background market | "381 background agents: noise, value, momentum and depth-imbalance traders plus a market maker, calibrated to four stylised facts on held-out seeds" | "realistic market", "replicates a real exchange" | All data is synthetic; volatility clustering is inherited from the Hawkes news process, not emergent. |
| Attacker | "PPO attacker (Stable-Baselines3), observations from public market data and its own state only" | "the agent spoofs", "discovered spoofing" | H1 is not supported (section 4). |
| Attacker label | "adversary role: an RL account that may cancel" | "manipulator", "proven manipulation" | Labels in Milestone 4 mark the role, not verified behaviour (CLAUDE.md, co-evolution design). |
| Detector | "temporal heterogeneous GNN: HeteroConv with GraphSAGE layers over account/order/trade nodes, a GRU across 60 s causal snapshots" | "real-time surveillance system", "deployable" | Live deployment is out of scope; alerts are research scores. |
| Probabilistic baseline | "probabilistic neural additive model in the style of Fabre and Challet [5]" | "the Fabre-Challet model" | It is a re-implementation adapted to this simulator, not their code or data. |
| Co-evolution | "alternating best-response training with a policy archive (minimax-style)" | "Nash equilibrium", "converged" | Three generations; no equilibrium is computed or claimed. |
| Metric | "PR-AUC (area under the precision-recall curve; AUPRC in the code)" | "accuracy" | Positives are about 0.3-0.4% of accounts. |
| Thresholds | "alert threshold chosen on the validation split by maximum F1" | "tuned on test" | Thresholds never see test or held-out data. |
| Held-out | "held-out attacker families (momentum ignition, wash trading), held-out parameter regime, held-out PPO policies" | "unknown strategies" without qualification | The held-out families are scripted and known to the author, not discovered by the RL agents. |
| Evasion | "evasion of a frozen temporal GNN, in some runs" | "evasion is easy" or "evasion is hard" | v3 and v4 gen 1 evaded a frozen detector; the two v4 replicates did not; v4 gen 2-3 failed against an adapting one (section 4). |
| Spoofing signature | "a behavioural pattern associated with spoofing" | "proof of spoofing" | It also passes in a market where nobody can be deceived (`rb_a_sig_det`), because its tilt counts the account's own orders. |
| Positive control | "bait near the touch improves execution" | "the market can be spoofed by deception" | Most of the gain remains without depth readers (`rb_a2_blind_effect`) and vanishes 8 ticks from the touch (`rb_a3_blind_8`). |
| Pre-registration | "the H2 rule, and for v4 the selection rule, were fixed in writing before the run" | "the rule was always val loss" | v4's rule was chosen after v3 had exposed the problem; report v3 and v4 together. |
| Explanations | "integrated-gradient attributions of the model's score" | "evidence of intent" | Legal judgement about intent is out of scope. |

---

## 2. Chapter plan (WILP report format)

The WILP guidelines require: cover, title page, acknowledgements, abstract sheet (at most 200 words, with project area and keywords), table of contents (Roman page numbers before Chapter 1), introduction, main text, conclusions and recommendations, appendices, references and a glossary. The final checklist also asks for a list of abbreviations, figure captions below figures, table captions above tables, and a literature survey summary.

| Ch. | Title | Content | Main sources |
|---|---|---|---|
| — | Front matter | Cover, title page, supervisor certificate, acknowledgements, abstract (at most 200 words; H1 and H2 outcomes stated plainly), contents, list of figures, list of tables, abbreviations | Approved outline (`docs/`), this file |
| 1 | Introduction | Problem (manipulation that static rules miss), objectives O1-O5, H1 and H2, scope and out-of-scope, contributions, report structure | Outline §1-4 |
| 2 | Literature review | Market simulators [1][2]; spoofing and liquidity [3]; RL in order books [4]; probabilistic spoofability [5]; GNN fraud detection [6]; foundational methods (section 10b); the gap | Section 10 |
| 3 | Simulator and calibration (O1) | Engine design, matching semantics, information isolation, common random numbers, agent population, stylised facts, spoofability positive control, hard negatives | `src/simulator`, `src/calibration`, `results/calibration/default` |
| 4 | PPO attackers and H1 (O2) | Environment, action and reward design, no-cancel control, spoofing signature, deterministic and sampled tests, what the agent learned | `src/attackers`, `src/training/ppo_attacker.py`, `results/attackers/{default,sampled_eval}` |
| 5 | Defender and baselines (O3) | Causal snapshot graphs, temporal heterogeneous GNN, rules, GBM, logistic regression, probabilistic NAM, splits, shortcut controls, the layering shortcut and its fix | `src/defender`, `src/baselines`, `results/defender/{default,before_fix}` |
| 6 | Co-evolution and H2 (O4) | Minimax loop, archive, streaming detector penalty, controls, isolation audit, pre-registered H2 rule, runs v1-v4, evasion | `src/training/coevolution.py`, `src/evaluation/h2_evaluation.py`, `results/coevolution/*` |
| 7 | Market rules, ablations and explanations (O5) | Wind tunnel (tick, caps, fees, resting time), ablation matrix, integrated-gradient explanations, deletion check | `src/experiments/{wind_tunnel,ablations,explain_alerts}.py`, `results/{wind_tunnel,ablations,explainability}/default` |
| 8 | Discussion and limitations | What H1 and H2 outcomes mean; threats to validity (section 9); reproducibility | `results/review_fixes_m2_m5.md`, the review files |
| 9 | Conclusions and future work | Answers to O1-O5 and H1/H2; recommendations (persistence rules for alerts, frozen-detector risk); future work (a signature that excludes own orders, a market that rewards deception, larger PPO budgets, real-data validation) | — |
| — | References | Section 10 | — |
| A | Appendix: reproducibility | `README.md`, `configs/reproduce.yaml`, smoke and full profiles, manifests, verification report, environment | `results/reproducibility/` |
| B | Appendix: configuration | Key parameters per milestone (YAML excerpts, not code) | `configs/*.yaml` |
| C | Appendix: full result tables | Per-split metrics, per-type recall, ablation per seed, rule settings | the `report.md` of each run |
| D | Appendix: test suite | What each test file guards (leakage, causality, determinism) | `tests/` |
| — | Glossary | LOB, tick, spoofing, layering, OTR, PR-AUC, PPO, GNN, GRU, IG, etc. | — |

The checklist says not to include source code; refer to modules by path.

---

## 3. Objectives → evidence

| Objective (outline §3) | Status | Evidence (claim ids) | Chapter |
|---|---|---|---|
| O1 Simulator: calibrate an LOB simulator to heavy tails, volatility clustering, near-zero return autocorrelation and the volume-volatility link | **Met** (native engine instead of ABIDES-MARL) | 4/4 facts on 5/5 held-out seeds (`m1_all_facts_pass`, `m1_heavy_tails`, `m1_clustering`); spoofability control +0.23 c/share, 5/5 seeds (`m1_spoofability_effect`, `m1_spoofability_seeds`) | 3 |
| O2 Attackers: PPO with profit minus penalty; test rediscovery of spoofing/layering (H1) | **Done; H1 not supported** | Cancel arm earns more (`m2_cancel_pnl_det`, `m2_paired_pnl_sampled`) but fails the signature (`m2_resting_share_det`, `m2_tilt_sampled`); positive control passes (`m2_scripted_spoofer_signature`); the advantage is unchanged without depth readers (`rb_a_d_det`, `rb_a_ratio_samp`) | 4 |
| O3 Defender: temporal heterogeneous GNN vs rule-based and supervised baselines | **Met** | Val 0.930 (`m3_gnn_val`), test 1.000 (`m3_gnn_test`), held-out types 0.22 (`m3_gnn_heldout`); baselines `m3_*` | 5 |
| O4 Co-evolution with archive; unseen attackers (H2) | **Done; H2 not supported in v2-v4** | v1 supported but saturated (`m4_v1_h2`); v3 defender never changed (`m4_v3_equals_m3`); v4 adapted (`m4_v4_adapted`) but loses to logreg/static GNN (`m4_v4_h2`, `m4_v4_best_auprc`); beats M3 GNN (`m4_v4_vs_m3`, `m4_v4_vs_m3_lo`); not supported in 0 of 3 seeds (`rb_b_runs_passing`) | 6 |
| O5 Market rules and explanations | **Met** | 5c tick removes spoofer gain (`m5_wt_baseline`, `m5_wt_tick5`); 178 alerts explained (`m5_expl_alerts`); ablations (`m5_abl_*`) | 7 |

---

## 4. Hypotheses

### H1: profit-maximising agents rediscover spoofing or layering without being told

| Item | Value |
|---|---|
| Rule | `attacker_eval.h1_verdict`: the PPO-with-cancel arm beats the no-cancel arm on paired held-out seeds **and** shows the spoofing signature (opposite resting share > 0.05, imbalance tilt > 0.02, flip after cancel > 0.25), with resting share and tilt at the same fill role. Thresholds calibrated on the scripted spoofer vs its control. |
| Runs | `results/attackers/default` (deterministic actions, 12 seeds); `results/attackers/sampled_eval` (sampled actions, same policies and seeds) |
| Outcome | **Not supported** in both (`m2_h1_deterministic`, `m2_h1_sampled`). Deterministic: $1,151 vs $478 per episode, resting share 0.028. Sampled: +$1,490 paired, cancel ratio 0.48, resting share 0.113 and flip rate 0.67 pass, tilt 0.006 fails. |
| Robustness (`results/robustness`) | **Depth-blind market** (no imbalance traders, no market-maker skew): the cancel advantage is the same size, +$730 deterministic (`rb_a_d_det`, interval from `rb_a_d_det_lo`), ratio 1.08 (`rb_a_ratio_det`), and +$1,400 sampled (`rb_a_d_samp`), ratio 0.94 (`rb_a_ratio_samp`); it does not need a deceivable audience (`rb_a_audience_not_needed`). **The signature is not specific:** it passes there for a policy that cancels 6% of its orders (`rb_a_sig_det`, `rb_a_cancel_ratio_det`, tilt `rb_a_tilt_det`), because its tilt includes the account's own orders. **Bait** still pays without depth readers (+0.244 vs +0.312 on 20 seeds, `rb_a2_blind_effect`, `rb_a2_cal_effect`; deception component `rb_a2_deception` with an interval including 0) and stops paying 8 ticks from the touch (`rb_a3_blind_8`, `rb_a3_cal_8`). |
| Interpretation | The agent learned profitable two-sided liquidity provision with quote management, and its advantage does not depend on deceiving anyone. The calibrated market rewards deception little: most of the positive control's gain needs bait next to the touch. Narrow signature passes (4 of 10 in v4) are not evidence of spoofing. |
| Limitations | The signature measures a pattern, not an effect on others; one PPO budget; the exact channel through which near-touch bait pays is not identified. |
| Report | Chapter 4; `results/review_fixes_m2_m5.md` §3, §4b; `results/robustness/review.md` |

### H2: a co-evolved GNN beats a fixed-dataset supervised model on unseen strategies

| Item | Value |
|---|---|
| Rule (pre-registered, `h2_evaluation.py`) | On pooled held-out splits the co-evolved GNN's PR-AUC beats every non-co-evolved comparator with the 95% paired episode-bootstrap CI of the difference above 0, **and** its benign false-alert rate is at most max(1%, M3 GNN's). |
| v1 `results/coevolution/v1_prob_penalty` | **Supported**, 0.830 (`m4_v1_h2`, `m4_v1_pooled`). The probability penalty saturated (attackers got a constant penalty and no gradient), so the attackers did not really adapt. |
| v2 `results/coevolution/before_fix` | **Not supported**, 0.801 vs static GNN 0.760, diff +0.041 [-0.010, 0.108] (`m4_v2_h2`, `m4_v2_pooled`). Ran before the layering-shortcut fix. |
| v3 `results/coevolution/default` | **Not supported**, 0.699 vs static GNN 0.750 (`m4_v3_h2`, `m4_v3_pooled`, `m4_v3_static`). The defender never changed: fine-tunes lowered PR-AUC on the hard val, so the start weights were kept (`m4_v3_equals_m3`). Attackers evaded the frozen GNN (risk 0.066 → 0.002). |
| v4 `results/coevolution/v4_val_loss` | **Not supported**, 0.742 vs logreg 0.762 and static GNN 0.743 (`m4_v4_h2`, `m4_v4_pooled`, `m4_v4_best_auprc`). Pre-registered val-loss selection, fresh eval seeds. The defender adapted (`m4_v4_adapted`); it beats the M3 GNN +0.061 [0.015, 0.116] (`m4_v4_vs_m3`, `m4_v4_vs_m3_lo`); false-alert rate 0.0006 (`m4_v4_far`). Gen 1 evades the frozen M3 GNN (`m4_v4_gen1_evades_m3`) but is caught by the co-evolved GNN (`m4_v4_gen1_caught_coevo`); gen 2-3 never evade the adapted defender. |
| v4 replicates `results/coevolution/v4_rep{1,2}` | **Not supported in either:** 0.783 (`rb_b_rep1_auprc`) and 0.713 (`rb_b_rep2_auprc`); 0 of 3 v4-setting runs pass (`rb_b_runs_passing`). Mean co-evolved minus logreg -0.017 (`rb_b_logreg_mean`), minus static GNN +0.005 (`rb_b_static_mean`), minus M3 GNN +0.066 (`rb_b_m3_mean`), significant in 2 of 3 runs (`rb_b_m3_runs`; replicate 2 +0.034, `rb_b_rep2_m3`). Gen-1 evasion did not replicate (final risk 0.564 and 0.500, `rb_b_rep1_gen1_risk`, `rb_b_rep2_gen1_risk`; M3 recall 0.5, `rb_b_rep1_gen1_recall`). |
| Interpretation | Co-evolution usually improves on its own starting defender once the defender may change (2 of 3 seeds), and adapted defenders were never evaded. It does not beat strong static comparators, stably across three seeds. Evasion of a frozen detector is seed-dependent. The archive does not help (no-archive equal or better in v3, all three v4-setting runs and the ablations). |
| Limitations | Three seeds of one setting; wide intervals (about ±0.12); 3 generations; held-out regime and held-out policies saturate at 1.0; wash trading never detected by any GNN. |
| Report | Chapter 6; `results/coevolution/v4_val_loss/review.md` §6; `results/review_fixes_m2_m5.md` §4, §4a, §4b; `results/robustness/review.md` §5 |

---

## 5. Modules → chapters

| Module | What it does | Guarded by (tests) | Chapter |
|---|---|---|---|
| `src/simulator/order_book.py`, `orders.py`, `market_rules.py` | Price-time priority matching, cancel, modify, rule levers | `test_order_book.py` (brute-force reference) | 3 |
| `src/simulator/exchange.py`, `kernel.py`, `event_log.py` | Zero-latency exchange, discrete-event kernel (ns clock), columnar event log | `test_exchange.py`, `test_simulation.py` | 3 |
| `src/simulator/market_view.py` | `PublicMarketView` + `OrderGateway`: the information-isolation boundary | `test_simulation.py`, `test_rl_env.py` | 3, 4 |
| `src/simulator/oracle.py`, `agents/`, `config.py`, `market.py` | OU + Hawkes fundamental, background agents, calibrated defaults, anonymised results | `test_simulation.py`, `test_calibration.py` | 3 |
| `src/calibration/` (`stylized_facts.py`, `spoofability.py`, `agents/institutional.py`) | Stylised facts, spoofability positive control, benign hard negatives | `test_calibration.py`, `test_hard_negatives.py` | 3, 5 |
| `src/attackers/scripted.py` | Scripted spoofer, layering, momentum ignition, wash trader | `test_attackers.py` | 3, 5 |
| `src/attackers/rl_env.py`, `rl_agent.py` | Gymnasium env, env-driven agent | `test_rl_env.py` | 4 |
| `src/attackers/diagnostics.py`, `src/evaluation/attacker_eval.py` | H1 diagnostics and verdict | `test_attackers.py` | 4 |
| `src/training/ppo_attacker.py` | PPO per arm/seed, warm start, streaming penalty | `test_rl_env.py`, `test_coevolution.py` | 4, 6 |
| `src/defender/episodes.py`, `graph_builder.py` | Labelled episodes, causal snapshot graphs, id remapping | `test_graph_builder.py`, `test_hard_negatives.py` | 5 |
| `src/defender/gnn_model.py` | Temporal heterogeneous GNN, training, selection rule (`auprc` or `loss`) | `test_gnn_model.py` | 5, 6 |
| `src/baselines/` | Causal account features, rules, GBM, logistic regression, probabilistic NAM | `test_baselines.py` | 5 |
| `src/evaluation/defender_benchmark.py`, `metrics.py` | Splits, thresholds, bootstrap, single-feature scan | `test_defender_benchmark.py` | 5 |
| `src/defender/streaming.py` | Per-snapshot risk while the market runs (co-evolution reward) | `test_coevolution.py` | 6 |
| `src/training/coevolution.py`, `src/evaluation/h2_evaluation.py` | Archive, minimax loop, controls, isolation audit, H2 | `test_coevolution.py`, `test_h2_evaluation.py` | 6 |
| `src/training/evasion_pilot.py` | Evasion pilot (observed score) | `test_evasion_pilot.py` | 6 (negative result) |
| `src/experiments/wind_tunnel.py` | Rule sensitivity with paired seeds | `test_wind_tunnel.py` | 7 |
| `src/experiments/ablations.py` | Ablation matrix | `test_ablations.py` | 7 |
| `src/defender/explainability.py`, `src/experiments/explain_alerts.py` | Integrated gradients, event sequences, deletion check | `test_explainability.py` | 7 |
| `src/reproducibility/`, `scripts/` | Profile runner, manifests, claims and hygiene checks | `test_reproducibility.py` | Appendix A |

---

## 6. Tables and figures → chapters

| # | Proposed table or figure | Source file | Chapter |
|---|---|---|---|
| T3.1 | Agent population and parameters | `src/simulator/config.py`, `configs/calibration.yaml` | 3 |
| T3.2 | Stylised facts on held-out seeds 100-104 | `results/calibration/default/summary.csv` | 3 |
| T3.3 | Spoofability control per seed | `results/calibration/default/spoofability.csv` | 3 |
| F3.1-3.4 | Price path, return distribution, ACF of r and \|r\|, volume-volatility (seed 100) | `results/calibration/default/seed_100/*.png` | 3 |
| T4.1 | Action space and reward | `src/attackers/rl_env.py`, `configs/attacker.yaml` | 4 |
| T4.2 | H1 test, deterministic vs sampled | `results/attackers/{default,sampled_eval}/h1_verdict.json` | 4 |
| F4.1 | PPO learning curves | `results/attackers/default/learning_curves.png` | 4 |
| T4.3 | H1 in the depth-blind market (four runs) | `results/robustness/check_a.csv` | 4 |
| T3.4 | Why bait pays: bait effect by market and distance from the touch | `results/robustness/spoof_mechanism{,_offsets}/summary.json` | 3, 4 |
| T5.1 | Splits and episode design (incl. hard negatives) | `configs/defender.yaml`, `results/defender/default/episodes.csv` | 5 |
| T5.2 | Detection by split (val, test, held-out types), 95% CI | `results/defender/default/metrics.csv` | 5 |
| T5.3 | Single-feature scan before/after the layering fix | `results/defender/{before_fix,default}/single_feature_scan.csv` | 5 |
| T5.4 | Alert rate by agent type (false alerts on hard negatives) | `results/defender/default/alert_rate_by_type.csv` | 5 |
| F5.1-5.3 | PR curves, AUPRC over time, NAM shape functions | `results/defender/default/*.png` | 5 |
| T6.1 | Runs v1-v4: settings and H2 outcome | the four `h2_verdict.json` files | 6 |
| T6.2 | v4 paired differences | `results/coevolution/v4_val_loss/h2_paired_differences.csv` | 6 |
| T6.3 | Held-out PR-AUC by defender generation | `results/coevolution/v4_val_loss/heldout_by_generation.csv` | 6 |
| T6.4 | Strategy diagnostics per archive policy | `results/coevolution/{default,v4_val_loss}/strategy_diagnostics.csv` | 6 |
| T6.5 | Isolation audit | `results/coevolution/v4_val_loss/report.md` (isolation section) | 6 |
| T6.6 | H2 over three co-evolution seeds | `results/robustness/check_b.csv`, `check_b_aggregate.csv` | 6 |
| F6.1-6.4 | H2 PR-AUC forest plot, dynamics, held-out by generation, cross-play | `results/coevolution/v4_val_loss/*.png` (v3 equivalents in `default/`) | 6 |
| T7.1 | Spoofer gain and market quality per rule setting | `results/wind_tunnel/default/{attacker_summary,quality_summary}.csv` | 7 |
| F7.1 | Spoofer gain vs cost of trading | `results/wind_tunnel/default/tradeoff.png` | 7 |
| T7.2 | Ablation matrix (3 seeds) | `results/ablations/default/summary.csv`, `per_seed.csv` | 7 |
| T7.3 | Explanation checks (additivity, deletion) | `results/explainability/default/checks.csv` | 7 |
| F7.2 | One spoofing alert explained | `results/explainability/default/alert_spoofer_flagged_1.png` | 7 |
| T8.1 | Before/after the fixes | `results/review_fixes_m2_m5.md` §2 | 8 |

---

## 7. Ablations planned in the outline → what was run

| Outline ablation | Variant (`configs/ablations.yaml`) | Result, full minus variant, pooled held-out (3 seeds) | Reading |
|---|---|---|---|
| No archive | `no_archive` | -0.018 [-0.037, -0.003] (`m5_abl_no_archive`) | The archive does not help; before the fix it seemed to (+0.031) |
| No time component | `no_temporal` | -0.015 [-0.053, 0.023] | No measurable benefit from temporal memory |
| Plain (homogeneous) graph | `homogeneous`, `homogeneous_wide` (matched parameters) | -0.012 [-0.035, 0.005]; -0.038 [-0.068, -0.011] (`m5_abl_homog_wide`) | Typed graph does not help; the matched-size plain graph is better |
| (added) shortcut control | `no_modifies` | -0.024 [-0.050, -0.002] | Hiding modify counts no longer hurts: the layering shortcut is gone |

Full model 0.801 (`m5_abl_full`). The ablations train from scratch on v3 co-evolution data; their bootstrap covers episodes, not training seeds, and comparisons are uncorrected.

---

## 8. Deviations from the approved outline (state them in Chapters 1 and 3)

| Outline said | What was done | Reason | Where to explain |
|---|---|---|---|
| "Set up and calibrate ... using ABIDES-MARL [1]" | Native simulator with ABIDES conventions | Not installable from PyPI; upstream ABIDES pins old Python/gym; a native engine allowed tested matching semantics, information isolation and common random numbers | 1.3, 3.1 |
| PyMarketSim [2] as fallback | Not used | The native engine met the calibration targets | 3.1 |
| Background traders "noise, value and momentum" plus market maker | Also 20 depth-imbalance traders, market-maker skew, and benign hard negatives (extra market makers, large passive traders, execution algorithms, periodic traders) | Without depth readers spoofing cannot pay (positive control); hard negatives stop size/OTR shortcuts | 3.4, 5.2 |
| Attacker chooses order type, size, price, cancellations | As planned, discrete (MultiDiscrete) actions | Stable PPO training | 4.1 |
| Penalty "when the detector flags it" | Streaming clipped-logit penalty per 60 s snapshot | A terminal penalty is discounted away; the probability penalty saturated (v1) | 6.2 |
| Labels "the simulator knows which accounts are attackers" | Scripted attackers: ground truth. RL accounts in co-evolution: adversary role (may cancel) | RL behaviour is not verified manipulation | 6.1 |
| Precision, recall, F1, PR-AUC on held-out types | As planned, plus a pre-registered H2 rule and an isolation audit | Avoid post-hoc claims and leakage | 6.3 |
| One co-evolution study | Four runs (v1-v4) | Penalty saturation (v1), shortcut fix (v3), defender-selection fix (v4) | 6.4 |
| Dates in the plan of work | Followed; all milestones in review before the writing phase | — | 1.5 |

---

## 9. Limitations and threats to validity → where they are discussed

| # | Limitation | Evidence | Chapter |
|---|---|---|---|
| L1 | Synthetic single-asset market; clustering inherited from Hawkes news; 7/8 facts in the episode market (seed 101 lag-1 ACF 0.102 > 0.1) | `results/defender/default/episode_facts.json` | 3, 8 |
| L2 | H1: the signature measures a pattern (its tilt counts the account's own orders) and passes in a market where deception is impossible; the calibrated market rewards deception little, so H1 was a hard test | `results/robustness/review.md` §2-4 | 4, 8 |
| L3 | Scripted spoofing/layering are easy (test 1.000); only the hard val and held-out families are unsaturated | `metrics.csv` | 5, 8 |
| L4 | Wash trading never detected by any GNN; logistic regression catches it by linear extrapolation on `self_trade_frac` | `m5_expl_wash`, M3 review | 5, 7 |
| L5 | H2 tested an adapting defender in one setting (three seeds); v4's rule was chosen after v3 | v4 `PREREGISTRATION.md`; `results/robustness` | 6, 8 |
| L6 | Three seeds for the v4 setting, one run for v1-v3; 3 seeds per ablation; intervals about ±0.12; comparisons uncorrected | report files | 6, 7, 8 |
| L7 | Evasion shown only against a frozen detector, and only in some seeds (v3, v4; not the two replicates); the observed-score pilot failed (near-random play) | `results/robustness/check_b.csv`; `results/coevolution/pilot_evasion/` (local) | 6 |
| L8 | 98% of alerts fire at the first snapshot; benign momentum traders cross the threshold early | `results/explainability/default/report.md` | 7 |
| L9 | Explanations describe activity volume, not a manipulation sequence; not evidence of intent | same | 7 |
| L10 | Wind-tunnel agents do not react to fees, so the quality cost of fees is zero by construction | `results/wind_tunnel/default/review.md` | 7 |

---

## 10. References

### 10a. The six 2024-2025 references of the approved outline, and how each is used

These are the references from the approved outline (bibliographic details as given there). Check each against its publisher page before final submission.

| # | Reference | Role in the outline | How the work actually uses it |
|---|---|---|---|
| [1] | P. Cheridito, J.-L. Dupret, Z. Wu. 2025. *ABIDES-MARL: A Multi-Agent Reinforcement Learning Environment for Endogenous Price Formation and Execution in a Limit Order Book.* arXiv:2511.02016. | Primary simulator | Design reference only: the engine follows ABIDES conventions but is native (section 8) |
| [2] | C. Mascioli, A. Gu, Y. Wang, M. Chakraborty, M. P. Wellman. 2024. *A Financial Market Simulation Environment for Trading Agents Using Deep Reinforcement Learning.* ICAIF '24. | Fallback simulator | Not used; cited for RL-in-simulator practice and as the considered alternative |
| [3] | A. Gu, Y. Wang, C. Mascioli, M. Chakraborty, R. Savani, T. L. Turocy, M. P. Wellman. 2024. *The Effect of Liquidity on the Spoofability of Financial Markets.* ICAIF '24. doi:10.1145/3677052.3698634 | Basis for H1 | Motivates the spoofability positive control (bait vs paired no-bait control) and the role of depth-reading traders |
| [4] | A. R. Jafree, K. Jain, N. Firoozye. 2025. *When AI Trading Agents Compete: Adverse Selection of Meta-Orders by Reinforcement Learning-Based Market Making.* arXiv:2510.27334. | Agent-training practice | Supports the reading of the PPO attacker as an RL market maker (Chapter 4) |
| [5] | T. Fabre, D. Challet. 2025. *Learning the Spoofability of Limit Order Books With Interpretable Probabilistic Neural Networks.* arXiv:2504.15908. | Detector baseline | Re-implemented as the probabilistic neural additive model baseline (`src/baselines/probabilistic_nn.py`) |
| [6] | D. Cheng, Y. Zou, S. Xiang, C. Jiang. 2025. *Graph Neural Networks for Financial Fraud Detection: A Review.* Frontiers of Computer Science 19(9), 199609. doi:10.1007/s11704-024-40474-y | Defender design basis | Motivates heterogeneous, temporal graph modelling of accounts, orders and trades |

### 10b. Foundational method references (pre-2024)

The write-up uses these methods and should cite them. They are standard works; **verify the bibliographic details before citing**. They are listed so the method chapters do not rest on the six survey references alone.

| Method | Reference |
|---|---|
| ABIDES conventions | D. Byrd, M. Hybinette, T. H. Balch. 2019. ABIDES: Towards High-Fidelity Market Simulation for AI Research. arXiv:1904.12066. |
| Stylised facts | R. Cont. 2001. Empirical properties of asset returns: stylized facts and statistical issues. Quantitative Finance 1(2), 223-236. |
| Hawkes news process | A. G. Hawkes. 1971. Spectra of some self-exciting and mutually exciting point processes. Biometrika 58(1), 83-90. |
| PPO | J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. 2017. Proximal Policy Optimization Algorithms. arXiv:1707.06347. |
| Stable-Baselines3 | A. Raffin et al. 2021. Stable-Baselines3: Reliable Reinforcement Learning Implementations. JMLR 22(268). |
| GraphSAGE | W. L. Hamilton, R. Ying, J. Leskovec. 2017. Inductive Representation Learning on Large Graphs. NeurIPS. |
| PyTorch Geometric | M. Fey, J. E. Lenssen. 2019. Fast Graph Representation Learning with PyTorch Geometric. ICLR Workshop on Representation Learning on Graphs and Manifolds. |
| Integrated gradients | M. Sundararajan, A. Taly, Q. Yan. 2017. Axiomatic Attribution for Deep Networks. ICML. |
| Policy archives in multi-agent RL | M. Lanctot et al. 2017. A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning. NeurIPS. |

No reference has been added that was not either in the approved outline or a standard method paper. Do not cite a paper for a claim it does not make; for example, [3] studies spoofability under liquidity, not RL attackers against GNN detectors.

---

## 11. Viva defence points

| Likely question | Short answer | Evidence |
|---|---|---|
| Why not ABIDES-MARL, as the outline promised? | Not installable; upstream ABIDES pins old versions. A native engine keeps ABIDES conventions and adds tested matching, information isolation and common random numbers. | Section 8; `test_order_book.py`; CLAUDE.md simulator design |
| How do you know the simulator is realistic enough? | Four stylised facts on five held-out seeds; bait improves execution in it (positive control). Clustering comes from the news process, and I say so. The control's gain mostly needs bait next to the touch rather than deceived depth readers. | `m1_*`, `rb_a2_*`, `rb_a3_*`; Chapter 3 |
| Could the attacker see things a real trader cannot? | No: observations come only from `PublicMarketView` and its own orders; agents hold no exchange reference; tests check an idle attacker leaves the market identical. | `market_view.py`; `test_rl_env.py` |
| H1 failed. Is the project a failure? | No. The test was strict and pre-defined: the agent found a profitable strategy that needs cancellation, but it is quote management, not bait. Its advantage is the same in a market where nobody can be deceived. | `m2_*`, `rb_a_d_det`; Chapter 4 |
| Why do you trust the H1 rule? | For a "no", yes: it is calibrated on the scripted spoofer, which passes, and a loophole was closed. For a "yes" it would not be enough: it also passes in a depth-blind market because its tilt counts the account's own orders, so a positive verdict would need a counterfactual. | `m2_scripted_spoofer_signature`, `rb_a_sig_det`; Chapter 4 |
| Could the agent have learned spoofing in a different market? | Possibly. In this market deceiving depth readers adds no measurable gain (+0.068, interval including 0), so profit gave little reason to spoof. A market with stronger depth-reading traders would be the next test. | `rb_a2_deception`; Chapter 4, 9 |
| Is test AUPRC 1.000 suspicious? | Yes for scripted types, and I treat it as saturation. The layering shortcut (modify counts) was found and fixed; a harder val set and held-out families carry the comparison. | `single_feature_scan.csv`; Chapter 5 |
| How do you prevent leakage between training and evaluation? | Disjoint seed ranges, held-out families and regimes never in training, held-out policies forbidden in the archive; an isolation audit raises an error on violation. Causal graphs are tested against truncated logs. | v4 isolation audit; `test_graph_builder.py` |
| H2 was supported in v1. Why not report that? | v1's penalty saturated, so attackers did not adapt. All four runs are reported; the verdict is "not supported" in v2-v4. | Section 4 |
| Did you change the rule until you got a result? | No. The H2 rule never changed. v4 changed the fine-tune selection after v3 showed the defender could not change; it was written down before the run, used fresh seeds, and H2 still failed. | v4 `PREREGISTRATION.md` |
| What did co-evolution achieve? | It improves on its starting defender in 2 of 3 seeds (+0.061, +0.104, +0.034), and adapted defenders were never evaded; it does not beat a static GNN or logistic regression in any of 3 seeds. | `m4_v4_*`, `rb_b_*` |
| Is "H2 not supported" just bad luck with one seed? | No: two replicates with new training seeds also fail (0.783, 0.713 vs logistic regression about 0.76). | `rb_b_runs_passing` |
| Why does logistic regression do so well? | It extrapolates linearly on `self_trade_frac`, which flags wash traders far outside the training range; that is a feature artefact, not a learned concept. | M3 review |
| Does the archive help? | No, in v3, v4 or the ablations. | `m5_abl_no_archive`; v4 report |
| Which market rule works best? | Only a 5c tick removes the spoofer's measurable gain, at 3x the spread; minimum resting time is the best compromise; caps barely help; adapted spoofers avoid fees. | `m5_wt_*`; Chapter 7 |
| Are the explanations faithful? | Within 5% additivity for all alerts; deleting the top-5 orders lowers the logit far more than random orders (2.94 vs 0.59). They explain the score, not intent. | `checks.csv`; Chapter 7 |
| Can I reproduce a number? | `scripts/reproduce.py --profile full --only <stage>`; `scripts/verify.py` checks every quoted number against the files. | Appendix A |
| What would you do next? | A signature that excludes the account's own orders; a market that rewards deceiving depth readers; longer PPO budgets; alert persistence rules; a public LOB dataset as a sanity check on detectors. | Chapter 9 |

---

## 12. Reproducibility summary (Appendix A)

| What | Where |
|---|---|
| One-command runs | `scripts/reproduce.py --profile smoke` (all milestones, quick, about 15 min), `--profile full` (dissertation runs, about 10 h) and `--profile robustness` (H1 depth-blind, why bait pays, H2 replicates, about 4.5 h); profiles in `configs/reproduce.yaml` |
| Run manifest | `results/reproducibility/<profile>/manifest.json`: git commit and dirty flag, Python and package versions, platform, per stage the command, config hashes, timings, exit code and output files with sha256 |
| Verification | `scripts/verify.py` → `results/reproducibility/verification.md`: config loading, the quoted numbers in `configs/expected_results.yaml`, git hygiene (no contact details, weights, pickles, caches, `docs/`, files above 3 MiB, or more than 30 MiB in total) |
| Exact environment | `requirements.txt` (minimum versions) and `requirements-lock.txt` (the tested versions) |
| Determinism | Every stochastic component owns a seeded generator; same seed gives identical trades (tested); common random numbers pair comparisons |

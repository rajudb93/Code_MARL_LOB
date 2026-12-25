> **Archived pre-fix run** (moved from `default/` on 24 Dec 2026). Paths below that say `default/` refer to this run as it was. The rerun after the Milestone 2-5 fixes (benign order amendments, harder validation) is in `default/`; see `results/review_fixes_m2_m5.md`.

# Milestone 3 Review Report: Temporal Heterogeneous GNN Defender and Baselines

Run: `configs/defender.yaml`, 3 December 2026 (rerun after the Milestone 2 changes).
Auto-generated tables: `report.md`. Raw numbers: `metrics.csv`, `alert_rate_by_type.csv`, `shortcut_features.csv`, `auprc_over_time.csv`.

## 0. Revision history

- **First run.** Built on scripted attackers only; Milestone 2 had not been implemented.
- **This run** (after Milestone 2 was added). The `LayeringAgent` now cancels its layers *before* its genuine trade (no more self-trades into its own bait). GNN model selection breaks validation-AUPRC ties with validation loss. Fitted detectors are saved to `detectors.pkl` (used by Milestone 2 to score PPO attackers). All episodes were regenerated.

## 1. What was built

| Requirement | Implementation |
|---|---|
| Leak-free temporal heterogeneous graphs | `src/defender/graph_builder.py`: `account`/`order`/`trade` nodes; `submits`, `cancels`, `matches` edges plus temporal `next` links (order to next order of the same account, trade to next trade). One snapshot per 60 s window. Features use events with `time <= t` only, and book context from the L1 sample *strictly before* each order or trade. The evaluation-only `fundamental` column is dropped. |
| Random account-id remapping per episode | `prepare_episode` applies a fresh permutation (`account_perm`). Ids are never features. Account nodes are all registered accounts in remapped order. |
| Realistic benign variety (no shortcuts) | `src/defender/episodes.py` + `src/simulator/agents/institutional.py`: 1–2 extra market makers with randomised quoting, 2–4 large passive traders (orders of 800–8000 shares, sometimes cancelled within seconds), 1–3 execution algos (cancel-replace pegging), 0–2 periodic traders (the spoofer's genuine trades without bait), and benign noise self-trades. Attacker parameters are randomised and overlap the benign ranges. All injected agents start at random times. |
| Temporal heterogeneous GNN | `src/defender/gnn_model.py`: per-type encoders, then 2 × `HeteroConv` (one `SAGEConv` per relation, including reverse relations) with residual connections and LayerNorm, then a `GRUCell` across snapshots, then an MLP giving a risk score per account per snapshot. Class-weighted BCE on every (snapshot, account) pair. This is the heterogeneous plus snapshot-recurrent family in Cheng et al. (2025). |
| Installation | CPU torch 2.15.0, torch_geometric 2.8.1 (pure Python, no scatter/sparse extensions needed), scikit-learn 1.9.1, on Python 3.13.7 / Windows. |
| (a) Rule-based baseline | `src/baselines/rule_based.py`: OTR, cancel ratio, large-order cancels (share of displayed depth), cancel-then-opposite-fill (imbalance/spoof), market-order burst, self-trading. Thresholds tuned on train. |
| (b) Supervised baseline | `src/baselines/supervised.py`: HistGradientBoosting and logistic regression on 21 causal per-account features (`src/baselines/features.py`). |
| (c) Interpretable probabilistic neural baseline | `src/baselines/probabilistic_nn.py`: two neural additive models, P(mid move \| book) and P(fill \| order, book), fitted to public outcomes only (no manipulation labels). Order score = induced predicted move × (1 − P(fill)). Account score = mean over its cancelled orders that preceded or followed an opposite-side fill. This is *inspired by* Fabre & Challet (2025), not a reproduction. |
| Tests | `tests/test_graph_builder.py`, `test_gnn_model.py`, `test_baselines.py`, `test_attackers.py`, `test_defender_benchmark.py` (38 new tests). |

### Leakage guards, all tested

1. A graph built from the full log equals one built from the log truncated at t (t = 300, 541.7 and 900 s).
2. Rewriting every event after t (sizes, executions turned into cancels) leaves the t-snapshot unchanged.
3. An order's `is_cancelled` flag flips exactly at its cancel time.
4. Temporal model: scores at snapshot k are identical whether or not later snapshots exist.
5. Prepared tables contain no label, name, agent id or fundamental column.
6. Remapping: two seeds give different permutations, and the same account has identical features at different node positions.
7. Splits use disjoint seed ranges (enforced by config validation). Held-out attacker types never appear in train or val.

## 2. Benchmark

64 episodes of 30 simulated minutes, about 390 accounts each, about 80k orders per episode, about 3,100 order nodes per snapshot:

| Split | Episodes | Attackers | Attacker types |
|---|---|---|---|
| train | 32 | 58 | spoofer, layering |
| val | 8 | 11 | spoofer, layering |
| test | 12 | 18 | spoofer, layering |
| test_heldout | 12 | 22 | momentum ignition, wash trader |

Prevalence is about 0.4%. The evaluation unit is (episode, account) at the last snapshot. Thresholds are chosen on val (max F1). Intervals are 95% episode-level bootstrap.

| Model | Test AUPRC | Test P / R | Held-out AUPRC | Held-out ROC-AUC | Held-out recall at val threshold |
|---|---|---|---|---|---|
| Temporal hetero GNN | **1.000** [1.00, 1.00] | 1.00 / 0.89 | **0.37** [0.19, 0.58] | **0.974** | 0.00 |
| GNN, no temporal memory | 0.992 [0.96, 1.00] | 1.00 / 0.89 | 0.31 [0.15, 0.52] | 0.903 | 0.00 |
| Supervised GBM | **1.000** | 1.00 / 1.00 | 0.28 [0.10, 0.46] | 0.958 | 0.00 |
| Logistic regression | **1.000** | 1.00 / 1.00 | 0.016 | 0.518 | 0.00 |
| Probabilistic NAM | 0.85 [0.71, 0.97] | 0.81 / 0.72 | 0.005 | 0.058 | 0.00 |
| Rules (tuned) | 0.22 [0.12, 0.39] | 0.00 / 0.00 | 0.008 | 0.683 | 0.00 |

Figures: `pr_curves.png`, `auprc_over_time.png`, `pnn_shape_functions.png`.

## 3. Findings

1. **Seen attacker types (spoofing, layering) are solved by every learned model.** Temporal GNN, GBM and logistic regression all reach AUPRC 1.0. The temporal GNN is at least as good as its static ablation, but Milestone 3 does **not** show a GNN advantage over a strong tabular model on scripted attackers.
2. **On held-out types the temporal GNN ranks best:** AUPRC 0.37 and ROC-AUC 0.97, against GBM's 0.28 / 0.96 and the static GNN's 0.31 / 0.90. The confidence intervals overlap, so this is suggestive, not significant. At the alert threshold chosen on spoofers, **no detector raises an alert on momentum ignition or wash trading**. That gap is what H2 (Milestone 4) targets.
3. **The layering fix removed a shortcut and changed a conclusion.**
   - In the first run, layering self-traded. Logistic regression learned "self-trading means attacker", and so "caught" wash traders on held-out data (AUPRC 0.53).
   - With the artefact gone, the self-trade feature's test AUPRC fell from 0.39 to 0.004, and logistic regression's held-out AUPRC fell to 0.016.
   - The earlier result was a shortcut, not generalisation.
4. **Hard negatives work.**
   - Size and OTR shortcuts are weak: AUPRC 0.003 and 0.085.
   - GNN, GBM and logistic regression raise zero false alerts on market makers, large passive traders, execution algos and periodic traders.
   - The NAM flags 3–8% of large passive traders, as expected for big orders far from the touch.
5. **Interpretable baseline.** The NAM shape functions are sensible: bid-heavy books predict up-moves, and fill probability falls with distance from the touch. It uses no attack labels and reaches AUPRC 0.85 on spoofing and layering. It is blind by design to attacks without bait.
6. **Rules are weak** under the "count of fired rules" score, with per-rule F1 thresholds.

## 4. Open issues

1. **Validation saturates at AUPRC 1.0** on scripted types. Validation loss now breaks ties, which works: the selected epochs differ, and validation loss rises after epoch 1–2. A validation split with held-out-like attackers would still be better for Milestone 4.
2. **Scripted spoofing and layering are very regular.** `flip_after_cancel_rate` alone gives AUPRC 0.75. The Milestone 2 PPO attackers are the harder test; see `results/attackers/default/`.
3. **The episode market is not exactly the calibrated market.** With hard negatives, two 6.5 h sessions pass 7 of 8 fact checks. Seed 101 has lag-1 return ACF 0.119, above the 0.08 limit, probably from the execution algos' one-sided flow.
4. **NAM shape plots extrapolate** to ±3 sd of each feature.
5. **Layering has a shortcut (found in Milestone 5).** Layering agents are the only accounts that modify orders. With modify counts hidden, this GNN's layering recall on the H2 episodes falls from 0.79 to 0.16. See `results/wind_tunnel/default/review.md` section 4.

## 5. Reproduce

```bash
.venv/Scripts/python.exe -m src.experiments.run_defender_benchmark --config configs/defender.yaml   # ~14 min, 3 workers
.venv/Scripts/python.exe -m pytest                                                                 # 124 tests, ~1.5 min
```

Stopping here for review before Milestone 4.

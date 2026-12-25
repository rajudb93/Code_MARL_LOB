# Pre-registration: Milestone 4 co-evolution run v4 (`v4_val_loss`)

Written 25 Dec 2026, **before** the v4 smoke run or full run. Config: `configs/coevolution_v4.yaml`.

## Why this run

In v3 (`results/coevolution/default/`) every fine-tune lowered validation PR-AUC on the hard scripted validation set,
so `train_gnn` kept the starting weights. The "co-evolved" defender was the Milestone 3 GNN, and H2 tested that model,
not an adapting one. v4 tests H2 with a defender that actually updates.

## What changes from v3 (and nothing else)

1. **Fine-tune selection rule**: `finetune.selection: loss`. Each fine-tune keeps the candidate (the starting weights
   or any epoch) with the lowest validation loss. Validation loss is the pos-weighted BCE over all snapshots of the
   lineage's validation set, the same loss v3 used as a tie-break. It applies to every GNN lineage (co-evolved,
   no-archive, fixed-data matched). Alert thresholds are unchanged: max F1 on each model's own validation set.
2. **Fresh evaluation seeds**: H2 splits at 70000-74007, diagnostic seeds 75000-75003. The v3 evaluation episodes
   (60000+/65000+) have been inspected and are not reused. The isolation audit runs unchanged.
3. `run_name: v4_val_loss`. All other settings (penalty, PPO, episodes, archive, controls, best response, held-out
   policies, the Milestone 3 base defender `results/defender/default`) are identical to v3.

## Primary test (unchanged pre-registered H2 rule, `src/evaluation/h2_evaluation.py`)

On the pooled held-out splits, the co-evolved GNN's PR-AUC must beat every non-coevolved comparator, with the 95%
paired episode-bootstrap CI of the difference above 0, **and** its benign false-alert rate must be at most
max(1%, Milestone 3 GNN's). H2 is supported only if both hold. The result is reported whichever way it goes, next
to v1-v3, and no setting is changed after the H2 test results are seen.

## Secondary questions (descriptive, no new decision rule)

1. **Did the defender adapt?** Report the selected epoch of every fine-tune, and whether `coevo_g3` scores differ from
   the Milestone 3 GNN's.
2. **Does an adapting defender close the evasion gap?** Report per generation the attackers' detector risk at the end of
   training, P&L, cancel ratio, spoofing signature, and recall of each generation's policies at the co-evolved and
   Milestone 3 thresholds.
3. **Best response**: the detection rate of `br_final`, trained against the final co-evolved defender.

## Known risks, stated in advance

- Selecting by validation loss may accept fine-tunes that lower PR-AUC on the hard scripted validation set (v3 gen 1:
  loss 0.45 → 0.24 while PR-AUC fell 0.945 → 0.797). If so, v4's co-evolved GNN may score *worse* on held-out
  families than the Milestone 3 GNN. That is a valid outcome, not a reason to change the rule.
- One run, 55 held-out positives: intervals will be wide.

# Milestone 6 and final readiness review (25 Dec 2026, robustness checks added 26 Dec 2026)

Scope: the Milestone 6 request covered three parts:
1. reproducible experiment runners, with git cleanliness and privacy checks;
2. a dissertation and viva alignment matrix;
3. final verification.

The report text and the viva slides are the rest of Milestone 6. They have not been started. Nothing has been committed.

## 1. Verdict

**Ready for the write-up.** Every check passed in the last full verification (26 Dec 2026, after the robustness checks; `results/reproducibility/verification.md`, 193/193):

| Check | Result |
|---|---|
| Experiment configs load through their own loaders | 15/15 |
| Headline numbers quoted in the write-up match the curated result files | 163/163 claims (`configs/expected_results.yaml`) |
| Numbers tagged in `PROJECT_GUIDE.md` match the claims they cite | 142 tagged numbers (at least 20 required) |
| Git hygiene: no contact details, weights, pickles, caches or `docs/` files; no file over 3 MiB; total at most 30 MiB | 4/4 (461 files, 15.4 MiB; was 52.8 MB before this milestone and 19.2 MiB before the 26 Dec trim, which untracked the depth-blind calibration seed plots and the historical `explainability/before_fix/alerts.json` and raised the limit from 20 to 30 MiB for the planned runs) |
| Smoke profile, run from a clean slate (outputs deleted first) | 8/8 stages, 12.2 min in total (9/9 smoke checks) |
| Full pytest suite | 264 passed (2 min 15 s in the last run) |

The smoke run reproduces the pipeline end to end:
- Calibration, then the defender, then attackers chained on that defender.
- The H1 test with deterministic and sampled actions: not supported in both, as in the full runs.
- Co-evolution with v4 settings: the isolation audit passes at config level and at data level (13 checks); H2 is not supported (0.622 vs logistic regression 0.722).
- The wind tunnel, the ablations and the explanations.

The smoke numbers come from tiny runs and say nothing about the hypotheses. They only show that every stage runs and that the outputs connect.

## 2. What was delivered

| Part | Files |
|---|---|
| One-command runner with profiles | `scripts/reproduce.py` (wraps `src/experiments/reproduce.py`), logic in `src/reproducibility/runner.py`, profiles in `configs/reproduce.yaml` |
| Profile `smoke` | Every milestone in quick mode under run name `m6_smoke`, chained on its own outputs through derived configs (`results/reproducibility/smoke/configs/`). It never reads or writes the curated runs. `--clean` deletes its outputs first and is refused for any profile that writes to `default` folders. |
| Profile `robustness` (26 Dec) | Pre-registered robustness checks (`results/robustness/PREREGISTRATION.md`): depth-blind calibration, H1 attackers retrained and transferred in a market without depth readers, two v4 co-evolution replicates with new training seeds, the bait-mechanism simulations (`spoof_mechanism`, addenda A2/A3), and the summary `robustness_report`. About 4.5 h; needs the `full` outputs. |
| Profile `full` | The nine dissertation stages (calibration, defender, attackers, sampled H1 recheck, co-evolution v3 and v4, wind tunnel, ablations, explanations) with the curated configs, about 10 h |
| Run manifest | `results/reproducibility/<profile>/manifest.json`: git commit and dirty flag, Python and package versions, platform, per stage the command, config and derived-config sha256, start, end, exit code, log path and output files (sha256 for small text results). Stages resume through `.done` markers. Windows is kept awake during a run. |
| Verification | `scripts/verify.py` (wraps `src/experiments/verify_results.py`), checks in `src/reproducibility/checks.py`, output `results/reproducibility/verification.{md,json}`; options `--smoke <profile>` and `--pytest fast|full` |
| Claims file | `configs/expected_results.yaml`: 48 quoted numbers with chapter tags, for example both H1 verdicts, all four H2 verdicts, v4's +0.061 over the Milestone 3 GNN with its CI bound, M3 AUPRCs, ablation differences and the alert counts |
| Alignment matrix | `results/dissertation_alignment.md`: terminology (say / avoid), chapter plan in the WILP format, objectives to evidence, H1 and H2 sheets, module/test/chapter map, table and figure map, the outline's ablations mapped to the variants actually run, deviations from the approved outline, limitations, references (the six 2024-2025 outline references with their real role, plus standard method papers marked "verify before citing"), 16 viva questions with answers and evidence |
| Reader entry point | `README.md` (setup, reproduce, verify, what is not in git), `requirements-lock.txt` (exact tested versions) |
| Tests | `tests/test_reproducibility.py` (15 tests: shipped profiles and claims, derived configs, the smoke chain, manifest and resume, failure and missing prerequisites, dry run, clean guard, claim selectors, contact-detail scan, hygiene) and one regression test in `tests/test_ablations.py` |
| Project notes | `CLAUDE.md`: commands, layout, Milestone 6 status, roadmap row 6 |

## 3. Bugs the smoke run found, and the fixes

The first smoke run stopped at the ablations stage. These are genuine edge cases, reachable only in very small runs:

1. **Empty evaluation groups.** `ablations.seed_mean_diff` crashed when a held-out group had no episodes. `shortcut_check` crashed when a group had no positives. Both now return NaN for that group.
   - Full runs always have episodes and positives in every group, so their numbers cannot change. The 121 claims still match the curated files.
   - Regression test added.
2. **Explanations in quick mode explained every alert.** The weak smoke defender flagged 1,556 accounts in 4 episodes.
   - New option `flagged_per_type`. The default `null` keeps full runs unchanged (it explains every alert). `--quick` explains 2 per family.
   - `configs/explainability.yaml` still equals the code defaults, which is tested.
3. **My own e-mail scanner was quadratic** on long tokens without "@". It is now anchored and length-bounded.

## 4. Git cleanliness and privacy

- **Removed from what git would track (still on disk, regenerated by the runs):**
  - row-level score dumps (`scores.csv`, `scores_final.csv`, `h2_scores_final.csv`, 3.6-6.3 MB each);
  - pickled detectors (`*.pkl`).
- **Now curated:**
  - the Milestone 2 results (`results/attackers/{default,sampled_eval}`, policies excluded);
  - the verification report;
  - the smoke manifest and derived configs (logs and markers excluded);
  - the alignment matrix and this report.
- **Privacy:** no e-mail addresses, phone numbers or deny-listed strings in any trackable file.
  - The deny-list holds the supervisor's and examiner's contact details, the student's addresses and the local user path.
  - It is `docs/privacy_denylist.txt`, which is git-ignored, so the list itself is never committed.
  - `docs/` stays ignored. No document in the repository names the supervisor, examiner or their contact details.
- **Not committed.** `git status` shows the Milestone 2-6 work as modified or untracked files. You do the commits.

## 5. Status by milestone

| Milestone | Status | Key outcome |
|---|---|---|
| 1 Simulator | Done | 4/4 stylised facts on 5/5 held-out seeds; spoofability control positive on 5/5 |
| 2 Attackers | In review | **H1 not supported** (deterministic and sampled): profitable quote management, not spoofing. Robustness: the cancel advantage is unchanged in a depth-blind market (+$730 vs +$673), and the signature is not specific (it passes in 2 of 4 depth-blind runs). |
| 3 Defender | In review | Temporal GNN val 0.930, test 1.000, held-out types 0.22; layering shortcut fixed |
| 4 Co-evolution | In review | **H2 not supported** in v2, v3 and v4 (supported only in v1, whose penalty saturated). In v4 the defender adapted, beat the M3 GNN by +0.061 [0.015, 0.116], and stopped evasion, but lost to logistic regression and the static GNN. Two replicates with new training seeds: H2 not supported in either (0 of 3 runs); gen-1 evasion did not replicate. |
| 5 Rules, ablations, explanations | In review | Only a 5c tick removes the spoofer's gain; no ablated component helps; 178 alerts explained |
| 6 Reproducibility and alignment | **In review (this report)** | Smoke 8/8, 193/193 checks, 264 tests |
| 6 Write-up and viva | Not started | — |

## 5b. Robustness checks (26 Dec 2026)

Pre-registered before the runs; addenda A2 and A3 are marked as written after the result that prompted them. Full write-up: `results/robustness/review.md`; summary `results/robustness/report.md`; claims `rb_*`.

- **Check A (H1, depth-blind market).** The market still passes all four facts on 5/5 seeds. The retrained cancel advantage is +$730 [589, 872] deterministic (ratio 1.08 to the calibrated +$673) and +$1,400 sampled (0.94). Pre-registered reading: the advantage does not need a spoofable audience.
  - By the letter of the manipulation check, removing depth readers "worked" (one seed's spoofability is below 0), but the mean is still +0.200 and above 0. So bait still pays without an audience.
  - The H1 signature passes in 2 of 4 depth-blind runs, because `imbalance_tilt` includes the account's own resting orders. A "no" verdict is safe; a "yes" would need this counterfactual. The rule was not changed.
- **Why bait pays (A2, A3).** Calibrated +0.312 vs depth-blind +0.244 c/share on 20 seeds: deception component +0.068 [-0.034, 0.169], not significant. Bait 3 ticks away pays less (+0.12 / +0.045), 8 ticks away nothing. The M1 positive control mostly measures bait next to the touch.
- **Check B (H2, two v4 replicates).** Not supported in either replicate (0.783, 0.713 vs logistic regression 0.763 / 0.765), so 0 of 3 runs pass: the "not supported" verdict is stable. Gain over the M3 GNN is positive in all three, significant in 2. Gen-1 evasion of the frozen M3 GNN did not replicate.

## 6. Open items before submission (none block the write-up)

1. **Write the report and the slides.**
   - The chapter plan, the deviations table and the viva answers are in `results/dissertation_alignment.md`.
   - The mid-semester report's Milestone 3-5 numbers are outdated: use the claims file.
2. **The approved outline still has an unfilled placeholder** in Background ("relevance to the employing organization: [Insert one or two sentences ...]"). The viva slides already contain a relevance paragraph you can reuse.
3. **Simulator wording.** The outline and the outline-viva slides say "ABIDES-MARL". The report must say "native simulator following ABIDES conventions" and explain why (alignment §1, §8).
4. **References.** The six outline references are used with their real role. Check the bibliographic details of the standard method papers in alignment §10b against the publishers before citing; I listed them from memory.
5. **What the `full` profile can and cannot reproduce.**
   - The curated v3, v4, M2, M3 and M5 results came from separate runs of exactly these configs. The `full` profile has not yet run in one go: that takes about 10 h, and it overwrites the curated folders.
   - Runs v1 (`v1_prob_penalty`) and v2 (`before_fix`) are historical: the code changed after them (logit penalty, M3 fixes), so the current code does not reproduce them. Report them as earlier runs with their own `config_used.yaml`.
6. **Scope notes for the write-up.** The ablations and explanations use the v3 co-evolution data, not v4. The wind tunnel was not rerun after the Milestone 3 fixes; its inputs did not change.
7. **Smoke calibration "fails" by design.** A 30-minute session has too few bars for the stylised facts. That stage checks only that the pipeline runs.

## 7. How to review

```bash
.venv/Scripts/python.exe scripts/reproduce.py --list
.venv/Scripts/python.exe scripts/reproduce.py --profile smoke --clean     # ~12-15 min on AC power
.venv/Scripts/python.exe scripts/verify.py --smoke smoke --pytest full    # ~3 min
```

Then read `results/reproducibility/verification.md` and `results/dissertation_alignment.md`.

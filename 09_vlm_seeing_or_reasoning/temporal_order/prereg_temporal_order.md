# Temporal-readout feasibility: frozen configuration and rules

> **Amendment (TO-02, 14 Dec 2026, before any readout was trained):** after V2 failed for `VIS@32` and `VIS@36` (TO-01), the candidate list in section 3 is restricted to `ENC`, `VIS@4`, `VIS@9`, `VIS@14`, `VIS@18`, `VIS@23`, `VIS@27`. Nothing else changes. The text below is the original wording.

**Written:** 14 Dec 2026, before the cache validation was run, before any readout was trained, and before any test-split score was computed.
Anything changed afterwards is logged as TO-xx in `deviations_temporal.md`. Prefix TO = this experiment.

**Question.** Does the chronological order of frozen Qwen2.5-VL-3B per-group person features improve PIE crossing forecasting at the readout, enough to justify a temporal adapter?
This is a feasibility check on cached features. It does not test whether the vision tower itself uses time, and it does not build an adapter.

## 0. What had been seen before this was written

Seen: the CueGraph results (`cuegraph/results_pilot.md`: box-only Stage A 0.935 standard and 0.571 phase-matched; the ENC-based models 0.71–0.73 phase-matched), the SC-06 stop (`scr/deviations_scr.md`), the CG-03 summary of the anchor feature check
(max |Δ| 0.0625, mean 3.6e-4 on ENC; `cuegraph/data_checks.json`), and the PR-12b device-drift finding (`probe/deviations_probe.md`).
**Not seen:** any pooled / ordered / shuffled readout on any split, from any source or layer.

## 1. Inputs (reused, not regenerated)

| Item | Source |
|---|---|
| Model | frozen `Qwen/Qwen2.5-VL-3B-Instruct`, revision `66285546d2b821cf421d4f5eb2576359d3770cd3`; no new forward pass in the primary analysis |
| Labels, clips, splits | `seeing_or_reasoning/cues_{train,val,test}.csv` (crossing label `label`, `clip`, annotated `walking`); train 843 tracks / 23 clips, val 239 / 11, test 694 / 19 |
| Windows | PIE S1 windows (16 frames, 8 temporal groups of 2 consecutive frames, group g = frames 2g, 2g+1) from `seeing_or_reasoning/outputs/samples_all/samples_{split}_S1.jsonl`; **phase-matched** test windows from `scr/outputs/pm/pm_windows_test.jsonl` (494 of 694 windows replaced, 200 unchanged, labels unchanged) |
| Vision features | probe caches: per window and view, `ENC` [8, 2048] (vision tower and merger output, mean-pooled over the group's tokens) and `VIS` [8 layers, 8 groups, 2048] (LM hidden states at the visual tokens, layers 4, 9, 14, 18, 23, 27, 32, 36). **View = person** (the red-box person crop, the study's walking-cue view) in every arm. Train / val / standard test from `probe/outputs/{train,val,test}/features`; phase-matched replacements from `scr/outputs/pm/kaggle_pass/features`. Unchanged windows reuse the standard-test features. |
| Box motion (box arm only) | the study's per-frame box sequence (cx, cy, w, h, dcx, dh over 16 frames, the G6 sequence in `cuegraph/cg_data.py`), recomputed from each window's boxes |
| Scene features | **not used** in any arm |

## 2. Validation of the phase-matched feature cache (criteria fixed before running `validate_cache.py`)

**Scope of SC-06.** It stopped the SCR *analysis* at prereg check 3, clause "scores": 2 of 120 anchor *prompt scores* exceeded 2e-2 by about 1e-4 (0.02008, 0.02007); the clause "features" of that check was not evaluated because the run stopped first.
This experiment uses no prompt scores and none of the SCR readers. It needs the person-view features only. The SC-06 hold, its records and every `scr/` file stay untouched; the SCR decision is still the user's. This is a separate, feature-level validation.

| ID | Criterion (all must hold for the cache to be eligible) |
|---|---|
| V1a | The windows file and the PM samples file match the sha256 values in `manifest_PM.json`; the manifest model revision equals the frozen one |
| V1b | Track ids: the 694 PM windows = the 694 test tracks in `cues_test.csv` = the standard test S1 samples; crossing labels identical in all three |
| V1c | Frames: every window has 16 frame indices in increasing order inside `[track_start, track_end]`, same video as the S1 sample; the 200 unchanged windows have frame indices and boxes identical to S1; the 494 changed windows have different frame indices |
| V1d | Coverage: person-view ENC and all 8 VIS layers exist in the PM cache for every one of the 494 changed windows and the 10 anchors; all values finite; shapes [8, 2048] and [8, 8, 2048] |
| V2 | Reproducibility on the 10 unchanged anchors: for ENC and for each VIS layer, **every** group vector has relative L2 error ‖new − S1‖ / ‖S1‖ ≤ **1e-2** and cosine ≥ **0.9999**. (Basis: the probe run's own device drift is up to 2.5 on VIS magnitudes of about 350, i.e. under 1% relative; PR-12b.) The share of bit-identical anchor vectors is reported |
| V3 | Not a copy: the median relative L2 distance between each changed window's PM feature and the standard-test S1 feature of the same track (ENC, all groups) is at least **10 ×** the largest anchor error of V2 |
| V4 (descriptive, flagged not gating) | Phase matching worked as designed: the AUC of the window's relative track position (`relpos`) for the crossing label, standard vs phase-matched test; the phase-matched value should lie in [0.45, 0.55] |

**Outcome rule.** V1–V3 all pass → the PM cache is eligible and the primary evaluation runs on it. Any of V1–V3 fails → the PM comparison is **BLOCKED** (the failing criterion is named); the standard-test results are then reported as a valid partial result.

## 3. Features fed to the readouts

For each candidate source: standardise each of the 2048 dimensions with the **train** group vectors (843 × 8), then PCA to **64** components fitted on those same train group vectors (order-agnostic: the 8 groups of a window are pooled in the fit), then scale each component to unit train variance.
One tensor per window: X ∈ R^{8 × 64}. All arms, all splits, use this one tensor for the chosen source. Nothing is fitted on val or test.

**Candidate sources (9):** `ENC`; `VIS@4`, `VIS@9`, `VIS@14`, `VIS@18`, `VIS@23`, `VIS@27`, `VIS@32`, `VIS@36`.
ENC carries no cross-group mixing by construction (section 7); the VIS layers do (causal attention over earlier groups, temporal rotary positions).

**Source selection rule (train and val only).** For each candidate, for each arm, pick the best grid configuration by mean val AUC over the 5 seeds; the candidate's score is the mean of those three arm values.
The source with the highest score is used for every arm and every later analysis; ties go to the earlier candidate in the list above. The choice, with all nine scores, is written to `results/selection.json` and committed **before** any test split is read.

## 4. The three readouts (identical in everything but the input)

- **Head:** `Linear(512, 64) → ReLU → Dropout(p) → Linear(64, 1)`; 512 = 8 × 64; **32,897 trainable parameters** in every arm (the box arm adds 96 inputs: 39,041; corrected in TO-04).
- **Pooled:** mean of the 8 group vectors, repeated into 8 slots, concatenated (512 values with 64 distinct).
- **Ordered:** the 8 group vectors in chronological order, concatenated.
- **Shuffled:** the ordered architecture with a fresh random permutation of the 8 groups per example, redrawn on every training presentation (epoch).
  At evaluation (validation and test) each example's predicted probability is the mean over **32 fixed permutations** generated with `numpy.random.default_rng(20261214)` (first 32 distinct permutations of 8 slots drawn with `rng.permutation(8)`), the same 32 for every example, seed and split.
- **Loss and optimiser (all arms):** binary cross-entropy on the crossing label, AdamW, lr 1e-3, batch 64, max 100 epochs, early stopping on val AUC with patience 15 (the epoch with the best val AUC is restored; for the shuffled arm val AUC uses the 32-permutation average).
- **Tuning grid (the same 6 configurations for every arm and source):** weight decay ∈ {1e-3, 1e-2, 1e-1} × dropout ∈ {0.2, 0.5}. Selected per arm on val AUC averaged over seeds (section 3 rule for the source).
- **Seeds:** 0, 1, 2, 3, 4, in every arm (weight initialisation, batch order, and the shuffled arm's permutation stream). CPU, float32, single thread per process.

## 5. Evaluation, contrasts, decision

- **ROC AUC** per arm and seed on (i) the **phase-matched** test windows (primary) and (ii) the **standard** test windows (secondary). All seeds are reported.
- **Primary contrasts** (on the phase-matched windows): (1) ordered − pooled, point estimate ≥ **+0.03** and 95% CI lower bound > 0; (2) ordered − shuffled, point estimate ≥ **+0.01** and 95% CI lower bound > 0.
  Estimate = mean over the 5 seeds of the per-seed AUC differences. CI = paired clip bootstrap: 2,000 replicates (`default_rng(0)`), clips resampled with replacement and **the same resampled clips used for every arm and seed** in a replicate; percentile 2.5 / 97.5 of the seed-mean difference. Both contrasts are reported whatever the outcome, on both test sets.
- **Box-motion comparison**, only if both contrasts pass: **box + ordered vision** vs **box + pooled vision**, same head and training protocol, grid, seeds and selection (val); same bootstrap; required: CI lower bound > 0.
- **Ordering sensitivity:** each trained ordered model is also scored on chronological, reversed, and the 32 fixed permutations of its test windows (mean AUC and spread). The independently trained shuffled arm is the primary chronology control.
- **Within annotated walkers** (descriptive, not decisional): AUC of the stored scores restricted to tracks with `walking` = 1, reported if both crossing classes have at least 15 tracks; counts of tracks and clips are given.
- **Decision.**
  - **GO:** both primary contrasts meet their thresholds on the phase-matched windows **and** the box-motion comparison has a positive CI lower bound.
  - **NO-GO:** the evaluation is valid and complete and a threshold is missed. If the CI of a missed contrast still contains its threshold (upper bound ≥ threshold), the report says the evidence is inconclusive and does not support an adapter on the present evidence.
  - **BLOCKED:** a required input, validity check or comparison could not be completed; the blocker is named and valid partial results are reported.
- The previously inspected PIE test data count as feasibility evidence only; independent confirmation is reserved for any later adapter study.

## 6. What the permutation controls can and cannot show (fixed now)

- Group vectors may carry their own position or earlier-group context (VIS layers: LM causal attention and temporal rotary positions; ENC: none by construction, but content changes along the window, such as the box growing). The shuffled arm can use that to reconstruct order.
  So *ordered − shuffled* measures the value of the explicit order **beyond what the vectors reveal about their own order**; it is not the value of chronology in the raw video.
- `position_info.py` (train and val only) measures what the vectors reveal: the accuracy of a linear classifier predicting the group index, and the Kendall τ of the order recovered by assignment, per source.
- A bounded raw-video check (reorder the intact 2-frame groups and re-extract) needs a GPU on Kaggle. It is run only if an authorised Kaggle account is available; otherwise the result is scoped to the effect of ordering frozen features at the readout.

## 7. Files

`src/` code, `results/` (selection, per-track scores, seed-level AUCs, bootstrap), `logs/`, `deviations_temporal.md`, report `temporal_order_feasibility_report.md`.
Feature caches (`cache/`) are not committed.

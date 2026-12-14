# Pre-registration: Phase 2a, calibration run (cross-fitted PIE-train replication)

**Model:** Qwen2.5-VL-3B-Instruct, revision 6628554 (as in the frozen study).
**Status:** committed **before any Phase 2a GPU job**. The commit hash is recorded in `../deviations.md` (D30).
**Relation to the frozen study:**
- The frozen Qwen test analysis (commit `c80ba7b`, outcome row C) is untouched. Nothing here reads, re-runs or modifies PIE test.
- This is a **cross-fitted train replication**, not an untouched holdout. PIE train was already used to fit the Stage B models.

Files frozen by this commit:
- `prereg_calib.md` (this file);
- `frozen_calib.json` (calibration parameters);
- `folds_train.csv` (folds);
- `src/calib.py` (analysis);
- `jobs/jobs_P_train.jsonl` and `jobs/jobs_R2_train.jsonl` (GPU jobs);
- `calib_val.md` / `calib_val.json` (end-to-end dry run on existing val outputs).

## 1. Data

- **PIE train:** set01, set02, set04. S1 windows built by the same code as Stage A–D:
  - 843 tracks, 227 crossers, 23 clips (`cues_train.csv`, already built in Stage A);
  - 0 missing cue values (the only empty column is `designated_raw`, empty in every PIE file, D15).
- **Frames and crops:** Kaggle CPU kernels `pid-vlm-pilot-data-train` and `pid-vlm-sor-crops-train`. These are the Stage T scripts with the split name changed.
- **Validity checks that may stop the run** (and the only things that may):
  - local parser vs official PIE database: 0 mismatches;
  - benchmark cross-check: 0 label, event, window or tte mismatches on common tracks;
  - samples sha256 equals the local `outputs/samples_all/samples_train_S1.jsonl`;
  - frames needed = frames written;
  - crops 843/843 with 0 failures;
  - every GPU job scored, 0 NaN in the final scores, fp32 output layer used.

## 2. Folds

- **5 folds over PIE train, grouped by clip, seed 0** (`src/calib.py: make_folds`), written to `folds_train.csv`.
- **Balanced on crossers and on track count** (D30), so that fold crossing rates are similar. The result: 165–172 tracks, 44–46 crossers and 4–5 clips per fold.
- **Why also tracks:** see D30. A crossers-only balance gave fold crossing rates of 20–42%. That makes pooled out-of-fold AUCs of shrunk models anti-ordered (seen in the val dry run).

## 3. Calibration (fitted on PIE val only; never refit)

**Inputs:** existing val D3 perception scores (`outputs/d3_qwen/v1`), the frozen view per cue (`frozen.json`), order-mean s = (s_YN + s_NY)/2, and val oracle labels.

For each cue c ∈ {walking, looking, crosswalk, signal, intersection}:

| Method | Binary cue | Continuous input (fixed-R1 route) |
|---|---|---|
| **(a) original** | yes if s > 0 | sigmoid(s) (as in the frozen R3) |
| **(b) prevalence-matched** | yes if s > t_c. t_c = the midpoint between the two val scores that make the val yes-rate equal the val prevalence exactly | the binary (b) cues |
| **(c) Platt** | yes if p > 0.5, with p = sigmoid(α_c·s + β_c) from an unpenalised logistic regression of the val label on s | p |

- **Stored in `frozen_calib.json`:** t_c, α_c and β_c.
- **Perceived control level:** the same fixed rule under each method. Level 2 if signal = yes; else 1 if crosswalk = yes; else 0.
- **(d) R3-learned:** logistic regression (Stage B `fit_lr_grouped`: StandardScaler + L2 LR, C grid 10^-3…10^2, inner GroupKFold(5) by clip, AUC) on:
  - the 5 Platt probabilities;
  - the (c)-derived control level as two indicators.

  It is fitted **within training folds only**.

## 4. GPU runs on PIE train

**Settings** (all as in Stage T):
- fp32 output layer (D14);
- NaN retry;
- deterministic settings (D24/D28);
- determinism check with 10 repeats;
- tie count reported.

| Run | Jobs | Content |
|---|---|---|
| Perception | 8,430 | 843 tracks × 5 cues × frozen view × 2 answer orders (`jobs_P_train.jsonl`). Sharded by track id; a second Kaggle account is allowed (D29) |
| R2 | 3,372 | oracle cue text × speed on/off × 2 orders (`jobs_R2_train.jsonl`) |
| R4 (a), (b), (c) | 10,116 | perceived-cue text under each method × speed on/off × 2 orders. Built by `calib.py jobs --stage r4` from the train perception scores and `frozen_calib.json`, with no other input |

There is no cue-flip and no R0.

## 5. Cross-fitted supervised models (CPU)

For each fold k, fit on the other 4 folds and predict fold k:
- **G:** Stage B `fit_G` on the 10 geometry features.
- **R1:** `fit_lr_grouped` on walking, looking, intersection and two control indicators.
- **R1-full:** R1 features plus geometry.
- **R3-learned (d).**

Fixed-R1 routes use each track's **out-of-fold R1**:
- R3_a = [sigmoid(s) for walking/looking/intersection, (a) control indicators] into R1;
- R3_b = (b) binary cues and (b) control into R1;
- R3_c = Platt probabilities and (c) control into R1.

**Statistics:**
- Out-of-fold predictions are pooled. Every estimand is computed once on the pool.
- 95% CIs come from a clip-cluster bootstrap: 23 clips, 2,000 resamples, seed 0. **The same resample indices are used for every estimand.**
- The VLM scores (R2, R4) are order-means and need no fitting.

## 6. Estimands (one family of 9 tests; Holm correction)

| ID | Estimand | Tests |
|---|---|---|
| E1 | P1_m = AUC(R2) − AUC(R4_m), speed on, m ∈ {a, b, c} | 3 |
| E2 | Calibration closure_m = (R4_m − R4_a) / (R2 − R4_a), m ∈ {b, c} | 2 (H0: R4_m − R4_a = 0) |
| E3 | S1_m = AUC(R1) − AUC(R3_m), m ∈ {a, b, c} | 3 |
| E4 | Information gap (d) = AUC(R1) − AUC(R3-learned) | 1 |

- **p-values:** two-sided percentile-bootstrap, p = 2·min(P(Δ* ≤ 0), P(Δ* ≥ 0)), Holm-adjusted over the 9 tests. Significance claims use Holm p < 0.05. CIs are the unadjusted 95% percentile intervals.
- **Closure CI:** the ratio is computed in every resample. Resamples with a denominator ≤ 0 are dropped, and their count is reported.

**Descriptive (not tested):**
- per-cue yes-rate vs prevalence under (a), (b) and (c);
- Brier under (c), against sigmoid(s) and against prevalence-only;
- control-level distribution and accuracy;
- oracle-to-VLM gap R1 − R2 (speed off): the third replication of the row-C component;
- P1 with speed off (a, b, c);
- R1-full − G;
- the mean of within-fold AUCs next to every pooled AUC.

**Wording:**
- (c) "tests whether calibration improves the continuous route". It does **not** "resolve the mismatch".
- (d) is the mismatch diagnostic.

## 7. Interpretation table (applied mechanically by `calib.py: classify`)

**Inputs to the table:**
- **Closure:** that of whichever of (b) and (c) has the larger point estimate.
- **"CI excluding 0":** the 95% CI lower bound is > 0.
- **"(d) gap > 0":** the (d) CI lower bound is > 0.

**Rows are checked in this order, and the first match wins:**

| # | Condition | Label |
|---|---|---|
| 0 | P1_a CI includes 0 (no gap to close; closure undefined) | NO GAP TO CLOSE |
| 1 | Closure ≥ 0.5 with CI excluding 0, **and** (d) gap CI includes 0 | **CALIBRATION-DOMINANT** |
| 2 | Closure in [0.2, 0.5) **and** (d) gap > 0 | **MIXED** |
| 3 | (Closure < 0.2 **or** closure CI includes 0) **and** (d) gap > 0 | **PERCEPTION-DOMINANT**: "extracted cue representations are less useful under this protocol", not "cannot see" |
| 4 | (d) gap point estimate ≤ 0 (R3-learned ≥ R1) | **REPRESENTATION/MISMATCH** finding |
| — | none of the above | UNCLASSIFIED, reported as is |

Rows 0 and "UNCLASSIFIED" complete the table given in the brief (D30); rows 1–4 are the brief's table verbatim.

## 8. Dry run and disclosed pre-commit looks

1. **`calib.py final --split val`** was run end to end on existing val outputs (`calib_val.md`). It used in-sample calibration and val folds; R4 (b)/(c) don't exist on val. It is a pipeline test only.
   - With only 11 val clips, the folds cannot be rate-balanced (fold crossing rates 9–48%). The pooled supervised AUCs there are therefore distorted (R1 pooled 0.38 against a within-fold mean of 0.71). That is what led to the D30 fold change.
2. **Feasibility check on train before this commit:** cross-fitted pooled AUC of R1 (0.771) and G (0.895), with oracle cues only, to confirm the balanced folds remove the pooling artefact. Per-fold R1 was 0.74–0.83. No VLM score, perceived cue or calibration estimand on train was looked at.

## 9. Deliverables

- `results_calibration_train.md`: data stats, validity checks, all estimands with CIs, the per-cue calibration table, the interpretation row and deviations.
- **Figures:** P1 under (a)/(b)/(c); per-cue yes-rate vs prevalence before and after calibration.
- **`RESULTS_OVERALL.md`:** one new section tagged "pre-registered replication (cross-fitted train)".
- **Not in Phase 2a:** geometry audit, Shapley, control-2 or InternVL.

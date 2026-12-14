# Phase 2a results: calibration, cross-fitted train replication (Qwen2.5-VL-3B, PIE train)

**Tag: pre-registered replication (cross-fitted train).** This is a cross-fitted replication on PIE train, **not** an
untouched holdout. Calibration was fitted on val only (`frozen_calib.json`, sha256 `6b9328ac…`); every supervised
model was fitted inside the training folds. Pre-registration: `prereg_calib.md` (commit `dde646e`). Analysis:
`src/calib.py final --split train` → `calib_train.json`, `calib_train.md`, `calib_train_predictions.csv`. Test was not
touched (the frozen test analysis, commit `c80ba7b`, row C, is unchanged).

## 1. Summary in numbers

| | Value |
|---|---|
| Tracks / crossers / clips | 843 / 227 / 23; 5 clip-grouped folds of 165–172 tracks |
| P1 under (a) original, (b) prevalence-matched, (c) Platt | **+0.143 [+0.09, +0.20]**, **+0.130 [+0.08, +0.18]**, **+0.180 [+0.13, +0.23]**; all Holm p < 0.001 |
| Calibration closure (b), (c) | +0.09 [−0.20, +0.34] (Holm p 0.48); −0.26 [−0.75, +0.03] (Holm p 0.16) |
| S1 under (a), (b), (c) | +0.176 [+0.10, +0.26], +0.138 [+0.10, +0.19], +0.161 [+0.10, +0.23]; all Holm p < 0.001 |
| (d) information gap, R1 − R3-learned | **+0.149 [+0.06, +0.25]**, Holm p < 0.001 |
| **Mechanical verdict** (prereg §7, first matching row) | **PERCEPTION-DOMINANT**: "extracted cue representations are less useful under this protocol" |

## 2. AUCs (pooled out-of-fold; 95% clip CI)

| Predictor | AUC | Mean within-fold AUC |
|---|---|---|
| R2, VLM + true cues (speed on / off) | 0.727 [0.67, 0.78] / 0.721 | 0.726 / 0.720 |
| R4 (a), VLM + own perceived cues, original s > 0 | 0.584 [0.53, 0.63] | 0.581 |
| R4 (b), prevalence-matched thresholds | 0.597 [0.54, 0.64] | 0.596 |
| R4 (c), Platt, p > 0.5 | 0.547 [0.49, 0.60] | 0.539 |
| R1, supervised + true cues | 0.771 [0.74, 0.82] | 0.786 |
| R3 (a) / (b) / (c), fixed R1 + perceived cues | 0.595 / 0.634 / 0.611 | 0.612 / 0.634 / 0.601 |
| R3-learned (d), LR on 5 Platt probabilities + control | 0.622 [0.53, 0.70] | 0.638 |
| G, geometry | 0.895 [0.86, 0.93] | 0.902 |
| R1-full, true cues + geometry | 0.928 [0.90, 0.95] | 0.930 |

The pooled and within-fold AUCs agree (all within 0.02), so the pooled out-of-fold artefact seen in the val dry run
(D30) does not affect train.

## 3. Estimands (Holm over the 9 tests)

| Estimand | Estimate | 95% clip CI | p (Holm) |
|---|---|---|---|
| E1 P1 (a) | +0.143 | [+0.09, +0.20] | < 0.001 |
| E1 P1 (b) | +0.130 | [+0.08, +0.18] | < 0.001 |
| E1 P1 (c) | +0.180 | [+0.13, +0.23] | < 0.001 |
| E2 closure (b) | +0.092 | [−0.20, +0.34] | 0.475 |
| E2 closure (c) | −0.258 | [−0.75, +0.03] | 0.162 |
| E3 S1 (a) | +0.176 | [+0.10, +0.26] | < 0.001 |
| E3 S1 (b) | +0.138 | [+0.10, +0.19] | < 0.001 |
| E3 S1 (c) | +0.161 | [+0.10, +0.23] | < 0.001 |
| E4 (d) gap, R1 − R3-learned | +0.149 | [+0.06, +0.25] | < 0.001 |

No closure resample had a denominator ≤ 0.

**Descriptive (not tested):**

| Quantity | Estimate |
|---|---|
| Oracle-to-VLM gap, R1 − R2 (speed off) | +0.050 [−0.00, +0.10] |
| P1 with speed off: (a) / (b) / (c) | +0.142 / +0.135 / +0.149 |
| R1-full − G | +0.032 [+0.01, +0.05] |

## 4. Per-cue calibration (yes-rate vs prevalence; Brier under (c))

![P1 by method](figures/phase2a_P1_by_method.png)
![Yes-rate vs prevalence](figures/phase2a_yes_rate_vs_prevalence.png)

| Cue | Prevalence | Yes (a) | Yes (b) | Yes (c) | Brier (c) | Brier sigmoid(s) | Brier prevalence-only |
|---|---|---|---|---|---|---|---|
| walking | 41% | 71% | 37% | 25% | 0.177 | 0.221 | 0.242 |
| looking | 28% | 8% | 26% | 2% | 0.189 | 0.197 | 0.200 |
| crosswalk | 65% | 64% | 65% | 69% | 0.132 | 0.160 | 0.226 |
| signal | 62% | 32% | 57% | 59% | 0.164 | 0.224 | 0.235 |
| intersection | 69% | 90% | 70% | 74% | 0.169 | 0.178 | 0.213 |

**Control-level accuracy:** (a) 0.58, (b) 0.70, (c) 0.69 (true distribution none / marked only / signal = 34% / 4% / 62%).

## 5. What it means

1. **The val-fitted calibration transfers to train as intended.**
   - (b) brings every cue's yes-rate to within 5 points of its prevalence: walking 71% → 37% against 41%; signal 32% → 57% against 62%; intersection 90% → 70% against 69%.
   - (c) improves Brier over raw sigmoid(s) for every cue.
2. **It does not close the perception gap.**
   - P1 stays at +0.13 to +0.18 under every method. Closure is +0.09 for (b) and negative for (c), and neither separates from zero.
   - Calibrated R4 (0.547–0.597) stays far below R2 (0.727).
   - (c) "tests whether calibration improves the continuous route": it does not. R4 (c) is the lowest of the three.
3. **The information is not in the perception scores.**
   - Even an LR fitted on the five calibrated probabilities inside the training folds (R3-learned, 0.622) stays 0.149 below R1 on true cues.
   - So the missing information is not a thresholding problem that a better decision rule could recover. Per the pre-registered wording, "the extracted cue representations are less useful under this protocol". This does not mean the model "cannot see".
4. **It agrees with the frozen Qwen results.** The test P1 was +0.103 and S1 +0.163; train gives +0.143 and +0.176 under the same method (a), with no tuning on train.

## 6. Run health

| Run | Jobs | NaN | Retries | Head dtype | Determinism (10 repeats) | In-run rescore max \|Δs\| |
|---|---|---|---|---|---|---|
| KPa / KPb / KPc / KPd (perception) | 2,110 / 2,110 / 2,100 / 2,110 | 0 | 12 / 19 / 20 / 12 | fp32 | bit-identical | 0.024 / 0.008 / 0.011 / 0.009 (D24 effect) |
| KR2 | 3,372 | 0 | 0 | fp32 | 0 | 0 |
| KR4 (a/b/c) | 10,116 | 0 | 0 | fp32 | 0 | 0 |

**Ties** (tracks sharing a score with another track):

| Prompt | R2 | R4 (a) / (b) / (c) |
|---|---|---|
| Speed on | 452 | 453 / 390 / 489 |
| Speed off | 824 | 824 / 819 / 823 |

Without the speed sentence, the prompt is fixed by the cue values (at most 24 distinct prompts), so ties are expected there.

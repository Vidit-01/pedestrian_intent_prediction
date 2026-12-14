# All results, from the first pilot to now (Qwen2.5-VL-3B on PIE, with a JAAD transfer replication and a target-switch study)

**Last updated:** 7 Dec 2026, evening (IST)

**What this is.** One place with every result so far, in the order it was produced:
- the pilot audit;
- the "Seeing or Reasoning?" study (validation, then test);
- the calibration replication on train (Phase 2a);
- the local diagnostics (Phase 2b).

Each part says what was asked, gives the numbers and says what they mean. Brackets `[a, b]` are 95% clip-cluster
bootstrap CIs (2,000 resamples) unless stated otherwise.

**Status of the model work.**
- Qwen2.5-VL-3B: everything below is final.
- InternVL3-2B replication: **on hold** at your request (7 Dec, 16:47). Nothing has been run for it.

**Source files.**
- Pilot: `results.md` and `pilot_report.md`.
- Main study: `seeing_or_reasoning/RESULTS_OVERALL.md` (in depth), `results_test.md` and `analysis_test.md`.
- Phase 2a: `results_calibration_train.md`.
- Phase 2b: `seeing_or_reasoning/phase2b/*.md`.
- Every departure from plan: `deviations.md`.

---

## Contents

0. [The whole story in 12 lines](#0-the-whole-story-in-12-lines)
1. [Timeline](#1-timeline)
2. [Part 1: the pilot audit (PIE val)](#2-part-1-the-pilot-audit-pie-val)
3. [Part 2: "Seeing or Reasoning?", design](#3-part-2-seeing-or-reasoning-design)
4. [Part 2: validation results (Stages A–D)](#4-part-2-validation-results-stages-ad)
5. [Part 2: the freeze and the test results](#5-part-2-the-freeze-and-the-test-results)
6. [Part 3: calibration replication on train (Phase 2a)](#6-part-3-calibration-replication-on-train-phase-2a)
7. [Part 4: local diagnostics (Phase 2b)](#7-part-4-local-diagnostics-phase-2b)
8. [What everything together means](#8-what-everything-together-means)
9. [Run health across all GPU runs](#9-run-health-across-all-gpu-runs)
10. [Limitations](#10-limitations)
11. [Open items](#11-open-items)
12. [Accuracy and ROC AUC for every predictor (for the paper)](#12-accuracy-and-roc-auc-for-every-predictor-for-the-paper)
13. [External replication (JAAD, strict transfer)](#13-external-replication-jaad-strict-transfer)

---

## 0. The whole story in 12 lines

1. **Pilot:** asked end to end, Qwen2.5-VL-3B barely predicts pedestrian crossing on PIE val: **AUC 0.599**. A 10-feature box-geometry baseline gets **0.908**.
2. **What the pilot showed about the model:** it ignores the pedestrian (masking them costs nothing), and its small signal comes from the car's speed written in the prompt. The pilot gate failed and the pilot was closed.
3. **New question ("Seeing or Reasoning?"):** does the model fail because it cannot *see* the right things, or cannot *use* them?
4. **Method:** split the task into five yes/no perception questions (walking, looking, crosswalk, signal, intersection) and a prediction from cue sentences. Then feed the prediction step either true or self-perceived cues.
5. **Test result (pre-registered, frozen code), the primary estimand:**
   - with true cues the VLM scores **0.680**; with its own perceived cues **0.577**;
   - **P1 = +0.103 [+0.03, +0.18].**
6. **Supervised check on test:** **S1 = +0.163 [+0.07, +0.25].**
7. **Verdict row C:** both seeing and cue use cost accuracy; seeing costs more.
   - A smaller cue-use cost: a supervised model on true cues beats the VLM on true cues by **+0.083 [+0.02, +0.15]**.
8. **Which perceptions fail:** walking (called for 67% against 31% true) and traffic control (signals missed 37% of the time). Shapley: **61% of S1 is walking, 39% control**, and none is looking or intersection.
9. **Calibration doesn't fix it (Phase 2a, train):**
   - recalibrating the yes/no thresholds fixes the yes-rates, but P1 stays **+0.13 to +0.18**;
   - even a learned model on the calibrated perception scores stays 0.15 below true cues;
   - verdict **PERCEPTION-DOMINANT**.
10. **Geometry is partly a sampling artefact (Phase 2b):**
    - in PIE's standard sampling, crossers' windows come early in their tracks and non-crossers' late;
    - matching that phase drops the geometry baseline from **0.931 to 0.756** on test;
    - so "the VLM adds nothing over geometry" holds only under the standard sampling.
11. **Marked-only vs signal-controlled:** there are only 6 such test tracks, so the claims resting on that distinction are withdrawn. Collapsing control to none vs any leaves the perception cost in place (P1 +0.088 [+0.02, +0.16]) and halves the cue-use gap to +0.044 [−0.01, +0.09] (see §7.3).
12. **Bottom line:** for this 3B VLM, the main failure is extracting the right cues from video, not using them. Better thresholds don't help. The cue route is a good diagnostic, but it doesn't beat asking the model directly (0.757 end to end on test).

---

## 1. Timeline

| Date | Step | Outcome |
|---|---|---|
| 5 Dec | Pilot data build (PIE val), G0 checks, smoke run | Pipeline valid; determinism and spread criteria fail at fp16 (D10–D12) |
| 5–6 Dec | Pilot full val run (C1–C8), remediations (InternVL3-2B smoke; Qwen 896 px smoke) | G1 FAIL (0.599, CI lower bound 0.413); not rescued; pilot closed (D23) |
| 6 Dec | "Seeing or Reasoning?" Stages A–D on val | Seeing-limited on val (row A) |
| 6 Dec | Stage F freeze (commit `48b16c8`) | Analysis code, views, rules frozen |
| 6–7 Dec | Stage T: test runs (two Kaggle accounts, D29) | All runs valid |
| 7 Dec 08:20 | Frozen test analysis (commit `c80ba7b`) | **Row C**, P1 +0.103 |
| 7 Dec | Phase 2a: calibration replication on train (prereg `dde646e`, results `245e199`) | **PERCEPTION-DOMINANT** |
| 7 Dec | Phase 2b: geometry audit, Shapley, control-2 (prereg `823f073`) | Diagnostics below |
| — | InternVL3-2B replication | On hold (user decision) |

---

## 2. Part 1: the pilot audit (PIE val)

**Question.** Does a small VLM use the pedestrian's visual cues when asked "Will this pedestrian cross in the next 2 s?"

**Setup.**
- Qwen2.5-VL-3B-Instruct, fp16, 16 frames at 672 px, red box around the target.
- Score s = log P(Yes) − log P(No).
- **S1:** PIE's benchmark windows (TTE 30–60 frames), 239 tracks, 53 crossing, 11 clips.
- **S2:** phase-matched variant.

**Data checks.** 0 mismatches against PIE's official parser and benchmark generator. All clip frame counts matched.

**Pipeline checks (G0).**

| Check | Result |
|---|---|
| Yes/No mass | median 0.995: PASS |
| Determinism | 0.031 (fp16 steps): FAIL; later fixed by the fp32 head (D14) |
| Speed | 5.6 s/pass: FAIL; kept 672 px (D10) |
| Score spread | SD 0.163; yes-rate 0.8%: FAIL; proceeded (D11) |
| NaN | 42 passes, all rescored in fp32 vision → 0 (D12) |

**Results (AUC on val).**

| Condition | What the model sees | AUC |
|---|---|---|
| C1 | video + box + speed sentence | **0.599** [0.41, 0.72] |
| C2 | video, no speed | 0.526 |
| C3 | gray frames + speed | 0.585 |
| C5 | target pedestrian masked + speed | 0.621 |
| C6 | random same-size patch masked + speed | 0.602 |
| C7 / C8 | S2 sampling, with / without speed | 0.786 / 0.729 |
| B-LR | 10 box/speed features (= G later) | **0.908** [0.88, 0.94] |

**Key contrasts.**

| Contrast | Value | What it shows |
|---|---|---|
| Gray frames − video (A) | −0.015 | Video adds almost nothing |
| Random mask − pedestrian mask (B) | −0.019 | Hiding the pedestrian doesn't hurt |
| Speed on − off (G_S1) | **+0.073 [+0.02, +0.13]** | The speed sentence carries the signal |
| B-LR − C1 (D) | **+0.309** | A trivial baseline wins by far |

**Remediations (40-track smoke subset).**
- **InternVL3-2B:** healthy pipeline but inverted ranking (C1 0.293). It reads speed the opposite way.
- **Qwen at 896 px:** C1 0.586, still below gray frames (0.702), and 2.9× slower.

**Pilot verdict.**
- **G1 FAIL, not rescued (D23).** The model does not use the pedestrian.
- That raised the question of *why*, and the study pivoted to "Seeing or Reasoning?".

---

## 3. Part 2: "Seeing or Reasoning?", design

**Splits.**

| Split | Tracks | Crossers | Clips | Role |
|---|---|---|---|---|
| Train (set01, 02, 04) | 843 | 227 (27%) | 23 | Fit supervised models (G, R1); Phase 2a replication |
| Val (set05, 06) | 239 | 53 (22%) | 11 | Develop and freeze |
| Test (set03) | 694 | 197 (28%) | 19 | One frozen run: the confirmatory numbers |

**Five cues**, from PIE annotations:
- walking;
- looking (toward the car);
- crosswalk (`signalized` ∈ C/CS, D15);
- signal (`signalized` ∈ S/CS, D16);
- intersection.

Crosswalk and signal are 91–94% collinear. For prediction they merge into **control**: 0 none / 1 marked only / 2 signal or stop (D18).

**Setups.**

| ID | Predictor | Input |
|---|---|---|
| G | LR, trained on train | 10 box geometry + speed features |
| R0 | VLM end to end | video (C1 with speed, C2 without) |
| R1 | LR, trained on train | true cues |
| R1-full | LR | true cues + geometry |
| R2 | VLM | true cues as sentences |
| R3 | the fixed R1 | the VLM's perceived cues |
| R4 | VLM | its own perceived cues as sentences |

**Estimands.**
- **P1 = R2 − R4** (primary): what imperfect seeing costs the VLM.
- **S1 = R1 − R3** (supporting): the same cost under a fixed supervised reader.
- **Oracle-to-VLM gap = R1 − R2** (speed off): the cue-use cost.

**VLM settings for every run.** Both answer orders averaged; fp16 with an fp32 output layer (D14); deterministic kernels (D28).

---

## 4. Part 2: validation results (Stages A–D)

| Quantity (val) | Value |
|---|---|
| Univariate cue AUCs | walking 0.70, crosswalk 0.66, signal 0.64, intersection 0.64, **looking 0.45** (crossers look less) |
| G (leave-one-clip-out) | 0.908 |
| R1, true cues | 0.804 |
| R1-text (sentences, no speed / speed) | 0.814 / 0.886: writing cues as text loses nothing |
| R2, VLM + true cues (speed on / off) | 0.761 / 0.728 |
| Perception AUC, best view | walking 0.80 (person crop), looking 0.70 (person), crosswalk 0.80 (full), signal 0.85 (scene), intersection 0.85 (full) |
| R3 / R4 | **0.498 / 0.517**: both at chance |
| **P1 (R2 − R4)** | **+0.244 [+0.17, +0.33]** |
| S1 (R1 − R3) | +0.306 [+0.19, +0.41] |
| Oracle-to-VLM gap | +0.076 [−0.04, +0.19]: not separable from 0 |
| R4 − R0 | −0.082 [−0.22, +0.06] |
| Verdict on val | **Row A: seeing-limited only** |

**Cue-flip (val).** The VLM uses walking and "any control" in the right direction. It treats **looking** as a crossing sign (the data says the opposite).

The validation results were then frozen (views, rules, U30 cut-off, combiners, analysis code; commit `48b16c8`) before test was opened.

---

## 5. Part 2: the freeze and the test results

All on test (694 tracks, 197 crossers, 19 clips), frozen code, run once.

| Predictor | Test AUC | Val AUC |
|---|---|---|
| G, geometry | **0.931** [0.90, 0.96] | 0.910 |
| R0, VLM end to end, with speed | **0.757** [0.66, 0.82] | 0.599 |
| R0, without speed | 0.602 | 0.526 |
| R1, true cues | **0.777** [0.72, 0.83] | 0.804 |
| R1-full, cues + geometry | 0.952 | 0.937 |
| R2, VLM + true cues (speed on / off) | **0.680** / 0.694 | 0.761 / 0.728 |
| R3, fixed R1 + perceived cues | **0.614** | 0.498 |
| R4, VLM + own perceived cues | **0.577** [0.50, 0.65] | 0.517 |

| Estimand | Test | Val |
|---|---|---|
| **P1 = R2 − R4 (primary)** | **+0.103 [+0.03, +0.18]** | +0.244 |
| **S1 = R1 − R3** | **+0.163 [+0.07, +0.25]** | +0.306 |
| Oracle-to-VLM gap, R1 − R2 (speed off) | **+0.083 [+0.02, +0.15]** | +0.076 (not clear) |
| R4 − R0 | **−0.181 [−0.27, −0.06]** | −0.082 |
| P1 by pedestrian size: small / mid / large | +0.173 / +0.105 / +0.047 | +0.35 / +0.28 / +0.16 |
| Leave-one-clip-out range of P1 | +0.079 to +0.130 | +0.223 to +0.265 |

**Frozen verdict: row C.** Both seeing and cue use limit the VLM. Seeing is the larger cost.

**Perception on test.**

| Cue | AUC | Says yes | Truly yes |
|---|---|---|---|
| walking | 0.77 | **67%** | 31% |
| looking | 0.66 | **4%** | 26% |
| crosswalk | 0.88 | 79% | 76% |
| signal | 0.84 | **50%** | 75% |
| intersection | 0.84 | **95%** | 75% |

Control accuracy is 62%. At signal-controlled crossings the signal is missed 193 of 520 times.

**What did not replicate from val.**
- "The VLM with true cues is best on the hard subset."
- "With perfect perception, the cue route beats asking directly."
- "Seeing costs about 3× cue use" (on test it is about 1.2–2×).

**What replicated exactly.**
- Every direction.
- The two costly perception errors.
- The VLM's cue-use pattern (cue-flip shifts identical to ±0.03).
- Larger costs for small pedestrians.

**Incremental value over geometry (test).**
- True cues add **+0.021** overall and +0.110 on the geometry-uncertain subset.
- Every VLM route adds at most +0.005.

---

## 6. Part 3: calibration replication on train (Phase 2a)

**Tag: pre-registered replication (cross-fitted train)**, not an untouched holdout. Calibration was fitted on val only
and applied to train; supervised models were fitted within 5 clip-grouped folds.

| | (a) original s > 0 | (b) prevalence-matched | (c) Platt |
|---|---|---|---|
| R4 | 0.584 | 0.597 | 0.547 |
| **P1 (R2 = 0.727)** | **+0.143 [+0.09, +0.20]** | **+0.130 [+0.08, +0.18]** | **+0.180 [+0.13, +0.23]** |
| Closure | — | +0.09 [−0.20, +0.34] | −0.26 [−0.75, +0.03] |
| S1 (R1 = 0.771) | +0.176 | +0.138 | +0.161 |

- **(d) gap:** R1 − R3-learned = **+0.149 [+0.06, +0.25]**.
- **Holm-corrected p:** every P1, S1 and (d) < 0.001; closures 0.48 and 0.16.
- **Verdict:** **PERCEPTION-DOMINANT**, "extracted cue representations are less useful under this protocol".

**Yes-rate against true rate:**

| Cue | Before, (a) | After, (b) | True |
|---|---|---|---|
| walking | 71% | 37% | 41% |
| looking | 8% | 26% | 28% |
| signal | 32% | 57% | 62% |
| intersection | 90% | 70% | 69% |

**Meaning.** Fixing the yes/no thresholds fixes the yes-rates but not the predictions. The information the predictor
needs is not in the perception scores, however they are thresholded.

---

## 7. Part 4: local diagnostics (Phase 2b)

**Tag: diagnostic on frozen test scores.** Pre-registered in `phase2b/prereg_2b.md` (commit `823f073`).

### 7.1 Geometry audit (`phase2b/audit_geometry.md`)

**Data check.** S1 was rebuilt from the PIE annotations: 0 mismatches on train, val and test. The refit G is identical to the frozen G.

| G AUC | Train | Val | Test |
|---|---|---|---|
| Full | 0.895 | 0.908 | 0.931 |
| Speed only | 0.823 | 0.841 | **0.889** |
| Motion only | 0.786 | 0.838 | 0.837 |
| Position only | 0.571 | 0.617 | 0.638 |
| Scale only | 0.468 | 0.472 | 0.425 |
| TTE bins 30–40 / 40–50 / 50–60 | 0.93 / 0.88 / 0.89 | 0.93 / 0.89 / 0.88 | 0.92 / 0.96 / 0.92 |
| Mean relative track position, crossers / non-crossers | 0.39 / 0.77 | 0.28 / 0.74 | **0.42 / 0.72** |
| **Phase-matched G** | 0.668 | 0.712 | **0.756 [0.69, 0.81]** |
| **Drop from S1** | +0.227 | +0.196 | **+0.174 [+0.13, +0.23]** |

**Meaning.**
- **Geometry's 0.93 is mostly ego speed and box motion.**
- **Part of it is a sampling artefact.** PIE's benchmark windows put crossers early in their tracks and non-crossers late. Matching that phase cuts G to about 0.76 on test.
- So "the VLM adds nothing over geometry" holds **under the standard sampling only**. Whether the VLM would add something on phase-matched windows is not measured.
- **P1 is not affected.**

### 7.2 Shapley decomposition of S1 (`phase2b/shapley.md`)

The fixed R1 model (never refit), all 16 combinations of true and perceived cues, exact Shapley values (sum = S1, checked).

| Cue | Test share | Test value | Val share |
|---|---|---|---|
| **walking** | **61%** | **+0.098 [+0.05, +0.15]** | 38% |
| **control** | **39%** | +0.064 [−0.01, +0.12] | 54% |
| intersection | 0% | +0.000 | 8% |
| looking | 0% | −0.000 | 0% |
| S1 | | +0.163 [+0.07, +0.25] | +0.306 |

**Meaning.** The whole perception cost is walking plus traffic control. On test, walking is the only part whose CI excludes 0.

### 7.3 Control-2 sensitivity (`phase2b/control2.md`)

**Tag: diagnostic on frozen test scores.** Only 6 test tracks are "marked crossing only", so control was collapsed to none vs any and R1–R4 were rerun. R2/R4 use new 2-level text passes (TC2L, 16,656 passes).

| Quantity (test) | 2-level | Frozen 3-level |
|---|---|---|
| R1 | 0.778 | 0.777 |
| R3 | 0.668 | 0.614 |
| R2 / R4, speed on | 0.685 / 0.597 | 0.680 / 0.577 |
| **P1 = R2 − R4 (primary)** | **+0.088 [+0.02, +0.16]** | +0.103 [+0.03, +0.18] |
| **S1 = R1 − R3** | **+0.110 [+0.05, +0.18]** | +0.163 [+0.07, +0.25] |
| **Gap = R1 − R2 (speed off)** | **+0.044 [−0.01, +0.09]** | +0.083 [+0.02, +0.15] |
| R1-3L − R1-2L | −0.001 | – |

- Perceived control (any): accuracy 0.867. 526 tracks truly have control and 578 are perceived to.
- **Cue-flip** (Δs, cue present − absent, speed on): walking +0.46, control +0.44, looking **+0.13** (data says −0.015, so the sign is wrong), intersection +0.04.

**Meaning.**
- The seeing cost holds: P1 and S1 stay above 0.
- Splitting marked from signal adds nothing to R1.
- The cue-use gap halves and is no longer clear at clip level. What is left of it is mostly "looking means crossing".
- Eight claims in `RESULTS_OVERALL.md` that rest on marked vs signal (n = 6) are marked **not supported**; the list is in `phase2b/control2.md`.

---

## 8. What everything together means

1. **Seeing is the main bottleneck, and it is robust.** It shows up:
   - on val (P1 +0.24);
   - on test (P1 +0.10, S1 +0.16);
   - on train under cross-fitting (P1 +0.14);
   - under three calibration methods (+0.13 to +0.18);
   - and under a learned reader of the perception scores (+0.15).
2. **It is not a threshold problem.** The model's perception scores rank cues reasonably (AUC 0.66–0.88), but they do not carry what a predictor needs. Recalibration fixes the yes-rates and leaves P1 unchanged.
3. **Two perceptions matter.**
   - **Walking:** motion over-called; 61% of S1 on test.
   - **Traffic control:** signals missed; 39% of S1.

   Looking and intersection errors cost nothing.
4. **Cue use is a real but smaller cost** (+0.08 on test, +0.05 on train; +0.04, not clear, with 2-level control). It comes from common-sense assumptions that don't fit PIE, chiefly "looking means crossing". The claims about signal vs marked crossings are withdrawn (n = 6).
5. **The cue route is a diagnostic, not a better predictor.** Asking directly (0.757 with speed) beats the cue route (0.577) on test. Much of that is the speed sentence, which the VLM uses with video but ignores with cue text.
6. **Geometry baselines on PIE need care.** The standard sampling leaks the track phase. A phase-matched geometry baseline is about 0.17–0.23 AUC weaker.
7. **Whether any of this holds for other VLMs is unknown** until the InternVL3-2B replication runs.

---

## 9. Run health across all GPU runs

| Run family | Passes | NaN in final scores | Determinism (repeats) | Notes |
|---|---|---|---|---|
| Pilot full val (C1–C8) | 4,796 | 0 (42 fp32 retries) | 0.031 (fp16 head) | Fixed later by D14 |
| Val C / D3 / D5 | 5,736 / 4,780 / 956 | 0 | 0 / 7.1e-3 (D24) / 0 | Full D3 repeat bit-identical (D28) |
| Test TC / TD3a-c / TD5 / TR0 | 16,656 / 13,880 / 2,776 / 2,776 | 0 | 0; in-run rescore drift ≤ 0.028 (D24) | D24 worst-case P1 change 0.018 < CI lower bound 0.028 |
| Train KPa-d / KR2 / KR4 | 8,430 / 3,372 / 10,116 | 0 | repeats bit-identical; rescore ≤ 0.024 | Phase 2a |
| Test TC2L (2-level) | 16,656 | 0 | 0 (repeats bit-identical) | Phase 2b |

Every data-validity check passed on every split. No run was stopped.

---

## 10. Limitations

1. **One model, one dataset.** Qwen2.5-VL-3B only; PIE only.
2. **PIE annotations are treated as truth.** Crosswalk and signal come from a proxy attribute (D15, D16), because PIE's `designated` field is empty.
3. **Choices made on val.** Views, the U30 cut-off and the combiners were chosen on val. U30 did not transfer well to test, and one frozen view (intersection) was not the best on test. Both are reported, not changed.
4. **Phase 2a is a cross-fitted replication on train, not a new holdout.**
5. **The phase-matched geometry result has no VLM counterpart yet.** It needs new GPU passes on the re-windowed tracks.
6. **Marked-only crossings are too rare** (6 on test, 5 on val) for any claim that rests on them.
7. **The D24 in-run rescore drift** leaves a thin margin on test (0.018 against 0.028). Separate runs reproduce exactly.

---

## 11. Open items

| Item | Status |
|---|---|
| InternVL3-2B replication (Phase 2b Step 4) | On hold by your decision; its freeze addendum must be committed before its test run |
| R0V (fresh R0 on val vs the pilot's R0) | ✅ Done (8 Dec): fresh scores match the pilot's on all 239 val tracks (r = 0.9996; largest per-track difference 0.014 C1, 0.018 C2; val AUC C1 0.599 → 0.599, C2 0.526 → 0.525) |
| VLM scores on phase-matched windows | Not planned yet; would test the geometry claim properly |
| Figures 1–3 for the test results | Not yet made |
| Second Kaggle account token | **Rushabh should regenerate it** |

---

## 12. Accuracy and ROC AUC for every predictor (for the paper)

**Tag: exploratory.** AUC values are the frozen ones. Accuracy, balanced accuracy and F1 were not in any pre-registration. They were computed on 7 Dec from the saved prediction files (`analysis_predictions_{test,val}.csv`, `calib_train_predictions.csv`) without re-running anything.

**Thresholds.**
- **Default:** p > 0.5 for the logistic and GBT models; s > 0 (P(Yes) > P(No)) for VLM scores.
- **Matched:** the top-k scores are called "yes", where k is the number of true crossers. The yes-rate then equals the crossing rate. This uses the split's base rate, so it is an upper-bound style comparison.

**Use AUC as the headline metric.** The classes are imbalanced, so plain accuracy flatters weak models. The VLM cue prompts (R2, R4) never answer "yes" at s > 0, so their default accuracy equals the always-"not crossing" rate.

### 12.1 PIE test (694 tracks, 28.4% cross; always "not crossing" = 0.716)

| Predictor | ROC AUC | Acc (default) | Bal. acc (default) | F1 (default) | Acc (matched) | F1 (matched) |
|---|---|---|---|---|---|---|
| R0 / C1, VLM end to end, with speed | 0.757 [0.66, 0.82] | 0.764 | 0.598 | 0.339 | 0.767 | 0.589 |
| R0 / C2, VLM end to end, no speed | 0.602 | 0.725 | 0.531 | 0.143 | 0.666 | 0.411 |
| R2, VLM + true cues, speed on | 0.680 | 0.716 | 0.500 | 0.000 | 0.749 | 0.558 |
| R2, speed off | 0.694 | 0.716 | 0.500 | 0.000 | 0.752 | 0.563 |
| R4, VLM + own perceived cues, speed on | 0.577 [0.50, 0.65] | 0.716 | 0.500 | 0.000 | 0.617 | 0.325 |
| R4, speed off | 0.585 | 0.716 | 0.500 | 0.000 | 0.634 | 0.355 |
| R3, fixed R1 + perceived cues | 0.614 | 0.633 | 0.541 | 0.338 | 0.625 | 0.340 |
| R1, true cues (LR) | 0.777 [0.72, 0.83] | 0.720 | 0.509 | 0.040 | 0.749 | 0.558 |
| R1-GBT, true cues | 0.754 | 0.790 | 0.709 | 0.585 | 0.738 | 0.538 |
| R1-text, cue sentences + speed (LR) | 0.895 | 0.878 | 0.847 | 0.783 | 0.876 | 0.782 |
| G, geometry (LR, 10 features) | 0.931 [0.90, 0.96] | 0.883 | 0.831 | 0.776 | 0.885 | 0.797 |
| R1-full, cues + geometry (LR) | 0.952 | 0.908 | 0.868 | 0.827 | 0.908 | 0.838 |
| G, phase-matched windows (Phase 2b) | 0.756 [0.69, 0.81] | – | – | – | – | – |
| R2-2L / R4-2L, control none vs any (Phase 2b) | 0.685 / 0.597 | – | – | – | – | – |

### 12.2 PIE val (239 tracks, 22.2% cross) and train (843 tracks, 26.9% cross, cross-fitted)

| Predictor | Val AUC | Val acc (default / matched) | Train AUC | Train acc (default / matched) |
|---|---|---|---|---|
| R0 / C1, with speed | 0.599 | 0.787 / 0.732 | – | – |
| R0 / C2, no speed | 0.526 | 0.770 / 0.682 | – | – |
| R2, speed on | 0.761 | 0.778 / 0.816 | 0.727 | 0.731 / 0.796 |
| R4, speed on | 0.517 | 0.778 / 0.674 | 0.584 (b 0.597, c 0.547) | 0.731 / 0.630 |
| R3 | 0.498 | 0.690 / 0.674 | 0.595 (learned 0.622) | 0.629 / 0.625 |
| R1 | 0.804 | 0.782 / 0.799 | 0.771 | 0.775 / 0.789 |
| G | 0.910 | 0.891 / 0.883 | 0.895 | 0.843 / 0.829 |
| R1-full | 0.937 | 0.895 / 0.900 | 0.928 | 0.867 / 0.881 |

Always "not crossing": 0.778 on val, 0.731 on train.

**Pilot (val), AUC only:**

| Condition | AUC |
|---|---|
| C1 (video + speed) | 0.599 |
| C2 (video, no speed) | 0.526 |
| C3 (gray frames + speed) | 0.585 |
| C5 (pedestrian masked + speed) | 0.621 |
| C6 (random patch masked + speed) | 0.602 |
| C7 / C8 (S2 sampling, with / without speed) | 0.786 / 0.729 |
| B-LR (10 box/speed features) | 0.908 |
| InternVL3-2B, smoke test, C1 | 0.293 |
| Qwen at 896 px, smoke test, C1 | 0.586 |

---

## 13. External replication (JAAD, strict transfer)

**Tag: external replication (JAAD, strict transfer).** Same model (Qwen2.5-VL-3B), with the PIE-frozen views, prompts, calibration parameters, 2-level control sentence and statistics. Nothing was tuned on JAAD test.
- Pre-registration: `jaad/prereg_jaad.md`; phase-matched R0 addendum: `jaad/prereg_jaad_addendum_pmR0.md`.
- Deviations: DJ-00 to DJ-09.
- Full results: `jaad/results/results_jaad.md`.
- JAAD test: 206 tracks, 132 crossers (64%), 93 clips. All runs complete, 0 NaN.

| Quantity | PIE test | JAAD test |
|---|---|---|
| G (geometry + vehicle state) | 0.931 | **0.486** (chance) |
| R0 C1, video + speed / C2, no speed | 0.757 / 0.602 | 0.602 / 0.630 |
| R1, true cues | 0.778 | 0.745 |
| R2, VLM + true cues (speed on / off) | 0.685 / 0.734 | 0.734 / 0.709 |
| R4(a), VLM + own perceived cues | 0.597 | 0.632 |
| R3(a), R1 + perceived cues | 0.668 | 0.665 |
| **P1 = R2 − R4(a)** | +0.088 [+0.02, +0.16] | **+0.102 [−0.00, +0.20]** (Holm p 0.46) |
| **S1 = R1 − R3(a)** | +0.110 [+0.05, +0.18] | **+0.080 [−0.03, +0.18]** |
| Gap R1 − R2 (speed off) | +0.044 [−0.01, +0.09] | +0.036 [−0.06, +0.15] |
| Outcome row | C | none (no CI excludes 0) |

**What transferred.**
- The direction and size of the perception cost: P1 is +0.10 on JAAD against +0.09 on PIE, and the leave-one-clip-out range is +0.08 to +0.12. The CI touches 0, so it does not reach the pre-registered criterion.
- The VLM's cue-use pattern is nearly identical:
  - cue-flip with speed on: walking +0.55 (PIE +0.46), control +0.44 (+0.44), looking +0.27 (+0.13);
  - looking is again used against the data direction (JAAD train −0.06).
- Looking is again rarely perceived: the model says yes for 7% against a true 34%.

**What did not.**
- **Walking perception is good on JAAD** (AUC 0.86; yes 87% against a true 78%). So walking contributes almost none of S1: Shapley +0.004, against 61% of S1 on PIE.
- **On JAAD, S1 is mostly control** (+0.067 [+0.00, +0.13], 84% of S1). Signals are almost never perceived: scene-view AUC 0.51, yes 1% against a true 11%.
- **Geometry is at chance on JAAD** (G 0.486). JAAD's S1 windows don't separate crossers by track phase the way PIE's do. Phase matching barely moves G (+0.071) or R0 (C1 +0.026 [−0.06, +0.12]).

**Secondary.** None of these changes the picture:
- 3-level control: P1 +0.096;
- JAAD-tuned perception: P1 +0.065 to +0.102;
- JAAD val (27 tracks): descriptive only.

---

## 14. Same-scene target switch and walking correction (PIE test)

**Tag: target-switch study (PIE test, Qwen2.5-VL-3B).**
- Pre-registration: `target_switch/prereg_target_switch.md` (commit `a4d03e0`, hashes in `frozen_ts.json`).
- Deviations: TS-01 to TS-09 in `target_switch/deviations_ts.md`.
- Full results: `target_switch/results_target_switch.md`.
- 70 new Kaggle passes (`TTS3A_qwen`), 0 NaN, determinism 0. The rebuilt R4(a) prompts are identical to the frozen TD5 prompts. The frozen PIE test analysis is untouched.

**1. The pair test is not possible on these datasets (gate STOP).**
- **PIE test:** 12 same-scene crosser / non-crosser encounters from 4 videos. The gate needs at least 20 encounters and 5 videos.
- **JAAD test:** 6 encounters from 2 videos.
- **Why:** people visible next to a crosser for its whole window are almost always crossing too (914 of 946).
- **Consequence:** Stages 2, 3b and 4 (pair inference and pair concordance) were not run.

**2. Pooled vs within-video AUC** (existing frozen scores; descriptive):

| Method | Pooled | Within-video, pair-weighted | Within-video, each video equal | Gap (each video equal) |
|---|---|---|---|---|
| R0-C1 | 0.757 | 0.741 | 0.651 | +0.107 [+0.02, +0.19] |
| G | 0.931 | 0.928 | 0.920 | +0.011 [−0.02, +0.05] |
| R2 | 0.680 | 0.712 | 0.639 | +0.040 [−0.04, +0.13] |
| R4(a) | 0.577 | 0.581 | 0.548 | +0.028 [−0.05, +0.11] |

Part of R0's pooled AUC comes from telling videos apart; G's does not. Co-temporal AUC can't be computed, because no crosser and non-crosser windows overlap.

**3. Walking correction on all 694 test tracks** (R4walk is R4 with the true walking cue in place of the perceived one):

| Calibration, speed | R4 | R4walk | R4walk − R4 [95% CI] | Share of P1 |
|---|---|---|---|---|
| **(a), on (primary)** | 0.577 | 0.631 | **+0.055 [−0.02, +0.14]**, Holm p 0.38 | 0.53 |
| (b), on | 0.489 | 0.645 | +0.156 [+0.06, +0.27] | 0.82 |
| (c), on | 0.422 | 0.610 | +0.188 [+0.08, +0.31] | 0.73 |
| (a), off | 0.585 | 0.723 | +0.138 [+0.07, +0.21] | 1.27 |
| (b), off | 0.529 | 0.686 | +0.157 [+0.07, +0.25] | 0.95 |
| (c), off | 0.541 | 0.688 | +0.147 [+0.06, +0.23] | 0.96 |

- **Primary:** positive, but the CI includes 0, so not clear.
- **Secondary:** all five other families are clear (Holm p < 0.001), recovering 73–96% of P1 (127% for (a) with speed off).
- **The gain follows the error type:**
  - (a) over-calls walking: fixing its false positives carries the gain with speed off (+0.123);
  - (b) and (c) under-call it: fixing their false negatives carries it (+0.138 and +0.180 with speed on).
- **Additive:** making only walking perceived, with every other cue true, costs R2 about as much as the correction gains (R2 − R2walkwrong within 0.03 of R4walk − R4 in every family).
- **New descriptive result:** on test with speed on, the calibrated R4 routes rank worse than (a): (b) 0.489, (c) 0.422. Before this run they had only been scored on train.

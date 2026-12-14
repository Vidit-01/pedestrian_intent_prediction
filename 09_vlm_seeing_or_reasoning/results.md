# Pilot results: do VLMs use pedestrian visual cues? (PIE val, zero-shot)

Status as of 6 Dec 2026: **the audit pilot is closed** (G1 FAIL, not rescued; D23). Its results are now motivation and context for the follow-up study **"Seeing or Reasoning?"** in `seeing_or_reasoning/` (§8). Spec: `../pilot.md`. Departures from the spec: `deviations.md` (D1–D13, D23). Auto-generated tables with every CI: `pilot_report.md`. PIE test was not touched.

## Summary

- **G1 fails for Qwen2.5-VL-3B at 672 px.** AUC(C1) = 0.599 against a 0.60 threshold, and the clip-cluster 95% CI lower bound is 0.413 against a 0.50 requirement. The model is barely above chance at predicting crossing.
- **The model does not use the pedestrian.**
  - Showing a gray screen instead of the video costs only 0.015 AUC (C3 0.585 vs C1 0.599).
  - Masking out the pedestrian does not hurt (C5 0.621 ≥ C1 0.599, and ≥ a random-patch mask, C6 0.602).
  - Its small signal comes from the ego-speed sentence (+0.073 AUC).
- **A trivial baseline wins by a wide margin.** Logistic regression on 10 simple features reaches 0.908.
- **Closed: G1 FAIL, not rescued (decision D23, 6 Dec 2026).**
  - Remediation (a), InternVL3-2B, ranks inverted on the smoke subset (C1 0.293).
  - Remediation (b), Qwen at 896 px, shows no visual contribution on the smoke subset: C1 0.586 [0.27, 0.89] vs gray frames + speed 0.702 (exploratory, 40 tracks). It is not run on full val.
  - The borderline rule (+300 PIE train tracks) is not executed: the study has pivoted, so G1 no longer gates anything.
  - These results are now motivation and context for "Seeing or Reasoning?" (§8, `seeing_or_reasoning/`).

## 1. Data (PIE val = set05 + set06)

| Item | Value |
|---|---|
| Clips | 11 |
| S1: benchmark windows, TTE 30–60 frames, one random window per track (seed 0) | 239 tracks, 53 crossing (22.2%), 63 "irrelevant" pedestrians kept as label 0 |
| S2: phase-matched sampling | 243 tracks, 55 crossing |
| S3: ego-speed range < 2 km/h (subset of S1) | 137 tracks (57%), 29 crossing |
| Smoke subset | 40 tracks, 12 crossing |
| Our parser vs PIE's official database | 0 mismatches in every field |
| Our windows vs PIE benchmark generator (val) | 239/243 in common; 0 event, label, window or TTE mismatches. The 4 generator-only tracks are shorter than the 46 frames a window needs |
| Same check on train | 843/875, 0 mismatches |
| Frame extraction | all 11 clips: decoded frame count = annotated frame count |
| B-LR baseline (10 features, trained on train S1, n = 843, 227 crossing) | train CV AUC 0.911 |

## 2. G0: does the pipeline work?

| Check | Smoke (40 tracks, 800 passes) | Full val (239 + 243 tracks, 4,796 passes) | Status |
|---|---|---|---|
| Data validity | — | 0 mismatches vs the generator (above); 30 QA sheets checked | PASS |
| Visual QA | — | contact sheets + zoom mosaics; programmatic mask checks: 0 failing frames over 239 tracks × 16 frames for C5 and C6 | PASS |
| Yes/No tokens | single tokens: "Yes" 9454, "No" 2753 | same | PASS |
| Yes+No probability mass | median 0.995 | median 0.995 (min 0.993) | PASS |
| Determinism (10 rescored C1 passes; plan: \|Δs\| < 1e-3, fp16 up to 1e-2) | 0.0 | **0.031** (2 of 10 passes differ by 1–2 fp16 steps of 1/64) | **FAIL** (fp16 GPU nondeterminism, not a pipeline bug) |
| Throughput (plan: ≤ 3 s per pass) | 5.60 s | 5.62 s | **FAIL**; kept 672 px by decision (D10) |
| Score spread (plan: SD(s) in C1 > 0.3) | 0.187 | **0.163**; yes-rate 0.8% | **FAIL**; proceeded by decision (D11) |
| NaN (fp16 overflow) | 2 passes | 42 passes (6 tracks), all rescored with the vision tower in fp32 → 0 NaN | fixed (D12) |
| Run completeness | 800/800 | 4,796/4,796, both GPU workers exit 0 | PASS |

The model answers "No" for almost every input (top token "No" in 4,646 of 4,796 passes). AUC uses only the ranking of s = log P(Yes) − log P(No), but scores are coarse: 144 of the 239 C1 track scores tie with another track.

## 3. Full PIE val results (Qwen2.5-VL-3B-Instruct, rev 6628554, fp16, 672×378, 16 frames)

### 3.1 AUC per condition

95% CIs from the clip-cluster bootstrap (11 clips, 2,000 resamples) and the track bootstrap.

| Condition | What the model sees | AUC | CI cluster | CI track | SD(s) | mean \|order effect\| |
|---|---|---|---|---|---|---|
| C1 | full video + red box + speed sentence (S1) | **0.599** | [0.413, 0.718] | [0.497, 0.694] | 0.163 | 0.094 |
| C2 | full video, no speed (S1) | 0.526 | [0.354, 0.627] | [0.429, 0.623] | 0.188 | 0.257 |
| C3 | gray frames + speed | 0.585 | [0.493, 0.688] | [0.497, 0.671] | 0.191 | 0.513 |
| C4 | gray frames, no speed | 0.500 | constant input | — | 0.000 | 0.453 |
| C5 | target pedestrian masked + speed | 0.621 | [0.410, 0.729] | [0.519, 0.714] | 0.175 | 0.093 |
| C6 | same-size random patch masked (3 offsets) + speed | 0.602 | [0.418, 0.725] | [0.499, 0.696] | 0.162 | 0.095 |
| C7 | full + speed, S2 sampling | 0.786 | [0.664, 0.866] | [0.703, 0.862] | 0.206 | 0.105 |
| C8 | full, no speed, S2 sampling | 0.729 | [0.566, 0.825] | [0.640, 0.812] | 0.211 | 0.262 |
| B-LR | 10 hand features | **0.908** | [0.884, 0.935] | [0.863, 0.949] | — | — |

- On the S3 subset: C1 0.651, C2 0.575.
- DeLong 95% CI for AUC(C1): [0.502, 0.697].
- Relevant pedestrians only (n = 176, 53 crossing): C1 0.610, C3 0.572, C5 0.614, C6 0.612, B-LR 0.928. The pattern is the same.

### 3.2 Contrasts

| Contrast | Definition | Point | CI cluster | CI track | DeLong p | Leave-one-clip-out range |
|---|---|---|---|---|---|---|
| A | AUC(C3) − AUC(C1) | −0.015 | [−0.150, 0.208] | [−0.134, 0.106] | 0.81 | [−0.077, 0.061] |
| B | AUC(C6) − AUC(C5) | −0.019 | [−0.083, 0.087] | [−0.072, 0.041] | 0.51 | [−0.050, 0.011] |
| V | AUC(C2) − AUC(C4) | +0.026 | [−0.146, 0.127] | [−0.071, 0.123] | 0.59 | [−0.035, 0.074] |
| G_S1 | AUC(C1) − AUC(C2) | +0.073 | [0.024, 0.133] | [0.024, 0.124] | 0.0025 | [0.056, 0.089] |
| G_S2 | AUC(C7) − AUC(C8) | +0.057 | [0.017, 0.115] | [0.027, 0.091] | 0.0006 | [0.044, 0.077] |
| G_S3 | G_S1 on the S3 subset | +0.076 | [0.020, 0.136] | [0.010, 0.147] | 0.026 | [0.056, 0.083] |
| D | AUC(B-LR) − AUC(C1) | +0.309 | [0.194, 0.500] | [0.214, 0.409] | 6e-10 | [0.263, 0.350] |

### 3.3 Gates (pilot.md §7; point-estimate rules)

| Gate / signal | Rule | Value | Result |
|---|---|---|---|
| **G1** | AUC(C1) ≥ 0.60 **and** cluster-CI lower bound > 0.50 | 0.599; lower bound 0.413 | **FAIL** |
| A, speed sufficiency | A ≥ −0.03 | −0.015 | yes |
| B+, pedestrian use | B ≥ 0.03 | −0.019 | no |
| B−, vision ≠ pedestrian | V ≥ 0.05 and B ≤ 0.01 | V +0.026 | no |
| C, speed artefact | G_S1 ≥ 0.03 and (G_S2 or G_S3 ≤ G_S1 / 2) | 0.073; 0.057; 0.076 | no |
| D, trivial baseline (supporting only) | AUC(B-LR) ≥ AUC(C1) | 0.908 vs 0.599 | yes |

- Story signals among A, B±, C: 1 (A). This would mean CONDITIONAL GO if G1 had passed.
- Borderline flag: the G1 AUC is within 0.01 of 0.60.

### 3.4 How robust is the G1 miss?

- **The AUC part is a coin flip.** Re-adding the observed fp16 jitter (±1 step on 20% of passes, 2,000 simulations) moves AUC(C1) within [0.597, 0.603], and it reaches ≥ 0.60 in 46% of simulations. That part of G1 is undecided at fp16 precision.
- **The CI part fails robustly.** The cluster-bootstrap lower bound is 0.413, driven by only 11 clips. Even the track-level and DeLong lower bounds sit at 0.50. So G1 fails whatever the fp16 noise does.

## 4. What the results say

1. **The pedestrian is not being used.**
   - Removing the target pedestrian (C5) does not lower AUC (0.621 vs 0.599).
   - Removing all visual content (C3, gray frames) costs 0.015.
   - Without speed, the video alone gives 0.526, close to chance.
2. **The ego-speed sentence carries the model's small signal.**
   - It adds +0.07 AUC.
   - The gain holds under phase-matched sampling (S2) and among near-constant-speed tracks (S3). So it is not just the benchmark's sampling or reaction leakage, and signal C is absent.
3. **Sampling dominates everything else.**
   - Under S2 (windows that end at the crossing), the same model scores 0.786.
   - B-LR scores 0.908 on S1 with 10 simple features.
4. **The model's answers are badly calibrated.**
   - It says "No" 99% of the time.
   - Without an image, the answer order (Yes/No vs No/Yes) shifts s by about 0.5.

These are directional pilot results: 53 crossing tracks in 11 clips, thresholds on point estimates, and wide CIs.

## 5. Remediations and closure (pilot.md §7–§8)

| Step | Why | Status |
|---|---|---|
| Remediation (a): InternVL3-2B smoke test (40 tracks) | G1 failed; remediations are chosen on the smoke subset | **done** (see §5.1): pipeline healthy, but the ranking is inverted (C1 AUC 0.293) |
| Remediation (b): Qwen at 896 px, smoke test | second allowed remediation | **done** (see §5.1, exploratory): C1 0.586 vs 0.436 at 672 px on the same 40 tracks, but still below gray frames (C3 0.702), and 2.9× slower |
| Full val run of the chosen remediation | decides G1 | **not run** (D23) |
| Borderline rule: +300 PIE train tracks | G1 AUC within 0.01 of the threshold | **not executed** (D23): G1 no longer gates anything |
| Final decision | — | **Closed: G1 FAIL, not rescued** (D23). `pilot_report.md` stays the auto-generated record (`python ingest.py`). Work continues in `seeing_or_reasoning/` (§8) |

### 5.1 Remediation smoke tests (40 tracks, 12 crossing; only used to choose a remediation)

| Run | C1 | C2 | C3 | C5 | C6 | C7 | C8 | SD(s) C1 | yes-rate C1 | s/pass | NaN | determinism |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-VL-3B, 672 px (reference) | 0.436 | 0.311 | 0.702 | 0.552 | 0.429 | 0.787 | 0.701 | 0.187 | 0% | 5.6 | 2 (fixed) | 0.0 |
| (a) InternVL3-2B, 448² per frame | **0.293** | 0.347 | 0.403 | 0.360 | 0.290 | 0.449 | 0.438 | **0.683** | 12.5% | 2.2 | 0 | 0.0 |
| (b) Qwen2.5-VL-3B, 896 px | 0.586 | 0.439 | 0.702 | 0.610 | 0.595 | 0.795 | 0.728 | 0.174 | 0% | 16.2 | 0 (60 fp32-vision retries) | 0.016 |

**InternVL3-2B: the pipeline works but the ranking is inverted.**
- G0 passes outright: score spread 0.68 > 0.3, 2.2 s per pass, no NaNs, determinism exactly 0.
- Every condition's AUC is below 0.5, and C1 is 0.293 (track-bootstrap CI [0.13, 0.50]).
- Checks rule out a bug: the prompt is right, the Yes/No ids are the same as Qwen's, and s = log P(Yes) − log P(No) holds for every pass.
- The cause is how the model reads speed. With gray frames, InternVL's s rises with ego speed (Spearman ρ = +0.35); Qwen's falls (−0.18). In PIE the car is usually slow when a pedestrian is about to cross, so a model that says "Yes" more at high speed ranks crossers below non-crossers.
- G1 uses the score as given, and flipping its sign after seeing the data would be a post-hoc change. So (a) gives no route to passing G1.

**Qwen2.5-VL-3B at 896 px (exploratory: 40 tracks, 12 crossing, 10 clips): higher C1, but the video still adds nothing over gray frames.**
- On the 40 smoke tracks, C1 rises from 0.436 (672 px) to 0.586, clip-cluster 95% CI [0.27, 0.89] (track bootstrap [0.35, 0.82]). The interval spans chance; this is a smoke-test estimate, not a G1 value.
- Other conditions, with their clip-cluster CIs: C3 0.702 [0.59, 0.90]; C5 0.610 [0.23, 0.90]; C6 0.595 [0.27, 0.90].
- Gray frames + speed (C3) give 0.702 at both widths. C1 < C3 at 896 px too: the full video scores below no video at all (A = +0.116).
- Masking the pedestrian still does not hurt (C5 0.610 ≥ C1 0.586; C6 0.595). The speed sentence carries the signal (G_S1 = +0.147).
- The model still never says "Yes" in C1 (yes-rate 0%; top token "No" in 787 of 800 passes); SD(s) 0.174, below the 0.3 spread criterion.
- Cost: 16.2 s per pass (p95 45 s), 2.9× the 672 px run; a full val run (4,796 passes) would take about 21 GPU-hours. Determinism 0.016 = 1 fp16 step; 60 passes needed the fp32-vision retry, after which 0 NaN.
- Analysis: `outputs/smoke-qwen-w896/analysis/`; `pilot_report.md` regenerated. Not run on full val (D23).

## 6. Limitations

- **Small sample.** 53 positives (the plan expected about 70) in 11 clips. The clip-cluster bootstrap has only 11 clusters.
- **Tiny targets.** Pedestrians are about 12 px wide on the 672 px canvas, and about 8 px in InternVL's 448×448 frames.
- **AreaMask (C6) is a weak control.** About 40% of its patches fall in the top 40% of the frame (sky, buildings), while targets sit near y/H ≈ 0.72. This biases B upward. B is negative anyway.
- **Occlusion.** Some targets are partly occluded by vehicles for part of the window.
- **fp16 on T4.** Determinism holds only to 1–2 fp16 steps, and 42 passes needed the fp32-vision retry.

## 7. Files

- **Full run:** `outputs/full-qwen-w672/`. Scores (`scores_full.parquet`, per-pass jsonl), `g0_summary_full.json`, `determinism.json`, `prompt_example.json`, `config.yaml`, `run_log.txt`.
- **Analysis:** `outputs/full-qwen-w672/analysis/`. `pilot_results.json`, `track_scores_S1.csv`, `track_scores_S2.csv`, `reliability_C1_C3.png`.
- **Smoke run:** `outputs/smoke/`.
- **Data and QA:** `outputs/data/pie_val/` (samples, `setup_report.json`, contact sheets, QA sheets) and `outputs/qa_review/`.

## 8. Follow-up study: "Seeing or Reasoning?" (PIE val, Stages A–D; status 6 Dec 2026)

Protocol: `seeing_or_reasoning/AGENT_PROMPT.md`. Code and outputs: `seeing_or_reasoning/`. Deviations: D14–D25 in `deviations.md`. PIE test (set03) has not been opened and stays closed until the Stage F freeze is committed. CIs are clip-cluster bootstrap (2,000 resamples), the primary interval; track-bootstrap and DeLong CIs are in the JSON files. Every model is trained on train only (set01/02/04: 843 tracks, 227 positives, 23 clips) and evaluated on val (set05/06: 239 tracks, 53 positives, 11 clips).

| Stage | Status |
|---|---|
| A: annotation semantics (data-validity gate) | Done. The gate was triggered on `designated`, which is 100% missing; resolved by the user's decision D18 |
| B: geometry-hard split and CPU references | Done |
| C: R1-text (CPU) | Done |
| C: R2 oracle cue text and cue-flip (GPU, Qwen2.5-VL-3B, 5,736 text passes) | Done 6 Dec (v1 failed on every pass, tied lm_head, D14; rerun interactively with the fix). See 8.5 |
| D1: person and scene crops | Done; validity passed |
| D2/D3: perception (4,780 video passes) | Done 6 Dec. Determinism 7.1e-3 fails the 1e-3 criterion (D24, reported) |
| D: R3, R4 and gaps | Done 6 Dec (D5 pushed by API: 956 of 956 passes, determinism 0) |
| F: freeze; T: test | Not started |

### 8.1 Stage A: cue definitions (`cue_definitions.md`, `stageA_summary.json`)

- **Data checks.**
  - No cue is missing.
  - Boxes in the samples match the XML exactly (largest difference 0.0 px).
  - No clip appears in both train and val.
  - set03 was not touched.
- **Gate.** `designated`, the crosswalk field the prompt names, is absent from every attribute XML.
  - Crosswalk is taken from `signalized` ∈ {C, CS} instead (D15).
  - Signal is `signalized` ∈ {S, CS}, which counts a traffic light or a stop sign (D16).
- **Cue prevalence and univariate AUC (val):**

| Cue | Prevalence | Rate among crossers / non-crossers | Univariate AUC |
|---|---|---|---|
| walking (≥ 8 of 16 frames) | 0.32 | 0.62 / 0.23 | 0.696 |
| looking (≥ 1 frame) | 0.18 | 0.11 / 0.20 | **0.454** (crossers look less often) |
| crosswalk (C/CS) | 0.64 | 0.89 / 0.58 | 0.656 |
| signal (S/CS) | 0.63 | 0.85 / 0.57 | 0.640 |
| intersection (≠ midblock) | 0.68 | 0.91 / 0.62 | 0.644 |

- **Collinearity.**
  - φ(crosswalk, signal) is 0.91 on train and 0.94 on val.
  - φ(crosswalk, intersection) is about 0.8.
- **D18 (user decision).**
  - Crosswalk and signal stay separate perception targets.
  - For prediction they merge into one three-level cue, "crossing control": none / marked crossing only / signal or stop controlled.

| Control level | Train n (crossing rate) | Val n (crossing rate) |
|---|---|---|
| 0: none | 288 (9.7%) | 83 (7.2%) |
| 1: marked crossing only | 30 (80%) | 5 (40%) |
| 2: signal or stop controlled | 525 (33%) | 151 (29.8%) |

- **Spot-check.**
  - Scene cues agreed with the frames in 20 of 20 val tracks.
  - Track 6_3_1810 is listed in `flagged_tracks.csv`: at 672 px the target looks like construction barrels. It is kept, and an exclude-flagged sensitivity line is reported.

### 8.2 Stage B: geometry-hard split and CPU references (`stageB_report.md`, `stageB_results.json`)

**Geometry model and split.**
- G is the pilot's B-LR (10 features). With leave-one-clip-out over 34 clips, its AUC is 0.900 on train and 0.910 on val.
- The decision threshold is p = 0.183: the value that maximises balanced accuracy on train out-of-fold predictions (balanced accuracy 0.817).
- Split definitions:
  - H (geometry-hard) = G is unsure (|p − 0.5| < 0.25) or misclassifies the track.
  - E (geometry-easy) = all other tracks.
  - H30 = the 30% of tracks where G gives the true label the lowest likelihood (sensitivity variant).
- Val split sizes:

| Val subset | Tracks | Positives | Clips |
|---|---|---|---|
| H | 66 | 33 | 11 |
| E | 173 | 20 | 11 |
| H30 | 72 | 39 | 11 |

**AUC on val:**

| Predictor | all | H | E |
|---|---|---|---|
| R1-cues (L2-LR on 5 cue indicators) | 0.804 [0.68, 0.86] | 0.749 [0.57, 0.90] | 0.813 [0.67, 0.91] |
| R1-GBT, cues only | 0.816 [0.75, 0.85] | 0.780 [0.63, 0.94] | 0.810 [0.67, 0.91] |
| R1-full (cues + G features) | 0.937 [0.91, 0.96] | 0.685 [0.49, 0.79] | 0.996 [0.99, 1.00] |
| R1-GBT, full | 0.885 [0.82, 0.93] | 0.598 [0.39, 0.72] | 0.972 [0.92, 1.00] |
| G alone | 0.908 [0.88, 0.94] | 0.506* | 0.999 |
| R0 = pilot C1 (Qwen-3B, video + speed) | 0.599 [0.41, 0.72] | 0.482 [0.26, 0.65] | 0.660 [0.39, 0.83] |

\* G is near chance on H by construction, so this cell is not a comparison.

**Paired differences:**

| Quantity | all | H | E |
|---|---|---|---|
| AUC(R1-full) − AUC(G) | +0.029 [+0.01, +0.04] | **+0.179 [+0.08, +0.29]** | −0.003 [−0.01, +0.00] |
| AUC(R1-cues) − AUC(C1) | +0.205 [+0.05, +0.38] | +0.267 [+0.04, +0.54] | +0.153 [−0.03, +0.41] |

**Cue directions** (from GBT partial dependence on train, as D18 requires; not from LR coefficients):
- walking: +0.30 in mean predicted P(cross).
- looking: −0.02.
- intersection: +0.13.
- control: P(cross) = 0.10 at level 0, 0.64 at level 1 and 0.31 at level 2. Level 1 rests on only 30 train tracks.

**Reading (val, descriptive; claims come from test):**
- Oracle cues carry signal on their own.
- They add value where geometry fails: H, +0.18.
- The end-to-end VLM is at chance on H (0.48); its small signal sits on E.
- Excluding the flagged track changes nothing beyond the third decimal.

### 8.3 Stage C, CPU part: R1-text (`r1_text_results.json`)

R1-text is an L2-LR on frozen all-MiniLM-L6-v2 embeddings (rev c9745ed) of the exact R2 cue text (D22). C is chosen by clip-grouped CV on train.

| Quantity | all | H |
|---|---|---|
| R1-text, speed sentence off | 0.814 [0.75, 0.86] | 0.761 [0.61, 0.93] |
| R1-text, speed sentence on | 0.886 [0.82, 0.93] | 0.740 [0.54, 0.83] |
| R1-text (speed off) − R1-cues | +0.010 [−0.03, +0.09] | |
| R1-text (speed on) − R1-full | −0.051 [−0.11, −0.00] | |

Writing the cues as sentences keeps all of their information: a linear reader of the embedded text matches R1-cues. With speed on, R1-text is about 0.05 below R1-full, so the speed sentence carries less than the full set of G features.

### 8.4 Stage D1: crops (`outputs/crops_kernel/crop_report.json`, D20)

Crops are cut per track from frames at native resolution, with one fixed size per view and the red target box drawn in.

| View | Crop size | Long side (px) | Median size (px) | Upscaled |
|---|---|---|---|---|
| Person | 2× the box | 336 | 111 × 336 | 195 of 239 |
| Scene | 6× the box | 672 | 228 × 672 | 129 of 239 |

- **Validity:** 239 of 239 tracks pass in both views; the target is inside the crop in all 16 frames.
- **QA sheets** (`qa_crops/`, 20 tracks): no problems found. In 6_9_1979, the traffic lights are visible in the scene view.

### 8.5 Stage C, GPU part: R2 oracle cue text (`seeing_or_reasoning/stageC_report_qwen.md`, `stageC_results_qwen.json`)

Scores: `outputs/c_qwen/v2/C_qwen/`. 5,736 of 5,736 passes, 0 NaN, Yes/No mass median 0.995.

**D14 checks**
- fp32 output layer in every pass: yes, 1,434 of 1,434 in each answer-order × speed cell (NY/YN × on/off) and in every variant. 0.0% of pass scores lie on the fp16 1/64 grid (pilot: 100%).
- Determinism (10 rescored passes plus one pass repeated 10×): max |Δs| = 0, criterion < 1e-3, PASS.
- Ties among R2 track scores: speed on, 239 − 162 distinct = 77 ties (118 tracks share a score); speed off, 223 (only 16 distinct prompts). No track is tied with a track that has a *different* prompt, so all remaining ties are identical cue text. The pilot's fp16 head gave 144 ties over video inputs.

**AUC on val (clip-cluster 95% CI)**

| Predictor | all | H | E |
|---|---|---|---|
| R2, speed on | 0.761 [0.65, 0.82] | 0.789 [0.64, 0.92] | 0.694 [0.55, 0.85] |
| R2, speed off | 0.728 [0.59, 0.81] | 0.797 [0.62, 0.89] | 0.653 [0.48, 0.80] |
| R1-cues supervised oracle-cue reference | 0.804 [0.68, 0.86] | 0.749 [0.57, 0.90] | 0.813 [0.67, 0.91] |
| R1-full (cues + geometry) | 0.937 [0.91, 0.96] | 0.685 [0.49, 0.79] | 0.996 [0.99, 1.00] |
| R0 end-to-end (pilot C1, video + speed) | 0.599 [0.41, 0.72] | 0.482 [0.26, 0.65] | 0.660 [0.39, 0.83] |

**Gaps (paired)**
- Oracle-to-VLM gap, cues only (R1-cues − R2, speed off): +0.076 [−0.04, +0.19] on all; +0.160 [+0.07, +0.24] on E; −0.048 [−0.23, +0.17] on H.
- With context (R1-full − R2, speed on): +0.176 [+0.12, +0.27] on all; it comes from E (+0.303), not H (−0.104).
- R2 (speed on) − R0: +0.162 [−0.04, +0.37] on all; +0.307 [+0.11, +0.55] on H. Given the cues as text, the VLM ranks clearly better than it does from video.

**C4: cue-flip Δs (speed on / off) against the train data direction (GBT partial dependence)**
- **Looking:** +0.105 / +0.321. The sign is opposite to the data (GBT −0.015, crossing-rate diff −0.034): the VLM's prior "looking → crossing" does not hold in PIE.
- **Walking:** +0.429 / +0.792. The sign agrees.
- **Intersection:** +0.004 [−0.00, +0.02] / −0.130. With speed on the sign agrees, but the CI touches 0; with speed off it is the wrong sign (data +0.249).
- **Crossing control:** 1 vs 0 is +0.275 / +0.358 and 2 vs 0 is +0.284 / +0.305, both agreeing. 2 vs 1 is +0.009 / −0.053, against the data's −0.467: the VLM barely separates levels 1 and 2.

### 8.6 Stage D: perception and R3 (`seeing_or_reasoning/stageD_report.md`; full write-up in `seeing_or_reasoning/RESULTS_6Dec2026.md`)

- **Per-cue perception AUC, best view:**
  - walking: 0.803 (person crop)
  - looking: 0.703 (person crop)
  - crosswalk: 0.801 (full frame)
  - signal: 0.847 (scene crop)
  - intersection: 0.850 (full frame)
- **Person crops vs full frame:** walking +0.15 [+0.07, +0.30]; looking +0.14 [+0.00, +0.23].
- **Scene crops:** no gain.
- **R3 (R1 applied to perceived cues):** 0.498 [0.37, 0.59], against R1 0.804. The perception cost under a fixed supervised predictor is +0.306 [+0.19, +0.41], and +0.303 on H.
- **Which cues cause it** (exploratory swap ablation, D25): walking (yes-rate 70% vs prevalence 32%) and crossing control (60 of 151 controlled crossings perceived as a lower level).
- **R3-full:** 0.889, against G 0.908.
- **R4 (VLM given its own perceived cues as text):** 0.517 [0.42, 0.57] with speed on; 0.509 with speed off.
  - Perception cost within the language pipeline (R2 − R4, speed on): **+0.244 [+0.17, +0.33]**; on H, +0.260 [+0.10, +0.39].
  - Cue-mediated gain (R4 − R0): −0.082 [−0.22, +0.06]; on H, +0.047 [−0.15, +0.32].
- **Answer on val, for this model:** the VLM reasons from correct cues close to the supervised reference on H, but its perceived cues carry almost no crossing signal. The bottleneck is seeing.

### 8.7 Still to come in this section

- **Stage F and Stage T.**

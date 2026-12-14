# Stage C report: prediction from oracle cue text (InternVL3-2B, PIE val)

*Code: `src/prompts.py` (template, D21), `src/sor_score.py` (Kaggle scorer, D14), `src/r1_text.py` (D22), `src/stageC.py`. Numbers: `stageC_results_qwen.json`. AUC with clip-cluster 95% CI (2,000 resamples); track-bootstrap and DeLong CIs in the JSON. R2 = mean of both answer orders.*

## Pipeline checks

- Passes: 5736 / 6692; NaN: 0; Yes/No probability mass median 0.996; top tokens {'No': 6340, 'Yes': 352}.
- **Determinism with fp32 final norm + lm_head (D14):** max |Δs| = 0.00e+00 over 10 rescored passes + 1 pass repeated 10× (criterion < 1e-3: **PASS**).
- R2 score spread: SD(s) 0.536 (speed on), 0.689 (off); yes-rate 1.7% / 2.5%; mean |order effect| 0.623 / 0.306; distinct track scores 162 / 16 (the oracle text takes at most 2·2·2·3 = 24 cue patterns, plus speed).

## fp32 output layer (D14) and score resolution

- **fp32 head in every pass:** YES. logits dtype by answer order x speed: NY|sp0: {'torch.float32': 1434}; NY|sp1: {'torch.float32': 1434}; YN|sp0: {'torch.float32': 1434}; YN|sp1: {'torch.float32': 1434}. By variant: control_to_0: {'torch.float32': 624}; control_to_1: {'torch.float32': 936}; control_to_2: {'torch.float32': 352}; flip_intersection: {'torch.float32': 956}; flip_looking: {'torch.float32': 956}; flip_walking: {'torch.float32': 956}; oracle: {'torch.float32': 956}.
- Share of pass scores on the fp16 1/64 grid: 0.7% (the pilot's fp16 head: 100%).

| Track scores (R2, oracle, mean of orders) | n | n − distinct values | tracks sharing a score | distinct prompts | tracks tied with a *different* prompt |
|---|---|---|---|---|---|
| R2, speed on | 239 | 77 | 118 | 162 | 0 |
| R2, speed off | 239 | 223 | 238 | 16 | 0 |
| Pilot C1 (fp16 head, video) | 239 | 144 | 191 | — | — |

Identical prompts give identical scores at any precision, so ties among tracks with the same cue text (and speed) are expected; the head-resolution test is the last column.

## AUC on val

| Predictor | all | H | E | H30 (sens.) | all excl. flagged |
|---|---|---|---|---|---|
| R2 oracle-cue VLM prediction, speed on | 0.752 [0.70, 0.81] | 0.744 [0.58, 0.92] | 0.762 [0.66, 0.84] | 0.746 [0.59, 0.93] | 0.753 [0.70, 0.81] |
| R2 oracle-cue VLM prediction, speed off | 0.724 [0.65, 0.78] | 0.757 [0.61, 0.91] | 0.703 [0.57, 0.80] | 0.749 [0.59, 0.90] | 0.724 [0.65, 0.78] |
| R1-cues supervised oracle-cue reference | 0.804 [0.68, 0.86] | 0.749 [0.57, 0.90] | 0.813 [0.67, 0.91] | 0.747 [0.58, 0.90] | 0.804 [0.68, 0.86] |
| R1-full (cues + geometry) | 0.937 [0.91, 0.96] | 0.685 [0.49, 0.79] | 0.996 [0.99, 1.00] | 0.691 [0.50, 0.80] | 0.937 [0.91, 0.96] |
| R1-text, speed on | 0.886 [0.82, 0.93] | 0.740 [0.54, 0.83] | 0.928 [0.87, 0.98] | 0.732 [0.52, 0.83] | 0.886 [0.82, 0.93] |
| R1-text, speed off | 0.814 [0.75, 0.86] | 0.761 [0.61, 0.93] | 0.824 [0.68, 0.91] | 0.757 [0.61, 0.93] | 0.814 [0.75, 0.86] |
| R0 end-to-end (pilot C1, video + speed) | 0.298 [0.16, 0.38] | 0.375 [0.25, 0.59] | 0.202 [0.05, 0.36] | 0.371 [0.23, 0.59] | 0.297 [0.16, 0.38] |
| pilot C2 (video, no speed) | 0.333 [0.18, 0.42] | 0.417 [0.28, 0.61] | 0.243 [0.08, 0.40] | 0.416 [0.29, 0.62] | 0.330 [0.18, 0.42] |

**Gaps (paired, same tracks; clip-cluster CI):**

| Gap | all | H | E | H30 | all excl. flagged |
|---|---|---|---|---|---|
| Oracle-to-VLM gap, cues only: R1-cues − R2 (speed off) | +0.080 [-0.02, +0.15] | -0.008 [-0.17, +0.11] | +0.110 [+0.01, +0.18] | -0.002 [-0.18, +0.13] | +0.081 [-0.02, +0.15] |
| Oracle-to-VLM gap, with context: R1-full − R2 (speed on) | +0.185 [+0.13, +0.24] | -0.059 [-0.31, +0.12] | +0.234 [+0.16, +0.34] | -0.055 [-0.30, +0.12] | +0.184 [+0.13, +0.24] |
| Same text, supervised vs zero-shot: R1-text − R2 (speed off) | +0.090 [+0.03, +0.15] | +0.004 [-0.16, +0.14] | +0.121 [+0.03, +0.19] | +0.007 [-0.16, +0.16] | +0.090 [+0.03, +0.15] |
| Same text, supervised vs zero-shot: R1-text − R2 (speed on) | +0.134 [+0.08, +0.20] | -0.004 [-0.24, +0.13] | +0.166 [+0.07, +0.26] | -0.014 [-0.26, +0.13] | +0.134 [+0.08, +0.20] |
| R2 (speed on) − R0 (oracle cue text vs video) | +0.454 [+0.35, +0.60] | +0.369 [+0.18, +0.52] | +0.560 [+0.39, +0.73] | +0.375 [+0.20, +0.54] | +0.455 [+0.35, +0.61] |
| R2 (speed off) − pilot C2 | +0.391 [+0.30, +0.54] | +0.340 [+0.15, +0.50] | +0.460 [+0.29, +0.63] | +0.334 [+0.12, +0.50] | +0.393 [+0.30, +0.54] |

## C4: cue-flip sensitivity

Δs = s(cue stated present) − s(cue stated absent), same track, everything else in the text unchanged; mean over the 239 val tracks with a clip-cluster CI. Control: s at one level − s at another (both sentences edited together, D18). Data direction from train: crossing-rate difference, GBT partial dependence (the direction D18 says to use), standardised LR coefficient (descriptive only).

| Cue | VLM Δs, speed on | VLM Δs, speed off | train crossing-rate diff | GBT PD | LR coef | sign agrees (GBT / data / LR) |
|---|---|---|---|---|---|---|
| walking | +0.345 [+0.33, +0.35] | +0.750 [+0.73, +0.76] | +0.282 | +0.296 | +0.46 | yes / yes / yes |
| looking | +0.735 [+0.72, +0.75] | +1.195 [+1.15, +1.24] | -0.034 | -0.015 | -0.03 | NO / NO / NO |
| intersection | +0.195 [+0.18, +0.21] | +0.132 [+0.11, +0.16] | +0.249 | +0.131 | +0.28 | yes / yes / yes |
| control_1_minus_0 | +0.666 [+0.65, +0.69] | +0.790 [+0.75, +0.83] | +0.703 | +0.540 | +0.28 | yes / yes / yes |
| control_2_minus_0 | +0.701 [+0.68, +0.72] | +0.935 [+0.90, +0.97] | +0.236 | +0.206 | +0.27 | yes / yes / yes |
| control_2_minus_1 | +0.035 [+0.03, +0.04] | +0.145 [+0.13, +0.15] | -0.467 | -0.333 | -0.01 | NO / NO / NO |

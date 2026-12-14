# Stage C report: prediction from oracle cue text (Qwen2.5-VL-7B, PIE val)

*Code: `src/prompts.py` (template, D21), `src/sor_score.py` (Kaggle scorer, D14), `src/r1_text.py` (D22), `src/stageC.py`. Numbers: `stageC_results_qwen.json`. AUC with clip-cluster 95% CI (2,000 resamples); track-bootstrap and DeLong CIs in the JSON. R2 = mean of both answer orders.*

## Pipeline checks

- Passes: 5736 / 8136; NaN: 0; Yes/No probability mass median 0.932; top tokens {'No': 7603, 'Yes': 408, 'Traffic': 108, 'Stop': 17}.
- **Determinism with fp32 final norm + lm_head (D14):** max |Δs| = 0.00e+00 over 10 rescored passes + 1 pass repeated 10× (criterion < 1e-3: **PASS**).
- R2 score spread: SD(s) 0.662 (speed on), 0.574 (off); yes-rate 0.0% / 0.0%; mean |order effect| 0.614 / 0.286; distinct track scores 162 / 16 (the oracle text takes at most 2·2·2·3 = 24 cue patterns, plus speed).

## fp32 output layer (D14) and score resolution

- **fp32 head in every pass:** YES. logits dtype by answer order x speed: NY|sp0: {'torch.float32': 1434}; NY|sp1: {'torch.float32': 1434}; YN|sp0: {'torch.float32': 1434}; YN|sp1: {'torch.float32': 1434}. By variant: control_to_0: {'torch.float32': 624}; control_to_1: {'torch.float32': 936}; control_to_2: {'torch.float32': 352}; flip_intersection: {'torch.float32': 956}; flip_looking: {'torch.float32': 956}; flip_walking: {'torch.float32': 956}; oracle: {'torch.float32': 956}.
- Share of pass scores on the fp16 1/64 grid: 0.2% (the pilot's fp16 head: 100%).

| Track scores (R2, oracle, mean of orders) | n | n − distinct values | tracks sharing a score | distinct prompts | tracks tied with a *different* prompt |
|---|---|---|---|---|---|
| R2, speed on | 239 | 77 | 118 | 162 | 0 |
| R2, speed off | 239 | 223 | 238 | 16 | 0 |
| Pilot C1 (fp16 head, video) | 239 | 144 | 191 | — | — |

Identical prompts give identical scores at any precision, so ties among tracks with the same cue text (and speed) are expected; the head-resolution test is the last column.

## AUC on val

| Predictor | all | H | E | H30 (sens.) | all excl. flagged |
|---|---|---|---|---|---|
| R2 oracle-cue VLM prediction, speed on | 0.767 [0.70, 0.83] | 0.738 [0.54, 0.85] | 0.789 [0.73, 0.85] | 0.728 [0.51, 0.85] | 0.766 [0.70, 0.82] |
| R2 oracle-cue VLM prediction, speed off | 0.734 [0.58, 0.82] | 0.768 [0.60, 0.87] | 0.664 [0.47, 0.84] | 0.734 [0.54, 0.85] | 0.733 [0.58, 0.82] |
| R1-cues supervised oracle-cue reference | 0.804 [0.68, 0.86] | 0.749 [0.57, 0.90] | 0.813 [0.67, 0.91] | 0.747 [0.58, 0.90] | 0.804 [0.68, 0.86] |
| R1-full (cues + geometry) | 0.937 [0.91, 0.96] | 0.685 [0.49, 0.79] | 0.996 [0.99, 1.00] | 0.691 [0.50, 0.80] | 0.937 [0.91, 0.96] |
| R1-text, speed on | 0.886 [0.82, 0.93] | 0.740 [0.54, 0.83] | 0.928 [0.87, 0.98] | 0.732 [0.52, 0.83] | 0.886 [0.82, 0.93] |
| R1-text, speed off | 0.814 [0.75, 0.86] | 0.761 [0.61, 0.93] | 0.824 [0.68, 0.91] | 0.757 [0.61, 0.93] | 0.814 [0.75, 0.86] |
| R0 end-to-end (pilot C1, video + speed) | 0.628 [0.45, 0.74] | 0.543 [0.34, 0.68] | 0.641 [0.36, 0.85] | 0.572 [0.38, 0.71] | 0.627 [0.45, 0.74] |
| pilot C2 (video, no speed) | 0.593 [0.43, 0.72] | 0.543 [0.36, 0.69] | 0.583 [0.32, 0.79] | 0.569 [0.39, 0.73] | 0.591 [0.43, 0.72] |

**Gaps (paired, same tracks; clip-cluster CI):**

| Gap | all | H | E | H30 | all excl. flagged |
|---|---|---|---|---|---|
| Oracle-to-VLM gap, cues only: R1-cues − R2 (speed off) | +0.070 [-0.04, +0.19] | -0.019 [-0.17, +0.19] | +0.149 [+0.05, +0.25] | +0.013 [-0.13, +0.24] | +0.071 [-0.03, +0.19] |
| Oracle-to-VLM gap, with context: R1-full − R2 (speed on) | +0.170 [+0.12, +0.24] | -0.053 [-0.22, +0.11] | +0.208 [+0.15, +0.27] | -0.037 [-0.20, +0.15] | +0.171 [+0.12, +0.24] |
| Same text, supervised vs zero-shot: R1-text − R2 (speed off) | +0.080 [-0.02, +0.23] | -0.007 [-0.12, +0.23] | +0.159 [+0.05, +0.29] | +0.023 [-0.11, +0.28] | +0.080 [-0.02, +0.23] |
| Same text, supervised vs zero-shot: R1-text − R2 (speed on) | +0.119 [+0.05, +0.19] | +0.002 [-0.17, +0.12] | +0.139 [+0.07, +0.21] | +0.003 [-0.18, +0.16] | +0.121 [+0.05, +0.19] |
| R2 (speed on) − R0 (oracle cue text vs video) | +0.139 [-0.02, +0.35] | +0.196 [-0.06, +0.44] | +0.148 [-0.08, +0.43] | +0.156 [-0.15, +0.43] | +0.139 [-0.02, +0.35] |
| R2 (speed off) − pilot C2 | +0.141 [-0.10, +0.34] | +0.225 [-0.02, +0.42] | +0.082 [-0.24, +0.43] | +0.165 [-0.17, +0.41] | +0.142 [-0.10, +0.34] |

## C4: cue-flip sensitivity

Δs = s(cue stated present) − s(cue stated absent), same track, everything else in the text unchanged; mean over the 239 val tracks with a clip-cluster CI. Control: s at one level − s at another (both sentences edited together, D18). Data direction from train: crossing-rate difference, GBT partial dependence (the direction D18 says to use), standardised LR coefficient (descriptive only).

| Cue | VLM Δs, speed on | VLM Δs, speed off | train crossing-rate diff | GBT PD | LR coef | sign agrees (GBT / data / LR) |
|---|---|---|---|---|---|---|
| walking | +0.848 [+0.80, +0.89] | +1.093 [+1.05, +1.13] | +0.282 | +0.296 | +0.46 | yes / yes / yes |
| looking | +1.125 [+1.00, +1.23] | +0.507 [+0.38, +0.61] | -0.034 | -0.015 | -0.03 | NO / NO / NO |
| intersection | -0.034 [-0.09, +0.03] | +0.009 [-0.06, +0.08] | +0.249 | +0.131 | +0.28 | NO / NO / NO |
| control_1_minus_0 | +0.383 [+0.35, +0.43] | +0.409 [+0.37, +0.46] | +0.703 | +0.540 | +0.28 | yes / yes / yes |
| control_2_minus_0 | +0.102 [+0.05, +0.17] | -0.088 [-0.14, -0.02] | +0.236 | +0.206 | +0.27 | yes / yes / yes |
| control_2_minus_1 | -0.281 [-0.30, -0.25] | -0.497 [-0.52, -0.47] | -0.467 | -0.333 | -0.01 | yes / yes / yes |

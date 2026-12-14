# Stage C report: prediction from oracle cue text (InternVL3-8B, PIE val)

*Code: `src/prompts.py` (template, D21), `src/sor_score.py` (Kaggle scorer, D14), `src/r1_text.py` (D22), `src/stageC.py`. Numbers: `stageC_results_qwen.json`. AUC with clip-cluster 95% CI (2,000 resamples); track-bootstrap and DeLong CIs in the JSON. R2 = mean of both answer orders.*

## Pipeline checks

- Passes: 5736 / 6692; NaN: 0; Yes/No probability mass median 0.991; top tokens {'No': 5050, 'Yes': 1642}.
- **Determinism with fp32 final norm + lm_head (D14):** max |Δs| = 0.00e+00 over 10 rescored passes + 1 pass repeated 10× (criterion < 1e-3: **PASS**).
- R2 score spread: SD(s) 1.040 (speed on), 0.874 (off); yes-rate 16.7% / 0.0%; mean |order effect| 0.513 / 0.297; distinct track scores 162 / 16 (the oracle text takes at most 2·2·2·3 = 24 cue patterns, plus speed).

## fp32 output layer (D14) and score resolution

- **fp32 head in every pass:** YES. logits dtype by answer order x speed: NY|sp0: {'torch.float32': 1434}; NY|sp1: {'torch.float32': 1434}; YN|sp0: {'torch.float32': 1434}; YN|sp1: {'torch.float32': 1434}. By variant: control_to_0: {'torch.float32': 624}; control_to_1: {'torch.float32': 936}; control_to_2: {'torch.float32': 352}; flip_intersection: {'torch.float32': 956}; flip_looking: {'torch.float32': 956}; flip_walking: {'torch.float32': 956}; oracle: {'torch.float32': 956}.
- Share of pass scores on the fp16 1/64 grid: 0.0% (the pilot's fp16 head: 100%).

| Track scores (R2, oracle, mean of orders) | n | n − distinct values | tracks sharing a score | distinct prompts | tracks tied with a *different* prompt |
|---|---|---|---|---|---|
| R2, speed on | 239 | 77 | 118 | 162 | 0 |
| R2, speed off | 239 | 223 | 238 | 16 | 0 |
| Pilot C1 (fp16 head, video) | 239 | 144 | 191 | — | — |

Identical prompts give identical scores at any precision, so ties among tracks with the same cue text (and speed) are expected; the head-resolution test is the last column.

## AUC on val

| Predictor | all | H | E | H30 (sens.) | all excl. flagged |
|---|---|---|---|---|---|
| R2 oracle-cue VLM prediction, speed on | 0.767 [0.72, 0.82] | 0.758 [0.61, 0.90] | 0.808 [0.71, 0.88] | 0.760 [0.61, 0.90] | 0.766 [0.72, 0.82] |
| R2 oracle-cue VLM prediction, speed off | 0.682 [0.62, 0.74] | 0.742 [0.59, 0.90] | 0.647 [0.55, 0.71] | 0.729 [0.57, 0.89] | 0.681 [0.62, 0.74] |
| R1-cues supervised oracle-cue reference | 0.804 [0.68, 0.86] | 0.749 [0.57, 0.90] | 0.813 [0.67, 0.91] | 0.747 [0.58, 0.90] | 0.804 [0.68, 0.86] |
| R1-full (cues + geometry) | 0.937 [0.91, 0.96] | 0.685 [0.49, 0.79] | 0.996 [0.99, 1.00] | 0.691 [0.50, 0.80] | 0.937 [0.91, 0.96] |
| R1-text, speed on | 0.886 [0.82, 0.93] | 0.740 [0.54, 0.83] | 0.928 [0.87, 0.98] | 0.732 [0.52, 0.83] | 0.886 [0.82, 0.93] |
| R1-text, speed off | 0.814 [0.75, 0.86] | 0.761 [0.61, 0.93] | 0.824 [0.68, 0.91] | 0.757 [0.61, 0.93] | 0.814 [0.75, 0.86] |
| R0 end-to-end (pilot C1, video + speed) | 0.452 [0.26, 0.58] | 0.533 [0.34, 0.68] | 0.339 [0.16, 0.50] | 0.532 [0.35, 0.68] | 0.452 [0.26, 0.58] |
| pilot C2 (video, no speed) | 0.423 [0.25, 0.55] | 0.496 [0.33, 0.66] | 0.324 [0.14, 0.50] | 0.508 [0.33, 0.67] | 0.423 [0.25, 0.55] |

**Gaps (paired, same tracks; clip-cluster CI):**

| Gap | all | H | E | H30 | all excl. flagged |
|---|---|---|---|---|---|
| Oracle-to-VLM gap, cues only: R1-cues − R2 (speed off) | +0.122 [+0.02, +0.19] | +0.006 [-0.14, +0.12] | +0.166 [+0.08, +0.24] | +0.018 [-0.13, +0.14] | +0.123 [+0.02, +0.19] |
| Oracle-to-VLM gap, with context: R1-full − R2 (speed on) | +0.170 [+0.11, +0.22] | -0.073 [-0.31, +0.10] | +0.188 [+0.12, +0.28] | -0.069 [-0.30, +0.10] | +0.170 [+0.11, +0.22] |
| Same text, supervised vs zero-shot: R1-text − R2 (speed off) | +0.132 [+0.08, +0.19] | +0.018 [-0.12, +0.15] | +0.177 [+0.09, +0.24] | +0.028 [-0.12, +0.17] | +0.132 [+0.08, +0.19] |
| Same text, supervised vs zero-shot: R1-text − R2 (speed on) | +0.119 [+0.05, +0.18] | -0.018 [-0.23, +0.11] | +0.119 [+0.04, +0.21] | -0.028 [-0.25, +0.11] | +0.120 [+0.05, +0.18] |
| R2 (speed on) − R0 (oracle cue text vs video) | +0.315 [+0.16, +0.54] | +0.226 [-0.04, +0.50] | +0.469 [+0.30, +0.68] | +0.228 [-0.03, +0.50] | +0.315 [+0.16, +0.54] |
| R2 (speed off) − pilot C2 | +0.259 [+0.10, +0.47] | +0.247 [-0.01, +0.52] | +0.323 [+0.14, +0.51] | +0.221 [-0.06, +0.51] | +0.258 [+0.10, +0.47] |

## C4: cue-flip sensitivity

Δs = s(cue stated present) − s(cue stated absent), same track, everything else in the text unchanged; mean over the 239 val tracks with a clip-cluster CI. Control: s at one level − s at another (both sentences edited together, D18). Data direction from train: crossing-rate difference, GBT partial dependence (the direction D18 says to use), standardised LR coefficient (descriptive only).

| Cue | VLM Δs, speed on | VLM Δs, speed off | train crossing-rate diff | GBT PD | LR coef | sign agrees (GBT / data / LR) |
|---|---|---|---|---|---|---|
| walking | +0.531 [+0.49, +0.56] | +0.684 [+0.64, +0.72] | +0.282 | +0.296 | +0.46 | yes / yes / yes |
| looking | +1.801 [+1.69, +1.89] | +1.395 [+1.27, +1.53] | -0.034 | -0.015 | -0.03 | NO / NO / NO |
| intersection | +0.240 [+0.21, +0.27] | +0.221 [+0.16, +0.28] | +0.249 | +0.131 | +0.28 | yes / yes / yes |
| control_1_minus_0 | +1.063 [+1.04, +1.09] | +1.212 [+1.15, +1.26] | +0.703 | +0.540 | +0.28 | yes / yes / yes |
| control_2_minus_0 | +1.096 [+1.07, +1.13] | +0.947 [+0.86, +1.02] | +0.236 | +0.206 | +0.27 | yes / yes / yes |
| control_2_minus_1 | +0.033 [+0.02, +0.04] | -0.265 [-0.29, -0.24] | -0.467 | -0.333 | -0.01 | NO / NO / NO |

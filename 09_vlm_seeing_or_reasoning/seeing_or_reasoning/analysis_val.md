# Frozen analysis, PIE val (Qwen2.5-VL-3B)

239 tracks, 53 crossing, 11 clips. AUC with clip-cluster 95% CI (2,000 resamples). U30 = outcome-free geometry-uncertain subset (primary hard subset); H/E/H30 = retrospective, error-conditioned.

## Primary and supporting estimands

| Estimand | all | U30 | U70 |
|---|---|---|---|
| **P1 (primary)**: R2 − R4, speed on | +0.244 [+0.17, +0.33] | +0.198 [+0.03, +0.35] | +0.262 [+0.15, +0.39] |
| **S1 (supporting)**: R1-cues − R3 | +0.306 [+0.19, +0.41] | +0.455 [+0.16, +0.62] | +0.262 [+0.16, +0.37] |
| R2 − R4, speed off | +0.219 [+0.13, +0.29] | +0.143 [-0.16, +0.29] | +0.241 [+0.14, +0.33] |
| Oracle-to-VLM gap: R1-cues − R2 (speed off) | +0.076 [-0.04, +0.19] | +0.128 [+0.02, +0.31] | +0.071 [-0.10, +0.20] |
| Cue-mediated gain: R4 − R0 | -0.082 [-0.22, +0.06] | +0.196 [+0.09, +0.28] | -0.162 [-0.33, +0.05] |
| R2 − R0 | +0.162 [-0.04, +0.37] | +0.394 [+0.18, +0.53] | +0.099 [-0.15, +0.39] |
| Incremental AUC over G: oracle cues (R1-full − G) | +0.027 [+0.01, +0.04] | +0.239 [+0.06, +0.32] | +0.018 [-0.00, +0.04] |
| … perceived cues (R3-full − G) | -0.022 [-0.05, +0.00] | -0.057 [-0.16, +0.08] | +0.007 [-0.02, +0.03] |
| … VLM score R2 (G + R2 combiner − G) | +0.029 [+0.00, +0.05] | +0.291 [+0.14, +0.36] | +0.018 [-0.01, +0.05] |
| … VLM score R4 | +0.004 [-0.00, +0.01] | +0.064 [+0.02, +0.14] | +0.001 [-0.01, +0.01] |
| … VLM score R0 | +0.001 [-0.01, +0.00] | +0.008 [-0.06, +0.05] | +0.002 [-0.00, +0.01] |
| R3 − R0 | -0.101 [-0.20, +0.05] | -0.118 [-0.24, +0.02] | -0.082 [-0.19, +0.09] |

## AUC by condition

| Condition | all | U30 | U70 | H (retro) | E (retro) |
|---|---|---|---|---|---|
| R0 end-to-end (C1, video + speed) | 0.599 [0.41, 0.72] | 0.469 [0.35, 0.66] | 0.631 [0.39, 0.77] | 0.482 [0.26, 0.65] | 0.660 [0.39, 0.83] |
| C2 (video, no speed) | 0.526 [0.35, 0.63] | 0.525 [0.37, 0.72] | 0.523 [0.30, 0.65] | 0.550 [0.28, 0.78] | 0.498 [0.29, 0.66] |
| R1 supervised oracle-cue reference | 0.804 [0.68, 0.86] | 0.806 [0.63, 0.90] | 0.811 [0.63, 0.90] | 0.749 [0.57, 0.90] | 0.813 [0.67, 0.91] |
| R1-full (cues + geometry) | 0.937 [0.91, 0.96] | 0.733 [0.54, 0.87] | 0.962 [0.92, 1.00] | 0.685 [0.49, 0.79] | 0.996 [0.99, 1.00] |
| R1-GBT cues | 0.816 [0.75, 0.85] | 0.780 [0.60, 0.91] | 0.835 [0.72, 0.89] | 0.780 [0.63, 0.94] | 0.810 [0.67, 0.91] |
| R1-text speed off | 0.814 [0.75, 0.86] | 0.770 [0.63, 0.87] | 0.836 [0.73, 0.89] | 0.761 [0.61, 0.93] | 0.824 [0.68, 0.91] |
| R1-text speed on | 0.886 [0.82, 0.93] | 0.591 [0.25, 0.79] | 0.955 [0.92, 0.99] | 0.740 [0.54, 0.83] | 0.928 [0.87, 0.98] |
| R2 oracle-cue VLM, speed on | 0.761 [0.65, 0.82] | 0.863 [0.72, 0.95] | 0.730 [0.56, 0.83] | 0.789 [0.64, 0.92] | 0.694 [0.55, 0.85] |
| R2 speed off | 0.728 [0.59, 0.81] | 0.678 [0.38, 0.81] | 0.740 [0.58, 0.83] | 0.797 [0.62, 0.89] | 0.653 [0.48, 0.80] |
| R3 perceived-cue supervised | 0.498 [0.37, 0.59] | 0.351 [0.26, 0.56] | 0.549 [0.39, 0.63] | 0.445 [0.27, 0.64] | 0.503 [0.36, 0.60] |
| R3-full | 0.889 [0.85, 0.93] | 0.437 [0.32, 0.63] | 0.952 [0.92, 0.98] | 0.469 [0.29, 0.57] | 0.992 [0.98, 1.00] |
| R4 cue-mediated VLM, speed on | 0.517 [0.42, 0.57] | 0.665 [0.54, 0.80] | 0.469 [0.34, 0.54] | 0.529 [0.40, 0.68] | 0.466 [0.37, 0.55] |
| R4 speed off | 0.509 [0.42, 0.56] | 0.535 [0.45, 0.65] | 0.499 [0.38, 0.56] | 0.505 [0.37, 0.60] | 0.464 [0.33, 0.57] |
| G geometry | 0.910 [0.89, 0.94] | 0.494 [0.38, 0.67] | 0.944 [0.90, 0.99] | 0.503 [0.32, 0.64] | 1.000 [1.00, 1.00] |

## Per-cue perception AUC (frozen best view)

| Cue | view | all | U30 | small | mid | large | yes-rate | prevalence |
|---|---|---|---|---|---|---|---|---|
| walking | person | 0.803 [0.74, 0.87] | 0.867 [0.77, 0.94] | 0.782 [0.70, 0.89] | 0.860 [0.74, 0.95] | 0.799 [0.72, 0.91] | 69% | 32% |
| looking | person | 0.703 [0.60, 0.79] | 0.624 [0.43, 0.73] | 0.700 [0.57, 0.86] | 0.783 [0.70, 0.86] | 0.646 [0.54, 0.77] | 4% | 18% |
| crosswalk | full | 0.801 [0.70, 0.89] | 0.685 [0.56, 0.84] | 0.921 [0.81, 0.98] | 0.711 [0.57, 0.85] | 0.813 [0.71, 0.93] | 62% | 64% |
| signal | scene | 0.847 [0.78, 0.90] | 0.753 [0.59, 0.87] | 0.858 [0.77, 0.94] | 0.834 [0.74, 0.92] | 0.820 [0.68, 0.95] | 41% | 63% |
| intersection | full | 0.850 [0.77, 0.91] | 0.761 [0.64, 0.89] | 0.811 [0.62, 0.96] | 0.804 [0.70, 0.89] | 0.924 [0.82, 0.98] | 91% | 68% |

## Explanatory (prespecified, descriptive)

| Cue | Brier | Brier (prevalence only) | ECE | yes-rate | prevalence |
|---|---|---|---|---|---|
| walking | 0.240 | 0.217 | 0.279 | 69% | 32% |
| looking | 0.171 | 0.150 | 0.185 | 4% | 18% |
| crosswalk | 0.186 | 0.229 | 0.133 | 62% | 64% |
| signal | 0.209 | 0.233 | 0.221 | 41% | 63% |
| intersection | 0.171 | 0.217 | 0.194 | 91% | 68% |

Perceived control: accuracy 0.61; confusion (rows true, columns perceived) {0: {0: 51, 1: 25, 2: 7}, 1: {0: 2, 1: 3, 2: 0}, 2: {0: 18, 1: 42, 2: 91}}.

- Interaction (U30 − U70) for P1_R2_minus_R4_sp1: -0.063 [-0.31, +0.14]
- Interaction (U30 − U70) for oracle_to_VLM_gap_R1_minus_R2_sp0: +0.057 [-0.10, +0.29]
- Interaction (U30 − U70) for S1_R1_minus_R3: +0.193 [-0.09, +0.36]
- Leave-one-clip-out range of P1_R2_minus_R4_sp1: +0.223 to +0.265
- Leave-one-clip-out range of S1_R1_minus_R3: +0.259 to +0.327
- P1 by apparent-scale tercile: tercile0: +0.348 [+0.11, +0.49]; tercile1: +0.277 [+0.02, +0.50]; tercile2: +0.155 [+0.03, +0.28]

**Cue-flip (Δs, speed on / off) vs train data direction (GBT PD):**

| Cue | Δs speed on | Δs speed off | data | sign agrees (on / off) |
|---|---|---|---|---|
| walking | +0.429 [+0.42, +0.44] | +0.792 [+0.78, +0.80] | +0.296 | yes / yes |
| looking | +0.105 [+0.10, +0.11] | +0.321 [+0.30, +0.34] | -0.015 | NO / NO |
| intersection | +0.004 [-0.00, +0.02] | -0.130 [-0.14, -0.11] | +0.131 | yes / NO |
| control_1_minus_0 | +0.275 [+0.27, +0.28] | +0.358 [+0.35, +0.36] | +0.540 | yes / yes |
| control_2_minus_0 | +0.284 [+0.27, +0.30] | +0.305 [+0.29, +0.32] | +0.206 | yes / yes |
| control_2_minus_1 | +0.009 [+0.00, +0.02] | -0.053 [-0.07, -0.04] | -0.333 | NO / yes |

**Reproducibility (D24 policy):** δ = 7.07e-03; worst-case P1 change 0.0069 vs P1 CI lower bound +0.171 → robust; perceived scores within δ of 0: {'walking': 0, 'looking': 0, 'crosswalk': 1, 'signal': 2, 'intersection': 3}.

**Swap ablation (diagnostic):** all_perceived 0.498; all_oracle 0.804; perceived_but_oracle_walking 0.648; oracle_but_perceived_walking 0.717; perceived_but_oracle_looking 0.500; oracle_but_perceived_looking 0.811; perceived_but_oracle_intersection 0.542; oracle_but_perceived_intersection 0.798; perceived_but_oracle_control 0.697; oracle_but_perceived_control 0.669

## Outcome (frozen rules)

Row(s): **A**. perception loss: P1 clip-CI lower > 0; prediction loss: R1-cues − R2 (speed off) clip-CI lower > 0; A = perception only; B = prediction only; C = both; D = neither and R4 − R0 lower > 0; F = AUC(R1-cues) < 0.60; G = C1, R2, R4 all with clip-CI lower ≤ 0.5; E needs a second VLM.

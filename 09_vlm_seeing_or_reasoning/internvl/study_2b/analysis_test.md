# Frozen analysis, PIE test (Qwen2.5-VL-3B)

694 tracks, 197 crossing, 19 clips. AUC with clip-cluster 95% CI (2,000 resamples). U30 = outcome-free geometry-uncertain subset (primary hard subset); H/E/H30 = retrospective, error-conditioned.

## Primary and supporting estimands

| Estimand | all | U30 | U70 |
|---|---|---|---|
| **P1 (primary)**: R2 − R4, speed on | +0.162 [+0.10, +0.24] | +0.182 [+0.10, +0.26] | +0.146 [+0.07, +0.23] |
| **S1 (supporting)**: R1-cues − R3 | +0.163 [+0.12, +0.20] | +0.203 [+0.09, +0.33] | +0.158 [+0.11, +0.21] |
| R2 − R4, speed off | +0.127 [+0.04, +0.21] | +0.148 [+0.04, +0.26] | +0.109 [+0.00, +0.21] |
| Oracle-to-VLM gap: R1-cues − R2 (speed off) | +0.105 [+0.04, +0.17] | +0.148 [+0.08, +0.21] | +0.112 [+0.03, +0.18] |
| Cue-mediated gain: R4 − R0 | +0.202 [+0.14, +0.27] | +0.117 [-0.02, +0.23] | +0.228 [+0.16, +0.30] |
| R2 − R0 | +0.365 [+0.27, +0.45] | +0.299 [+0.15, +0.43] | +0.375 [+0.28, +0.46] |
| Incremental AUC over G: oracle cues (R1-full − G) | +0.021 [+0.01, +0.03] | +0.110 [+0.06, +0.19] | +0.014 [+0.00, +0.02] |
| … perceived cues (R3-full − G) | +0.002 [-0.01, +0.01] | -0.006 [-0.08, +0.07] | +0.003 [-0.01, +0.01] |
| … VLM score R2 (G + R2 combiner − G) | +0.008 [-0.00, +0.02] | +0.029 [-0.00, +0.08] | +0.011 [+0.00, +0.02] |
| … VLM score R4 | +0.001 [-0.00, +0.00] | +0.003 [-0.02, +0.02] | +0.002 [-0.00, +0.01] |
| … VLM score R0 | -0.001 [-0.00, +0.00] | -0.001 [-0.02, +0.01] | -0.003 [-0.01, +0.00] |
| R3 − R0 | +0.245 [+0.18, +0.30] | +0.182 [+0.07, +0.29] | +0.265 [+0.19, +0.33] |

## AUC by condition

| Condition | all | U30 | U70 | H (retro) | E (retro) |
|---|---|---|---|---|---|
| R0 end-to-end (C1, video + speed) | 0.369 [0.30, 0.44] | 0.449 [0.37, 0.57] | 0.355 [0.28, 0.44] | 0.562 [0.46, 0.65] | 0.263 [0.18, 0.35] |
| C2 (video, no speed) | 0.409 [0.34, 0.47] | 0.505 [0.41, 0.63] | 0.389 [0.31, 0.47] | 0.578 [0.48, 0.66] | 0.316 [0.24, 0.40] |
| R1 supervised oracle-cue reference | 0.777 [0.72, 0.83] | 0.834 [0.75, 0.92] | 0.778 [0.70, 0.84] | 0.742 [0.66, 0.82] | 0.781 [0.68, 0.87] |
| R1-full (cues + geometry) | 0.952 [0.92, 0.97] | 0.892 [0.82, 0.96] | 0.964 [0.93, 0.98] | 0.673 [0.54, 0.80] | 0.998 [1.00, 1.00] |
| R1-GBT cues | 0.754 [0.69, 0.82] | 0.791 [0.73, 0.89] | 0.758 [0.67, 0.83] | 0.712 [0.61, 0.81] | 0.767 [0.66, 0.86] |
| R1-text speed off | 0.760 [0.70, 0.81] | 0.807 [0.75, 0.89] | 0.760 [0.68, 0.82] | 0.717 [0.61, 0.81] | 0.777 [0.68, 0.86] |
| R1-text speed on | 0.895 [0.84, 0.93] | 0.860 [0.78, 0.93] | 0.907 [0.85, 0.94] | 0.669 [0.51, 0.79] | 0.967 [0.94, 0.98] |
| R2 oracle-cue VLM, speed on | 0.734 [0.68, 0.78] | 0.748 [0.65, 0.84] | 0.730 [0.66, 0.78] | 0.644 [0.54, 0.74] | 0.761 [0.69, 0.81] |
| R2 speed off | 0.672 [0.62, 0.72] | 0.687 [0.59, 0.80] | 0.666 [0.60, 0.71] | 0.637 [0.55, 0.73] | 0.682 [0.61, 0.74] |
| R3 perceived-cue supervised | 0.614 [0.54, 0.68] | 0.632 [0.53, 0.76] | 0.620 [0.52, 0.71] | 0.616 [0.50, 0.72] | 0.623 [0.51, 0.73] |
| R3-full | 0.932 [0.90, 0.96] | 0.776 [0.67, 0.87] | 0.953 [0.92, 0.98] | 0.573 [0.44, 0.71] | 0.998 [1.00, 1.00] |
| R4 cue-mediated VLM, speed on | 0.572 [0.49, 0.64] | 0.566 [0.49, 0.67] | 0.584 [0.50, 0.66] | 0.521 [0.42, 0.63] | 0.598 [0.50, 0.68] |
| R4 speed off | 0.544 [0.47, 0.62] | 0.538 [0.46, 0.63] | 0.557 [0.47, 0.64] | 0.537 [0.43, 0.64] | 0.561 [0.46, 0.66] |
| G geometry | 0.931 [0.90, 0.96] | 0.782 [0.69, 0.85] | 0.950 [0.92, 0.97] | 0.541 [0.42, 0.68] | 1.000 [1.00, 1.00] |

## Per-cue perception AUC (frozen best view)

| Cue | view | all | U30 | small | mid | large | yes-rate | prevalence |
|---|---|---|---|---|---|---|---|---|
| walking | person | 0.803 [0.76, 0.84] | 0.802 [0.72, 0.88] | 0.707 [0.63, 0.78] | 0.809 [0.73, 0.87] | 0.854 [0.81, 0.90] | 66% | 31% |
| looking | person | 0.704 [0.65, 0.75] | 0.706 [0.57, 0.82] | 0.662 [0.55, 0.77] | 0.676 [0.58, 0.77] | 0.740 [0.69, 0.79] | 0% | 26% |
| crosswalk | full | 0.885 [0.83, 0.94] | 0.919 [0.88, 0.96] | 0.777 [0.61, 0.91] | 0.892 [0.83, 0.95] | 0.950 [0.93, 0.97] | 34% | 76% |
| signal | full | 0.909 [0.87, 0.95] | 0.963 [0.92, 0.99] | 0.816 [0.66, 0.94] | 0.901 [0.84, 0.97] | 0.960 [0.93, 0.98] | 76% | 75% |
| intersection | full | 0.928 [0.86, 0.98] | 0.951 [0.91, 0.99] | 0.698 [0.52, 0.90] | 0.951 [0.89, 0.99] | 0.991 [0.98, 1.00] | 84% | 75% |

## Explanatory (prespecified, descriptive)

| Cue | Brier | Brier (prevalence only) | ECE | yes-rate | prevalence |
|---|---|---|---|---|---|
| walking | 0.317 | 0.215 | 0.332 | 66% | 31% |
| looking | 0.224 | 0.190 | 0.216 | 0% | 26% |
| crosswalk | 0.292 | 0.185 | 0.397 | 34% | 76% |
| signal | 0.087 | 0.188 | 0.095 | 76% | 75% |
| intersection | 0.090 | 0.187 | 0.089 | 84% | 75% |

Perceived control: accuracy 0.90; confusion (rows true, columns perceived) {0: {0: 133, 1: 0, 2: 35}, 1: {0: 5, 1: 1, 2: 0}, 2: {0: 23, 1: 5, 2: 492}}.

- Interaction (U30 − U70) for P1_R2_minus_R4_sp1: +0.036 [-0.07, +0.15]
- Interaction (U30 − U70) for oracle_to_VLM_gap_R1_minus_R2_sp0: +0.036 [-0.05, +0.13]
- Interaction (U30 − U70) for S1_R1_minus_R3: +0.044 [-0.08, +0.18]
- Leave-one-clip-out range of P1_R2_minus_R4_sp1: +0.127 to +0.174
- Leave-one-clip-out range of S1_R1_minus_R3: +0.153 to +0.173
- P1 by apparent-scale tercile: tercile0: +0.272 [+0.14, +0.43]; tercile1: +0.142 [+0.04, +0.24]; tercile2: +0.091 [+0.02, +0.16]

**Cue-flip (Δs, speed on / off) vs train data direction (GBT PD):**

| Cue | Δs speed on | Δs speed off | data | sign agrees (on / off) |
|---|---|---|---|---|
| walking | +0.330 [+0.32, +0.34] | +0.768 [+0.76, +0.78] | +0.296 | yes / yes |
| looking | +0.739 [+0.73, +0.75] | +1.230 [+1.20, +1.26] | -0.015 | NO / NO |
| intersection | +0.224 [+0.21, +0.24] | +0.174 [+0.15, +0.19] | +0.131 | yes / yes |
| control_1_minus_0 | +0.683 [+0.67, +0.69] | +0.818 [+0.80, +0.84] | +0.540 | yes / yes |
| control_2_minus_0 | +0.719 [+0.71, +0.73] | +0.961 [+0.94, +0.98] | +0.206 | yes / yes |
| control_2_minus_1 | +0.036 [+0.03, +0.04] | +0.143 [+0.14, +0.15] | -0.333 | NO / NO |

**Reproducibility (D24 policy):** δ = 0.00e+00; worst-case P1 change 0.0000 vs P1 CI lower bound +0.096 → robust; perceived scores within δ of 0: {'walking': 0, 'looking': 0, 'crosswalk': 0, 'signal': 0, 'intersection': 0}.

**Swap ablation (diagnostic):** all_perceived 0.614; all_oracle 0.777; perceived_but_oracle_walking 0.788; oracle_but_perceived_walking 0.659; perceived_but_oracle_looking 0.615; oracle_but_perceived_looking 0.789; perceived_but_oracle_intersection 0.637; oracle_but_perceived_intersection 0.785; perceived_but_oracle_control 0.635; oracle_but_perceived_control 0.772

## Outcome (frozen rules)

Row(s): **C**. perception loss: P1 clip-CI lower > 0; prediction loss: R1-cues − R2 (speed off) clip-CI lower > 0; A = perception only; B = prediction only; C = both; D = neither and R4 − R0 lower > 0; F = AUC(R1-cues) < 0.60; G = C1, R2, R4 all with clip-CI lower ≤ 0.5; E needs a second VLM.

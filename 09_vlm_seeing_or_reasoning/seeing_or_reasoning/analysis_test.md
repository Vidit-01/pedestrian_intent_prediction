# Frozen analysis, PIE test (Qwen2.5-VL-3B)

694 tracks, 197 crossing, 19 clips. AUC with clip-cluster 95% CI (2,000 resamples). U30 = outcome-free geometry-uncertain subset (primary hard subset); H/E/H30 = retrospective, error-conditioned.

## Primary and supporting estimands

| Estimand | all | U30 | U70 |
|---|---|---|---|
| **P1 (primary)**: R2 − R4, speed on | +0.103 [+0.03, +0.18] | +0.065 [-0.06, +0.21] | +0.119 [+0.05, +0.19] |
| **S1 (supporting)**: R1-cues − R3 | +0.163 [+0.07, +0.25] | +0.201 [+0.05, +0.36] | +0.160 [+0.06, +0.25] |
| R2 − R4, speed off | +0.109 [+0.01, +0.21] | +0.062 [-0.08, +0.22] | +0.113 [+0.02, +0.21] |
| Oracle-to-VLM gap: R1-cues − R2 (speed off) | +0.083 [+0.02, +0.15] | +0.102 [+0.04, +0.17] | +0.100 [+0.03, +0.17] |
| Cue-mediated gain: R4 − R0 | -0.181 [-0.27, -0.06] | -0.031 [-0.21, +0.13] | -0.224 [-0.32, -0.10] |
| R2 − R0 | -0.078 [-0.17, +0.05] | +0.034 [-0.16, +0.27] | -0.105 [-0.20, +0.01] |
| Incremental AUC over G: oracle cues (R1-full − G) | +0.021 [+0.01, +0.03] | +0.110 [+0.06, +0.19] | +0.014 [+0.00, +0.02] |
| … perceived cues (R3-full − G) | -0.005 [-0.02, +0.01] | -0.024 [-0.11, +0.05] | -0.002 [-0.01, +0.01] |
| … VLM score R2 (G + R2 combiner − G) | +0.014 [+0.00, +0.03] | +0.038 [-0.04, +0.14] | +0.014 [+0.00, +0.02] |
| … VLM score R4 | +0.005 [+0.00, +0.01] | +0.024 [+0.00, +0.05] | +0.005 [-0.00, +0.01] |
| … VLM score R0 | -0.003 [-0.00, -0.00] | -0.018 [-0.05, +0.00] | -0.003 [-0.01, +0.00] |
| R3 − R0 | -0.143 [-0.25, -0.01] | -0.062 [-0.24, +0.07] | -0.164 [-0.28, -0.01] |

## AUC by condition

| Condition | all | U30 | U70 | H (retro) | E (retro) |
|---|---|---|---|---|---|
| R0 end-to-end (C1, video + speed) | 0.757 [0.66, 0.82] | 0.696 [0.55, 0.87] | 0.782 [0.67, 0.84] | 0.601 [0.48, 0.73] | 0.805 [0.67, 0.88] |
| C2 (video, no speed) | 0.602 [0.52, 0.69] | 0.583 [0.45, 0.79] | 0.608 [0.50, 0.70] | 0.565 [0.45, 0.70] | 0.603 [0.44, 0.75] |
| R1 supervised oracle-cue reference | 0.777 [0.72, 0.83] | 0.834 [0.75, 0.92] | 0.778 [0.70, 0.84] | 0.742 [0.66, 0.82] | 0.781 [0.68, 0.87] |
| R1-full (cues + geometry) | 0.952 [0.92, 0.97] | 0.892 [0.82, 0.96] | 0.964 [0.93, 0.98] | 0.673 [0.54, 0.80] | 0.998 [1.00, 1.00] |
| R1-GBT cues | 0.754 [0.69, 0.82] | 0.791 [0.73, 0.89] | 0.758 [0.67, 0.83] | 0.712 [0.61, 0.81] | 0.767 [0.66, 0.86] |
| R1-text speed off | 0.760 [0.70, 0.81] | 0.807 [0.75, 0.89] | 0.760 [0.68, 0.82] | 0.717 [0.61, 0.81] | 0.777 [0.68, 0.86] |
| R1-text speed on | 0.895 [0.84, 0.93] | 0.860 [0.78, 0.93] | 0.907 [0.85, 0.94] | 0.669 [0.51, 0.79] | 0.967 [0.94, 0.98] |
| R2 oracle-cue VLM, speed on | 0.680 [0.60, 0.77] | 0.730 [0.59, 0.89] | 0.677 [0.58, 0.77] | 0.673 [0.57, 0.78] | 0.656 [0.51, 0.80] |
| R2 speed off | 0.694 [0.63, 0.76] | 0.733 [0.60, 0.87] | 0.678 [0.61, 0.75] | 0.713 [0.61, 0.82] | 0.671 [0.57, 0.78] |
| R3 perceived-cue supervised | 0.614 [0.54, 0.69] | 0.633 [0.54, 0.72] | 0.618 [0.53, 0.71] | 0.658 [0.56, 0.74] | 0.585 [0.51, 0.67] |
| R3-full | 0.926 [0.89, 0.95] | 0.758 [0.65, 0.84] | 0.948 [0.92, 0.97] | 0.604 [0.47, 0.72] | 0.993 [0.99, 1.00] |
| R4 cue-mediated VLM, speed on | 0.577 [0.50, 0.65] | 0.665 [0.59, 0.74] | 0.558 [0.47, 0.64] | 0.651 [0.59, 0.72] | 0.523 [0.40, 0.64] |
| R4 speed off | 0.585 [0.52, 0.66] | 0.671 [0.60, 0.73] | 0.565 [0.49, 0.64] | 0.680 [0.60, 0.75] | 0.533 [0.44, 0.62] |
| G geometry | 0.931 [0.90, 0.96] | 0.782 [0.69, 0.85] | 0.950 [0.92, 0.97] | 0.541 [0.42, 0.68] | 1.000 [1.00, 1.00] |

## Per-cue perception AUC (frozen best view)

| Cue | view | all | U30 | small | mid | large | yes-rate | prevalence |
|---|---|---|---|---|---|---|---|---|
| walking | person | 0.771 [0.72, 0.82] | 0.795 [0.73, 0.87] | 0.684 [0.60, 0.76] | 0.780 [0.67, 0.87] | 0.827 [0.78, 0.87] | 67% | 31% |
| looking | person | 0.660 [0.60, 0.71] | 0.606 [0.50, 0.70] | 0.561 [0.46, 0.66] | 0.671 [0.61, 0.73] | 0.685 [0.62, 0.74] | 4% | 26% |
| crosswalk | full | 0.882 [0.82, 0.93] | 0.926 [0.90, 0.95] | 0.752 [0.55, 0.90] | 0.841 [0.76, 0.93] | 0.946 [0.92, 0.98] | 79% | 76% |
| signal | scene | 0.841 [0.80, 0.89] | 0.797 [0.69, 0.87] | 0.731 [0.60, 0.86] | 0.850 [0.77, 0.93] | 0.874 [0.83, 0.91] | 50% | 75% |
| intersection | full | 0.835 [0.77, 0.89] | 0.764 [0.69, 0.82] | 0.647 [0.46, 0.86] | 0.807 [0.73, 0.87] | 0.913 [0.88, 0.95] | 95% | 75% |

## Explanatory (prespecified, descriptive)

| Cue | Brier | Brier (prevalence only) | ECE | yes-rate | prevalence |
|---|---|---|---|---|---|
| walking | 0.248 | 0.215 | 0.273 | 67% | 31% |
| looking | 0.196 | 0.190 | 0.126 | 4% | 26% |
| crosswalk | 0.146 | 0.185 | 0.186 | 79% | 76% |
| signal | 0.222 | 0.188 | 0.276 | 50% | 75% |
| intersection | 0.151 | 0.187 | 0.148 | 95% | 75% |

Perceived control: accuracy 0.62; confusion (rows true, columns perceived) {0: {0: 96, 1: 49, 2: 23}, 1: {0: 1, 1: 5, 2: 0}, 2: {0: 19, 1: 174, 2: 327}}.

- Interaction (U30 − U70) for P1_R2_minus_R4_sp1: -0.053 [-0.16, +0.07]
- Interaction (U30 − U70) for oracle_to_VLM_gap_R1_minus_R2_sp0: +0.001 [-0.07, +0.08]
- Interaction (U30 − U70) for S1_R1_minus_R3: +0.041 [-0.12, +0.23]
- Leave-one-clip-out range of P1_R2_minus_R4_sp1: +0.079 to +0.130
- Leave-one-clip-out range of S1_R1_minus_R3: +0.127 to +0.179
- P1 by apparent-scale tercile: tercile0: +0.173 [+0.01, +0.31]; tercile1: +0.105 [+0.00, +0.21]; tercile2: +0.047 [-0.04, +0.14]

**Cue-flip (Δs, speed on / off) vs train data direction (GBT PD):**

| Cue | Δs speed on | Δs speed off | data | sign agrees (on / off) |
|---|---|---|---|---|
| walking | +0.429 [+0.42, +0.44] | +0.777 [+0.77, +0.78] | +0.296 | yes / yes |
| looking | +0.117 [+0.11, +0.13] | +0.326 [+0.32, +0.33] | -0.015 | NO / NO |
| intersection | -0.010 [-0.02, +0.00] | -0.149 [-0.16, -0.14] | +0.131 | NO / NO |
| control_1_minus_0 | +0.279 [+0.27, +0.28] | +0.352 [+0.35, +0.35] | +0.540 | yes / yes |
| control_2_minus_0 | +0.286 [+0.28, +0.30] | +0.294 [+0.29, +0.30] | +0.206 | yes / yes |
| control_2_minus_1 | +0.007 [+0.00, +0.01] | -0.058 [-0.07, -0.05] | -0.333 | NO / yes |

**Reproducibility (D24 policy):** δ = 2.81e-02; worst-case P1 change 0.0180 vs P1 CI lower bound +0.028 → robust; perceived scores within δ of 0: {'walking': 11, 'looking': 11, 'crosswalk': 14, 'signal': 35, 'intersection': 10}.

**Swap ablation (diagnostic):** all_perceived 0.614; all_oracle 0.777; perceived_but_oracle_walking 0.727; oracle_but_perceived_walking 0.686; perceived_but_oracle_looking 0.617; oracle_but_perceived_looking 0.781; perceived_but_oracle_intersection 0.627; oracle_but_perceived_intersection 0.780; perceived_but_oracle_control 0.684; oracle_but_perceived_control 0.708

## Outcome (frozen rules)

Row(s): **C**. perception loss: P1 clip-CI lower > 0; prediction loss: R1-cues − R2 (speed off) clip-CI lower > 0; A = perception only; B = prediction only; C = both; D = neither and R4 − R0 lower > 0; F = AUC(R1-cues) < 0.60; G = C1, R2, R4 all with clip-CI lower ≤ 0.5; E needs a second VLM.

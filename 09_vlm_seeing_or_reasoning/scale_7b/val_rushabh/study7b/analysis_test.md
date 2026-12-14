# Frozen analysis, PIE test (Qwen2.5-VL-3B)

694 tracks, 197 crossing, 19 clips. AUC with clip-cluster 95% CI (2,000 resamples). U30 = outcome-free geometry-uncertain subset (primary hard subset); H/E/H30 = retrospective, error-conditioned.

## Primary and supporting estimands

| Estimand | all | U30 | U70 |
|---|---|---|---|
| **P1 (primary)**: R2 − R4, speed on | +0.041 [-0.03, +0.10] | +0.062 [-0.08, +0.22] | +0.037 [-0.04, +0.11] |
| **S1 (supporting)**: R1-cues − R3 | +0.091 [+0.03, +0.15] | +0.108 [-0.07, +0.32] | +0.101 [+0.04, +0.16] |
| R2 − R4, speed off | +0.113 [+0.04, +0.18] | +0.154 [-0.04, +0.33] | +0.102 [+0.02, +0.18] |
| Oracle-to-VLM gap: R1-cues − R2 (speed off) | +0.071 [+0.00, +0.14] | +0.094 [+0.03, +0.17] | +0.084 [+0.02, +0.15] |
| Cue-mediated gain: R4 − R0 | -0.035 [-0.09, +0.03] | -0.004 [-0.08, +0.07] | -0.067 [-0.13, +0.01] |
| R2 − R0 | +0.006 [-0.08, +0.11] | +0.058 [-0.13, +0.26] | -0.030 [-0.12, +0.07] |
| Incremental AUC over G: oracle cues (R1-full − G) | +0.021 [+0.01, +0.03] | +0.110 [+0.06, +0.19] | +0.014 [+0.00, +0.02] |
| … perceived cues (R3-full − G) | +0.008 [-0.00, +0.02] | +0.067 [-0.01, +0.13] | +0.005 [-0.00, +0.01] |
| … VLM score R2 (G + R2 combiner − G) | +0.012 [+0.00, +0.02] | +0.046 [+0.01, +0.10] | +0.009 [-0.00, +0.02] |
| … VLM score R4 | +0.005 [+0.00, +0.01] | +0.043 [+0.01, +0.09] | +0.003 [-0.00, +0.01] |
| … VLM score R0 | +0.002 [-0.00, +0.00] | +0.013 [-0.01, +0.04] | +0.002 [+0.00, +0.00] |
| R3 − R0 | -0.090 [-0.15, -0.03] | -0.011 [-0.08, +0.06] | -0.123 [-0.19, -0.05] |

## AUC by condition

| Condition | all | U30 | U70 | H (retro) | E (retro) |
|---|---|---|---|---|---|
| R0 end-to-end (C1, video + speed) | 0.777 [0.68, 0.85] | 0.737 [0.55, 0.90] | 0.800 [0.71, 0.86] | 0.633 [0.49, 0.75] | 0.817 [0.72, 0.89] |
| C2 (video, no speed) | 0.708 [0.62, 0.78] | 0.685 [0.54, 0.85] | 0.725 [0.64, 0.80] | 0.598 [0.47, 0.72] | 0.731 [0.63, 0.82] |
| R1 supervised oracle-cue reference | 0.777 [0.72, 0.83] | 0.834 [0.75, 0.92] | 0.778 [0.70, 0.84] | 0.742 [0.66, 0.82] | 0.781 [0.68, 0.87] |
| R1-full (cues + geometry) | 0.952 [0.92, 0.97] | 0.892 [0.82, 0.96] | 0.964 [0.93, 0.98] | 0.673 [0.54, 0.80] | 0.998 [1.00, 1.00] |
| R1-GBT cues | 0.754 [0.69, 0.82] | 0.791 [0.73, 0.89] | 0.758 [0.67, 0.83] | 0.712 [0.61, 0.81] | 0.767 [0.66, 0.86] |
| R1-text speed off | 0.760 [0.70, 0.81] | 0.807 [0.75, 0.89] | 0.760 [0.68, 0.82] | 0.717 [0.61, 0.81] | 0.777 [0.68, 0.86] |
| R1-text speed on | 0.895 [0.84, 0.93] | 0.860 [0.78, 0.93] | 0.907 [0.85, 0.94] | 0.669 [0.51, 0.79] | 0.967 [0.94, 0.98] |
| R2 oracle-cue VLM, speed on | 0.782 [0.73, 0.83] | 0.795 [0.71, 0.88] | 0.770 [0.70, 0.82] | 0.695 [0.60, 0.78] | 0.808 [0.73, 0.87] |
| R2 speed off | 0.706 [0.64, 0.78] | 0.741 [0.59, 0.89] | 0.694 [0.62, 0.77] | 0.729 [0.63, 0.84] | 0.682 [0.57, 0.80] |
| R3 perceived-cue supervised | 0.686 [0.60, 0.77] | 0.726 [0.58, 0.85] | 0.677 [0.58, 0.76] | 0.707 [0.59, 0.80] | 0.674 [0.57, 0.77] |
| R3-full | 0.939 [0.90, 0.96] | 0.849 [0.76, 0.92] | 0.955 [0.93, 0.98] | 0.614 [0.49, 0.74] | 0.998 [0.99, 1.00] |
| R4 cue-mediated VLM, speed on | 0.742 [0.69, 0.79] | 0.733 [0.60, 0.88] | 0.733 [0.67, 0.79] | 0.668 [0.57, 0.76] | 0.777 [0.72, 0.83] |
| R4 speed off | 0.593 [0.55, 0.64] | 0.586 [0.47, 0.79] | 0.592 [0.53, 0.65] | 0.587 [0.48, 0.70] | 0.597 [0.53, 0.67] |
| G geometry | 0.931 [0.90, 0.96] | 0.782 [0.69, 0.85] | 0.950 [0.92, 0.97] | 0.541 [0.42, 0.68] | 1.000 [1.00, 1.00] |

## Per-cue perception AUC (frozen best view)

| Cue | view | all | U30 | small | mid | large | yes-rate | prevalence |
|---|---|---|---|---|---|---|---|---|
| walking | person | 0.800 [0.77, 0.83] | 0.776 [0.70, 0.87] | 0.696 [0.60, 0.77] | 0.827 [0.74, 0.90] | 0.853 [0.82, 0.89] | 38% | 31% |
| looking | person | 0.635 [0.59, 0.68] | 0.610 [0.55, 0.67] | 0.601 [0.51, 0.69] | 0.609 [0.53, 0.69] | 0.655 [0.57, 0.73] | 1% | 26% |
| crosswalk | full | 0.907 [0.86, 0.95] | 0.940 [0.90, 0.98] | 0.814 [0.66, 0.93] | 0.882 [0.83, 0.95] | 0.952 [0.91, 0.99] | 3% | 76% |
| signal | full | 0.934 [0.89, 0.97] | 0.974 [0.94, 0.99] | 0.853 [0.71, 0.97] | 0.883 [0.83, 0.96] | 0.980 [0.96, 0.99] | 9% | 75% |
| intersection | full | 0.911 [0.86, 0.95] | 0.888 [0.82, 0.95] | 0.742 [0.60, 0.91] | 0.912 [0.85, 0.96] | 0.961 [0.93, 0.98] | 69% | 75% |

## Explanatory (prespecified, descriptive)

| Cue | Brier | Brier (prevalence only) | ECE | yes-rate | prevalence |
|---|---|---|---|---|---|
| walking | 0.179 | 0.215 | 0.149 | 38% | 31% |
| looking | 0.183 | 0.190 | 0.044 | 1% | 26% |
| crosswalk | 0.494 | 0.185 | 0.589 | 3% | 76% |
| signal | 0.316 | 0.188 | 0.447 | 9% | 75% |
| intersection | 0.116 | 0.187 | 0.138 | 69% | 75% |

Perceived control: accuracy 0.33; confusion (rows true, columns perceived) {0: {0: 167, 1: 0, 2: 1}, 1: {0: 5, 1: 1, 2: 0}, 2: {0: 446, 1: 15, 2: 59}}.

- Interaction (U30 − U70) for P1_R2_minus_R4_sp1: +0.025 [-0.14, +0.20]
- Interaction (U30 − U70) for oracle_to_VLM_gap_R1_minus_R2_sp0: +0.010 [-0.07, +0.09]
- Interaction (U30 − U70) for S1_R1_minus_R3: +0.007 [-0.16, +0.21]
- Leave-one-clip-out range of P1_R2_minus_R4_sp1: +0.027 to +0.059
- Leave-one-clip-out range of S1_R1_minus_R3: +0.077 to +0.108
- P1 by apparent-scale tercile: tercile0: +0.177 [+0.03, +0.30]; tercile1: +0.036 [-0.04, +0.11]; tercile2: -0.032 [-0.11, +0.05]

**Cue-flip (Δs, speed on / off) vs train data direction (GBT PD):**

| Cue | Δs speed on | Δs speed off | data | sign agrees (on / off) |
|---|---|---|---|---|
| walking | +0.847 [+0.81, +0.88] | +1.072 [+1.04, +1.10] | +0.296 | yes / yes |
| looking | +1.151 [+1.11, +1.19] | +0.510 [+0.46, +0.55] | -0.015 | NO / NO |
| intersection | -0.095 [-0.13, -0.05] | -0.069 [-0.11, -0.01] | +0.131 | NO / NO |
| control_1_minus_0 | +0.360 [+0.34, +0.38] | +0.396 [+0.37, +0.43] | +0.540 | yes / yes |
| control_2_minus_0 | +0.089 [+0.05, +0.13] | -0.125 [-0.16, -0.08] | +0.206 | yes / NO |
| control_2_minus_1 | -0.271 [-0.29, -0.25] | -0.522 [-0.53, -0.51] | -0.333 | yes / yes |

**Reproducibility (D24 policy):** δ = 0.00e+00; worst-case P1 change 0.0000 vs P1 CI lower bound -0.025 → FRAGILE; perceived scores within δ of 0: {'walking': 0, 'looking': 0, 'crosswalk': 0, 'signal': 0, 'intersection': 0}.

**Swap ablation (diagnostic):** all_perceived 0.686; all_oracle 0.777; perceived_but_oracle_walking 0.793; oracle_but_perceived_walking 0.680; perceived_but_oracle_looking 0.688; oracle_but_perceived_looking 0.768; perceived_but_oracle_intersection 0.701; oracle_but_perceived_intersection 0.810; perceived_but_oracle_control 0.702; oracle_but_perceived_control 0.777

## Outcome (frozen rules)

Row(s): **B**. perception loss: P1 clip-CI lower > 0; prediction loss: R1-cues − R2 (speed off) clip-CI lower > 0; A = perception only; B = prediction only; C = both; D = neither and R4 − R0 lower > 0; F = AUC(R1-cues) < 0.60; G = C1, R2, R4 all with clip-CI lower ≤ 0.5; E needs a second VLM.

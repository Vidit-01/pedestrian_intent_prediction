# Frozen analysis, PIE test (Qwen2.5-VL-3B)

694 tracks, 197 crossing, 19 clips. AUC with clip-cluster 95% CI (2,000 resamples). U30 = outcome-free geometry-uncertain subset (primary hard subset); H/E/H30 = retrospective, error-conditioned.

## Primary and supporting estimands

| Estimand | all | U30 | U70 |
|---|---|---|---|
| **P1 (primary)**: R2 − R4, speed on | -0.007 [-0.06, +0.05] | +0.001 [-0.10, +0.09] | -0.016 [-0.09, +0.06] |
| **S1 (supporting)**: R1-cues − R3 | +0.168 [+0.13, +0.20] | +0.192 [+0.08, +0.30] | +0.170 [+0.11, +0.22] |
| R2 − R4, speed off | +0.051 [-0.04, +0.13] | +0.042 [-0.08, +0.15] | +0.044 [-0.08, +0.16] |
| Oracle-to-VLM gap: R1-cues − R2 (speed off) | +0.158 [+0.08, +0.24] | +0.170 [+0.10, +0.25] | +0.179 [+0.07, +0.28] |
| Cue-mediated gain: R4 − R0 | +0.292 [+0.22, +0.35] | +0.271 [+0.02, +0.43] | +0.286 [+0.19, +0.35] |
| R2 − R0 | +0.285 [+0.19, +0.36] | +0.273 [+0.03, +0.42] | +0.270 [+0.15, +0.36] |
| Incremental AUC over G: oracle cues (R1-full − G) | +0.021 [+0.01, +0.03] | +0.110 [+0.06, +0.19] | +0.014 [+0.00, +0.02] |
| … perceived cues (R3-full − G) | +0.009 [+0.00, +0.02] | +0.036 [-0.02, +0.10] | +0.008 [-0.00, +0.02] |
| … VLM score R2 (G + R2 combiner − G) | +0.006 [+0.00, +0.01] | +0.024 [-0.00, +0.05] | +0.008 [+0.00, +0.02] |
| … VLM score R4 | +0.004 [+0.00, +0.01] | +0.026 [+0.01, +0.05] | +0.004 [+0.00, +0.01] |
| … VLM score R0 | +0.002 [-0.00, +0.00] | -0.015 [-0.04, +0.04] | +0.004 [-0.00, +0.01] |
| R3 − R0 | +0.126 [+0.05, +0.19] | +0.158 [-0.03, +0.28] | +0.115 [+0.02, +0.21] |

## AUC by condition

| Condition | all | U30 | U70 | H (retro) | E (retro) |
|---|---|---|---|---|---|
| R0 end-to-end (C1, video + speed) | 0.483 [0.43, 0.55] | 0.485 [0.37, 0.70] | 0.494 [0.42, 0.58] | 0.556 [0.47, 0.66] | 0.426 [0.35, 0.53] |
| C2 (video, no speed) | 0.519 [0.45, 0.59] | 0.547 [0.45, 0.74] | 0.517 [0.43, 0.61] | 0.575 [0.48, 0.68] | 0.469 [0.34, 0.60] |
| R1 supervised oracle-cue reference | 0.777 [0.72, 0.83] | 0.834 [0.75, 0.92] | 0.778 [0.70, 0.84] | 0.742 [0.66, 0.82] | 0.781 [0.68, 0.87] |
| R1-full (cues + geometry) | 0.952 [0.92, 0.97] | 0.892 [0.82, 0.96] | 0.964 [0.93, 0.98] | 0.673 [0.54, 0.80] | 0.998 [1.00, 1.00] |
| R1-GBT cues | 0.754 [0.69, 0.82] | 0.791 [0.73, 0.89] | 0.758 [0.67, 0.83] | 0.712 [0.61, 0.81] | 0.767 [0.66, 0.86] |
| R1-text speed off | 0.760 [0.70, 0.81] | 0.807 [0.75, 0.89] | 0.760 [0.68, 0.82] | 0.717 [0.61, 0.81] | 0.777 [0.68, 0.86] |
| R1-text speed on | 0.895 [0.84, 0.93] | 0.860 [0.78, 0.93] | 0.907 [0.85, 0.94] | 0.669 [0.51, 0.79] | 0.967 [0.94, 0.98] |
| R2 oracle-cue VLM, speed on | 0.768 [0.71, 0.81] | 0.758 [0.67, 0.85] | 0.764 [0.70, 0.81] | 0.639 [0.53, 0.73] | 0.817 [0.75, 0.86] |
| R2 speed off | 0.619 [0.57, 0.67] | 0.665 [0.56, 0.79] | 0.599 [0.54, 0.66] | 0.633 [0.55, 0.72] | 0.610 [0.54, 0.66] |
| R3 perceived-cue supervised | 0.609 [0.54, 0.68] | 0.643 [0.54, 0.79] | 0.609 [0.50, 0.71] | 0.646 [0.56, 0.73] | 0.593 [0.48, 0.70] |
| R3-full | 0.940 [0.91, 0.96] | 0.818 [0.74, 0.89] | 0.958 [0.93, 0.98] | 0.603 [0.48, 0.73] | 0.998 [1.00, 1.00] |
| R4 cue-mediated VLM, speed on | 0.775 [0.70, 0.83] | 0.756 [0.64, 0.87] | 0.780 [0.70, 0.84] | 0.644 [0.49, 0.78] | 0.854 [0.78, 0.90] |
| R4 speed off | 0.568 [0.51, 0.63] | 0.622 [0.55, 0.73] | 0.555 [0.47, 0.64] | 0.610 [0.52, 0.70] | 0.566 [0.47, 0.65] |
| G geometry | 0.931 [0.90, 0.96] | 0.782 [0.69, 0.85] | 0.950 [0.92, 0.97] | 0.541 [0.42, 0.68] | 1.000 [1.00, 1.00] |

## Per-cue perception AUC (frozen best view)

| Cue | view | all | U30 | small | mid | large | yes-rate | prevalence |
|---|---|---|---|---|---|---|---|---|
| walking | person | 0.829 [0.79, 0.86] | 0.833 [0.77, 0.89] | 0.744 [0.68, 0.83] | 0.840 [0.77, 0.89] | 0.884 [0.86, 0.92] | 54% | 31% |
| looking | person | 0.650 [0.60, 0.69] | 0.607 [0.46, 0.72] | 0.641 [0.53, 0.74] | 0.591 [0.49, 0.69] | 0.692 [0.64, 0.74] | 4% | 26% |
| crosswalk | full | 0.944 [0.90, 0.97] | 0.968 [0.95, 0.99] | 0.890 [0.79, 0.96] | 0.922 [0.87, 0.97] | 0.977 [0.96, 0.99] | 68% | 76% |
| signal | full | 0.943 [0.90, 0.98] | 0.985 [0.96, 1.00] | 0.868 [0.74, 0.97] | 0.920 [0.87, 0.97] | 0.988 [0.97, 1.00] | 73% | 75% |
| intersection | full | 0.950 [0.91, 0.98] | 0.946 [0.89, 1.00] | 0.800 [0.67, 0.93] | 0.968 [0.94, 0.99] | 0.988 [0.96, 1.00] | 88% | 75% |

## Explanatory (prespecified, descriptive)

| Cue | Brier | Brier (prevalence only) | ECE | yes-rate | prevalence |
|---|---|---|---|---|---|
| walking | 0.222 | 0.215 | 0.227 | 54% | 31% |
| looking | 0.182 | 0.190 | 0.064 | 4% | 26% |
| crosswalk | 0.097 | 0.185 | 0.116 | 68% | 76% |
| signal | 0.090 | 0.188 | 0.174 | 73% | 75% |
| intersection | 0.101 | 0.187 | 0.117 | 88% | 75% |

Perceived control: accuracy 0.91; confusion (rows true, columns perceived) {0: {0: 143, 1: 6, 2: 19}, 1: {0: 3, 1: 2, 2: 1}, 2: {0: 24, 1: 9, 2: 487}}.

- Interaction (U30 − U70) for P1_R2_minus_R4_sp1: +0.017 [-0.11, +0.14]
- Interaction (U30 − U70) for oracle_to_VLM_gap_R1_minus_R2_sp0: -0.010 [-0.12, +0.12]
- Interaction (U30 − U70) for S1_R1_minus_R3: +0.022 [-0.12, +0.17]
- Leave-one-clip-out range of P1_R2_minus_R4_sp1: -0.025 to +0.009
- Leave-one-clip-out range of S1_R1_minus_R3: +0.161 to +0.175
- P1 by apparent-scale tercile: tercile0: +0.052 [-0.04, +0.15]; tercile1: -0.007 [-0.13, +0.13]; tercile2: -0.034 [-0.09, +0.03]

**Cue-flip (Δs, speed on / off) vs train data direction (GBT PD):**

| Cue | Δs speed on | Δs speed off | data | sign agrees (on / off) |
|---|---|---|---|---|
| walking | +0.530 [+0.49, +0.57] | +0.668 [+0.63, +0.70] | +0.296 | yes / yes |
| looking | +1.771 [+1.71, +1.84] | +1.266 [+1.18, +1.37] | -0.015 | NO / NO |
| intersection | +0.245 [+0.23, +0.26] | +0.150 [+0.12, +0.19] | +0.131 | yes / yes |
| control_1_minus_0 | +1.075 [+1.05, +1.10] | +1.141 [+1.11, +1.17] | +0.540 | yes / yes |
| control_2_minus_0 | +1.104 [+1.06, +1.15] | +0.834 [+0.79, +0.88] | +0.206 | yes / yes |
| control_2_minus_1 | +0.029 [+0.01, +0.05] | -0.306 [-0.32, -0.29] | -0.333 | NO / yes |

**Reproducibility (D24 policy):** δ = 0.00e+00; worst-case P1 change 0.0000 vs P1 CI lower bound -0.062 → FRAGILE; perceived scores within δ of 0: {'walking': 0, 'looking': 0, 'crosswalk': 0, 'signal': 0, 'intersection': 0}.

**Swap ablation (diagnostic):** all_perceived 0.609; all_oracle 0.777; perceived_but_oracle_walking 0.777; oracle_but_perceived_walking 0.673; perceived_but_oracle_looking 0.608; oracle_but_perceived_looking 0.802; perceived_but_oracle_intersection 0.634; oracle_but_perceived_intersection 0.781; perceived_but_oracle_control 0.655; oracle_but_perceived_control 0.758

## Outcome (frozen rules)

Row(s): **B**. perception loss: P1 clip-CI lower > 0; prediction loss: R1-cues − R2 (speed off) clip-CI lower > 0; A = perception only; B = prediction only; C = both; D = neither and R4 − R0 lower > 0; F = AUC(R1-cues) < 0.60; G = C1, R2, R4 all with clip-CI lower ≤ 0.5; E needs a second VLM.

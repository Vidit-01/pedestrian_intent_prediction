# Phase 2a calibration, cross-fitted train replication

Checks: {"n": 843, "crossers": 227, "clips": 23, "missing_perception": 0, "missing_R2": 0, "missing_R4_a": 0, "missing_R4_b": 0, "missing_R4_c": 0}

## AUC

| Predictor | AUC (pooled) | 95% clip CI | mean within-fold AUC |
|---|---|---|---|
| R2 | 0.727 | [+0.67, +0.78] | 0.726 |
| R2_sp0 | 0.721 | [+0.68, +0.77] | 0.720 |
| R4_a | 0.584 | [+0.53, +0.63] | 0.581 |
| R4_b | 0.597 | [+0.54, +0.64] | 0.596 |
| R4_c | 0.547 | [+0.49, +0.60] | 0.539 |
| R4_a_sp0 | 0.580 | [+0.52, +0.63] | 0.577 |
| R4_b_sp0 | 0.586 | [+0.54, +0.63] | 0.589 |
| R4_c_sp0 | 0.573 | [+0.52, +0.62] | 0.575 |
| R1 | 0.771 | [+0.74, +0.82] | 0.786 |
| R3_a | 0.595 | [+0.52, +0.67] | 0.612 |
| R3_b | 0.634 | [+0.59, +0.68] | 0.634 |
| R3_c | 0.611 | [+0.55, +0.66] | 0.601 |
| R3_learned | 0.622 | [+0.53, +0.70] | 0.638 |
| G | 0.895 | [+0.86, +0.93] | 0.902 |
| R1_full | 0.928 | [+0.90, +0.95] | 0.930 |

## Estimands (Holm over E1–E4)

| Estimand | Estimate | 95% clip CI | p (boot) | p (Holm) |
|---|---|---|---|---|
| E1_P1_a | +0.143 | [+0.09, +0.20] | 0.0000 | 0.0000 |
| E1_P1_b | +0.130 | [+0.08, +0.18] | 0.0000 | 0.0000 |
| E1_P1_c | +0.180 | [+0.13, +0.23] | 0.0000 | 0.0000 |
| E2_closure_b | +0.092 | [-0.20, +0.34] | 0.4750 | 0.4750 |
| E2_closure_c | -0.258 | [-0.75, +0.03] | 0.0810 | 0.1620 |
| E3_S1_a | +0.176 | [+0.10, +0.26] | 0.0000 | 0.0000 |
| E3_S1_b | +0.138 | [+0.10, +0.19] | 0.0000 | 0.0000 |
| E3_S1_c | +0.161 | [+0.10, +0.23] | 0.0000 | 0.0000 |
| E4_gap_d | +0.149 | [+0.06, +0.25] | 0.0000 | 0.0000 |

## Descriptive

| Quantity | Estimate | 95% clip CI |
|---|---|---|
| oracle_to_VLM_gap_R1_minus_R2_sp0 | +0.050 | [-0.00, +0.10] |
| P1_a_speed_off | +0.142 | [+0.08, +0.21] |
| P1_b_speed_off | +0.135 | [+0.08, +0.19] |
| P1_c_speed_off | +0.149 | [+0.10, +0.20] |
| R1_full_minus_G | +0.032 | [+0.01, +0.05] |

## Per-cue calibration

| Cue | prevalence | yes (a) | yes (b) | yes (c) | Brier (c) | Brier sigmoid(s) | Brier prevalence-only |
|---|---|---|---|---|---|---|---|
| walking | 41% | 71% | 37% | 25% | 0.177 | 0.221 | 0.242 |
| looking | 28% | 8% | 26% | 2% | 0.189 | 0.197 | 0.200 |
| crosswalk | 65% | 64% | 65% | 69% | 0.132 | 0.160 | 0.226 |
| signal | 62% | 32% | 57% | 59% | 0.164 | 0.224 | 0.235 |
| intersection | 69% | 90% | 70% | 74% | 0.169 | 0.178 | 0.213 |

Control level distribution: {"a": {"yes_rate": {"0": 0.3274, "1": 0.3523, "2": 0.3203}, "accuracy": 0.5788849347568209}, "b": {"yes_rate": {"0": 0.255, "1": 0.1708, "2": 0.5741}, "accuracy": 0.7046263345195729}, "c": {"yes_rate": {"0": 0.2183, "1": 0.1886, "2": 0.5931}, "accuracy": 0.6868327402135231}, "true": {"0": 0.3416, "1": 0.0356, "2": 0.6228}}

## Interpretation (mechanical): **PERCEPTION-DOMINANT (extracted cue representations are less useful under this protocol)** (closure method: b)
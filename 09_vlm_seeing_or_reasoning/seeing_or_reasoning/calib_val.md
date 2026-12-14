# Phase 2a calibration, cross-fitted val (DRY RUN on val: in-sample calibration, R4 b/c absent)

Checks: {"n": 239, "crossers": 53, "clips": 11, "missing_perception": 0, "missing_R2": 0, "missing_R4_a": 0, "missing_R4_b": 239, "missing_R4_c": 239}

## AUC

| Predictor | AUC (pooled) | 95% clip CI | mean within-fold AUC |
|---|---|---|---|
| R2 | 0.761 | [+0.65, +0.82] | 0.725 |
| R2_sp0 | 0.728 | [+0.59, +0.81] | 0.681 |
| R4_a | 0.517 | [+0.42, +0.57] | 0.493 |
| R4_b | nan | — | nan |
| R4_c | nan | — | nan |
| R4_a_sp0 | 0.509 | [+0.42, +0.56] | 0.489 |
| R4_b_sp0 | nan | — | nan |
| R4_c_sp0 | nan | — | nan |
| R1 | 0.382 | [+0.24, +0.69] | 0.708 |
| R3_a | 0.316 | [+0.18, +0.57] | 0.514 |
| R3_b | 0.345 | [+0.20, +0.63] | 0.546 |
| R3_c | 0.336 | [+0.20, +0.61] | 0.558 |
| R3_learned | 0.316 | [+0.19, +0.54] | 0.520 |
| G | 0.885 | [+0.86, +0.93] | 0.889 |
| R1_full | 0.708 | [+0.59, +0.90] | 0.856 |

## Estimands (Holm over E1–E4)

| Estimand | Estimate | 95% clip CI | p (boot) | p (Holm) |
|---|---|---|---|---|
| E1_P1_a | +0.244 | [+0.17, +0.33] | 0.0000 | 0.0000 |
| E1_P1_b | — | — | — | — |
| E1_P1_c | — | — | — | — |
| E2_closure_b | — | — | — | — |
| E2_closure_c | — | — | — | — |
| E3_S1_a | +0.066 | [+0.04, +0.16] | 0.0000 | 0.0000 |
| E3_S1_b | +0.037 | [+0.02, +0.10] | 0.0030 | 0.0030 |
| E3_S1_c | +0.047 | [+0.02, +0.10] | 0.0010 | 0.0020 |
| E4_gap_d | +0.066 | [+0.03, +0.19] | 0.0000 | 0.0000 |

## Descriptive

| Quantity | Estimate | 95% clip CI |
|---|---|---|
| oracle_to_VLM_gap_R1_minus_R2_sp0 | -0.345 | [-0.54, +0.05] |
| P1_a_speed_off | +0.219 | [+0.13, +0.29] |
| P1_b_speed_off | — | — |
| P1_c_speed_off | — | — |
| R1_full_minus_G | -0.176 | [-0.28, -0.02] |

## Per-cue calibration

| Cue | prevalence | yes (a) | yes (b) | yes (c) | Brier (c) | Brier sigmoid(s) | Brier prevalence-only |
|---|---|---|---|---|---|---|---|
| walking | 32% | 69% | 32% | 21% | 0.153 | 0.240 | 0.217 |
| looking | 18% | 4% | 18% | 2% | 0.137 | 0.171 | 0.150 |
| crosswalk | 64% | 62% | 64% | 70% | 0.167 | 0.186 | 0.229 |
| signal | 63% | 41% | 63% | 67% | 0.147 | 0.209 | 0.233 |
| intersection | 68% | 91% | 68% | 72% | 0.131 | 0.171 | 0.217 |

Control level distribution: {"a": {"yes_rate": {"0": 0.2971, "1": 0.2929, "2": 0.41}, "accuracy": 0.606694560669456}, "b": {"yes_rate": {"0": 0.2092, "1": 0.159, "2": 0.6318}, "accuracy": 0.7112970711297071}, "c": {"yes_rate": {"0": 0.1674, "1": 0.1674, "2": 0.6653}, "accuracy": 0.698744769874477}, "true": {"0": 0.3473, "1": 0.0209, "2": 0.6318}}

## Interpretation (mechanical): **UNCLASSIFIED (no closure estimate)** (closure method: None)
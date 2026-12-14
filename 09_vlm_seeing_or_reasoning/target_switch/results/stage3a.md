# Stage 3a: walking correction through Qwen's reader (PIE test, 694 tracks)

Pre-registered in `prereg_target_switch.md` §2 (commit a4d03e0). Text-only prompts on the frozen R4 template (3-level control). AUC CIs and contrast CIs: 95% clip-cluster bootstrap (2,000, seed 0). p: two-sided bootstrap; Holm within each calibration × speed family of 4.

Checks: 70/70 new passes, NaN 0; R4(a) 0.577 vs frozen 0.577 (scores identical: True); R2 frozen 0.680.

## AUC per variant

| Calibration | Speed | R4 | R4walk | R4walkFP | R4walkFN | R2walkwrong | R2 (frozen) |
|---|---|---|---|---|---|---|---|
| a | on | 0.577 | 0.631 | 0.608 | 0.598 | 0.613 | 0.680 |
| b | on | 0.489 | 0.645 | 0.503 | 0.628 | 0.539 | 0.680 |
| c | on | 0.422 | 0.610 | 0.427 | 0.602 | 0.521 | 0.680 |
| a | off | 0.585 | 0.723 | 0.707 | 0.601 | 0.548 | 0.694 |
| b | off | 0.529 | 0.686 | 0.571 | 0.642 | 0.550 | 0.694 |
| c | off | 0.541 | 0.688 | 0.563 | 0.667 | 0.544 | 0.694 |

## Contrasts (primary family: calibration a, speed on)

| Family | Contrast | Δ AUC | 95% CI | p | p (Holm) |
|---|---|---|---|---|---|
| a/sp1 | R4walk-R4 **(primary)** | +0.055 | [-0.022, +0.144] | 0.191 | 0.382 |
| a/sp1 | R4walkFP-R4 | +0.031 | [-0.031, +0.103] | 0.329 | 0.382 |
| a/sp1 | R4walkFN-R4 | +0.021 | [-0.001, +0.042] | 0.068 | 0.260 |
| a/sp1 | R2-R2walkwrong | +0.067 | [-0.003, +0.146] | 0.065 | 0.260 |
| b/sp1 | R4walk-R4 | +0.156 | [+0.055, +0.270] | 0.000 | 0.000 |
| b/sp1 | R4walkFP-R4 | +0.014 | [-0.007, +0.035] | 0.190 | 0.190 |
| b/sp1 | R4walkFN-R4 | +0.138 | [+0.062, +0.228] | 0.000 | 0.000 |
| b/sp1 | R2-R2walkwrong | +0.141 | [+0.051, +0.248] | 0.000 | 0.000 |
| c/sp1 | R4walk-R4 | +0.188 | [+0.081, +0.308] | 0.000 | 0.000 |
| c/sp1 | R4walkFP-R4 | +0.005 | [-0.017, +0.023] | 0.632 | 0.632 |
| c/sp1 | R4walkFN-R4 | +0.180 | [+0.090, +0.283] | 0.000 | 0.000 |
| c/sp1 | R2-R2walkwrong | +0.159 | [+0.063, +0.270] | 0.000 | 0.000 |
| a/sp0 | R4walk-R4 | +0.138 | [+0.070, +0.212] | 0.000 | 0.000 |
| a/sp0 | R4walkFP-R4 | +0.123 | [+0.065, +0.185] | 0.000 | 0.000 |
| a/sp0 | R4walkFN-R4 | +0.017 | [-0.001, +0.032] | 0.073 | 0.073 |
| a/sp0 | R2-R2walkwrong | +0.146 | [+0.078, +0.216] | 0.000 | 0.000 |
| b/sp0 | R4walk-R4 | +0.157 | [+0.070, +0.245] | 0.000 | 0.000 |
| b/sp0 | R4walkFP-R4 | +0.042 | [+0.020, +0.061] | 0.000 | 0.000 |
| b/sp0 | R4walkFN-R4 | +0.113 | [+0.049, +0.180] | 0.000 | 0.000 |
| b/sp0 | R2-R2walkwrong | +0.143 | [+0.063, +0.232] | 0.000 | 0.000 |
| c/sp0 | R4walk-R4 | +0.147 | [+0.063, +0.231] | 0.000 | 0.000 |
| c/sp0 | R4walkFP-R4 | +0.022 | [+0.006, +0.037] | 0.008 | 0.008 |
| c/sp0 | R4walkFN-R4 | +0.126 | [+0.051, +0.201] | 0.000 | 0.000 |
| c/sp0 | R2-R2walkwrong | +0.149 | [+0.065, +0.241] | 0.000 | 0.000 |

## Share of P1 recovered by correcting walking (descriptive)

| Family | P1 = R2 − R4 | R4walk − R4 | share |
|---|---|---|---|
| a/sp1 | +0.103 | +0.055 | 0.53 |
| b/sp1 | +0.191 | +0.156 | 0.82 |
| c/sp1 | +0.258 | +0.188 | 0.73 |
| a/sp0 | +0.109 | +0.138 | 1.27 |
| b/sp0 | +0.165 | +0.157 | 0.95 |
| c/sp0 | +0.153 | +0.147 | 0.96 |

# Same-scene target switch and walking correction (PIE test, Qwen2.5-VL-3B): results

**Pre-registration.** `prereg_target_switch.md` (commit `a4d03e0`, hashes in `frozen_ts.json`). Deviations: `deviations_ts.md` (TS-01 to TS-09). All inference ran on Kaggle T4; none on the local GPU. A bootstrap p shown as 0.000 means p < 0.0005 (none of 2,000 resamples on the other side).

## Summary

1. **The pair test is not possible on these datasets.**
   - PIE test has 12 same-scene crosser / non-crosser encounters from 4 videos; the gate needs 20 and 5, so it is a **STOP**.
   - JAAD test has 6 encounters from 2 videos.
   - People visible next to a crosser are almost always crossing too: 914 of the 946 pedestrians co-visible over a crosser's whole window.
2. **Pooled vs within-video AUC** (existing scores, descriptive):
   - Pair-weighted, pooled and within-video AUC barely differ for any method (R0-C1 0.757 vs 0.741).
   - With each video weighted equally, R0-C1 falls to 0.651, a gap of +0.107 [+0.02, +0.19]. G loses only 0.011.
   - Co-temporal AUC can't be computed: no S1 crosser and non-crosser windows overlap.
3. **Walking correction (primary: calibration a, speed on).**
   - Giving Qwen the true walking cue instead of its perceived one raises R4 from 0.577 to 0.631: **+0.055 [−0.02, +0.14]**, Holm p 0.38. Not clear on its own.
   - Point estimate: about half of P1 (0.53).
4. **Secondary.** Under calibrations (b) and (c), and in every family with the speed sentence off, the walking correction is large and clear: +0.14 to +0.19, recovering 73–96% of P1 (127% for (a) with speed off).
   - The gain follows the calibration's error type:
     - **(a)** over-calls walking: the false-positive fix carries the gain with speed off (+0.123);
     - **(b) and (c)** under-call it: the false-negative fix carries it (+0.14 and +0.18).
   - Making only walking perceived, with everything else true, costs R2 +0.07 to +0.16 (clear in 5 of 6 families).

## Stage 0

### 0a. Pooled vs within-clip AUC (existing frozen PIE test scores; descriptive)

PIE clip = one video (19 test clips, 5,464 within-clip crosser/non-crosser pairs, all 19 clips have both classes). All pooled AUCs reproduce the reported values to 3 decimals. Gap CIs: clip-cluster bootstrap, 2,000 resamples.

| Method | Pooled | Within-clip (pair-weighted) | Within-clip (clip-equal) | Gap pooled − within (pair-w) | Gap pooled − within (clip-eq) |
|---|---|---|---|---|---|
| R0-C1 | 0.757 | 0.741 | 0.651 | +0.016 [−0.03, +0.07] | +0.107 [+0.02, +0.19] |
| R0-C2 | 0.602 | 0.581 | 0.533 | +0.020 [−0.03, +0.07] | +0.069 [−0.01, +0.17] |
| G | 0.931 | 0.928 | 0.920 | +0.003 [−0.01, +0.02] | +0.011 [−0.02, +0.05] |
| R1 | 0.777 | 0.799 | 0.712 | −0.022 [−0.05, +0.01] | +0.065 [−0.03, +0.17] |
| R2 | 0.680 | 0.712 | 0.639 | −0.032 [−0.08, +0.02] | +0.040 [−0.04, +0.13] |
| R2 (speed off) | 0.694 | 0.715 | 0.704 | −0.021 [−0.06, +0.01] | −0.010 [−0.07, +0.06] |
| R3 | 0.614 | 0.581 | 0.556 | +0.033 [−0.01, +0.09] | +0.058 [−0.02, +0.15] |
| R4(a) | 0.577 | 0.581 | 0.548 | −0.005 [−0.05, +0.04] | +0.028 [−0.05, +0.11] |
| R4(a) (speed off) | 0.585 | 0.573 | 0.544 | +0.012 [−0.03, +0.05] | +0.041 [−0.03, +0.12] |

- Co-temporal AUC (windows overlapping by 8 or more frames) is undefined: 0 such pairs (TS-03).
- R4(b)/(c) have no test scores (TS-01).

### 0b. Pair eligibility

| Cohort | Encounters (A) | Unique B | Pairs | Clips | Encounters per clip (min / median / max) | Largest clip share |
|---|---|---|---|---|---|---|
| **PIE test, primary** | **12** | 4 | 12 | **4** | 1 / 2.5 / 6 | 0.50 (video_0011) |
| PIE test, sensitivity (to A's crossing point) | 12 | 4 | 12 | 4 | same | 0.50 |
| PIE test, irrelevant pool (crossing = −1) | 17 | – | 19 | – | – | – |
| PIE train, primary | 45 | 27 | 69 | 11 | 1 / 3 / 10 | 0.22 |
| PIE val, primary | 2 | 1 | 2 | 1 | – | 1.00 |
| JAAD test, primary | 6 | 3 | 8 | 2 | – | 0.83 |
| JAAD train, primary | 5 | 4 | 6 | 3 | – | 0.60 |
| JAAD val, primary | 0 | 0 | 0 | 0 | – | – |

**Why so few on PIE test.** 197 S1 crossers have 9,112 other annotated pedestrians in their videos.
- 946 of those have a box on all 16 window frames.
- Of the 946, 914 are crossers themselves (people crossing together), 19 are irrelevant and 13 are non-crossers.
- 12 of the 13 stay "not crossing" through t15 + 60.

**PIE test primary, weighted** (each pair has weight 1, since k = 1 for every encounter):
- **Cue disagreement A ≠ B:** walking 0.83, looking 0.33, crosswalk 0, signal 0, intersection 0, control (2- and 3-level) 0.
- **Walking-differs encounter weight:** 10 (< 25), so the walking contrast would be secondary.
- **f_oracle:** 0.167 (2 of 12 pairs have identical R1/R2 inputs). The R1/R2 ceiling 1 − f/2 is 0.917; no flag (f ≤ 0.5).
- **Box height ratio B/A:** median 0.64 (IQR 0.38–0.83). Centre distance: median 147 px (IQR 63–271).
- **B occlusion at t15:** none 9, full 3.
- **Pair-list SHA-256 (primary = sensitivity):** `00bc8172c5fec932e4e30b47332333f46632cba8e6e52d06cd40216996a5e892`.

**QA.** 12 contact sheets in `results/qa_pairs/` (t0, t8, t15, t15+30, t15+60; A red, B blue). B is visible and on the kerb or sidewalk in the sheets checked. In video_0011, B (3_11_718) is about 28 px tall, and 6 crossers from one group share this single B.

### 0c. Cache coverage (exact track and 16-frame match)

| Role | Targets | Exact cached window | Cached methods per target |
|---|---|---|---|
| A | 12 | 12 | 38 (all frozen R0, perception, R2, R4 and flip variants) |
| B | 12 windows (4 pedestrians) | 0 | 0; each B's own S1 window is elsewhere in the video |

### Gate

- **PIE test: STOP** (12 encounters < 20 and 4 clips < 5). The target-switch pair analysis is dropped. 0a and the full-test walking correction (Stage 3a) remain.
- JAAD test would also be STOP on its own (6 encounters, 2 clips).
- PIE val may not be added, and PIE train is outside the evaluation set by the brief.

## Stage 3a

### AUC per variant

| Calibration | Speed | R4 | R4walk | R4walkFP | R4walkFN | R2walkwrong | R2 (frozen) |
|---|---|---|---|---|---|---|---|
| a | on | 0.577 | 0.631 | 0.608 | 0.598 | 0.613 | 0.680 |
| b | on | 0.489 | 0.645 | 0.503 | 0.628 | 0.539 | 0.680 |
| c | on | 0.422 | 0.610 | 0.427 | 0.602 | 0.521 | 0.680 |
| a | off | 0.585 | 0.723 | 0.707 | 0.601 | 0.548 | 0.694 |
| b | off | 0.529 | 0.686 | 0.571 | 0.642 | 0.550 | 0.694 |
| c | off | 0.541 | 0.688 | 0.563 | 0.667 | 0.544 | 0.694 |

### Contrasts (primary family: calibration a, speed on)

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

### Share of P1 recovered by correcting walking (descriptive)

| Family | P1 = R2 − R4 | R4walk − R4 | share |
|---|---|---|---|
| a/sp1 | +0.103 | +0.055 | 0.53 |
| b/sp1 | +0.191 | +0.156 | 0.82 |
| c/sp1 | +0.258 | +0.188 | 0.73 |
| a/sp0 | +0.109 | +0.138 | 1.27 |
| b/sp0 | +0.165 | +0.157 | 0.95 |
| c/sp0 | +0.153 | +0.147 | 0.96 |

### Interpretation table (filled)

| Observation | Holds? | Reading |
|---|---|---|
| R4walk − R4 clearly > 0 | **No** for the primary (a, speed on): +0.055 [−0.02, +0.14]. **Yes** in all 5 secondary families (+0.14 to +0.19) | With the frozen calibration and speed on, walking alone doesn't clearly move Qwen's reader. Once walking is not over-called, or the speed sentence is off, correcting walking recovers most of P1 |
| FP fix carries the gain under (a), FN under (c) | **Yes**: (a) FP +0.031 (speed on) / +0.123 (speed off); (c) FN +0.180 / +0.126, FP ≤ +0.022 | The cost follows the calibration's error type |
| R2 − R2walkwrong ≈ R4walk − R4 | **Yes**: within 0.03 in every family (e.g. (b), speed on: +0.141 vs +0.156) | The walking error costs about the same whether the other cues are true or perceived (roughly additive) |
| R4walk − R4 ≈ 0 | **No** (point estimates +0.055 to +0.188) | – |

**Descriptive, new on test.** The calibrated R4 routes rank worse than (a) on test with speed on: (b) 0.489, (c) 0.422, against (a) 0.577. Before this run they had only been scored on train.

### Not run (gate STOP)

Stage 2 (pair inference), Stage 3b and Stage 4 (pair concordance, Holm family, subgroups, box-following checks, qualitative pair figure).

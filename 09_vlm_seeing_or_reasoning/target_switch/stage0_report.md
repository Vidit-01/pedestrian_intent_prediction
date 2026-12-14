# Target switch, Stage 0 report (PIE test; annotations and existing scores only, no new inference)

Code: `src/within_clip_auc.py`, `src/pairs_eligibility.py`, `src/pairs_jaad.py`, `src/contact_sheets.py`. Deviations: `deviations_ts.md`.

## 0a. Pooled vs within-clip AUC (existing frozen PIE test scores; descriptive)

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

## 0b. Pair eligibility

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

## 0c. Cache coverage (exact track and 16-frame match)

| Role | Targets | Exact cached window | Cached methods per target |
|---|---|---|---|
| A | 12 | 12 | 38 (all frozen R0, perception, R2, R4 and flip variants) |
| B | 12 windows (4 pedestrians) | 0 | 0; each B's own S1 window is elsewhere in the video |

## Gate

- **PIE test: STOP** (12 encounters < 20 and 4 clips < 5). The target-switch pair analysis is dropped. 0a and the full-test walking correction (Stage 3a) remain.
- JAAD test would also be STOP on its own (6 encounters, 2 clips).
- PIE val may not be added, and PIE train is outside the evaluation set by the brief.

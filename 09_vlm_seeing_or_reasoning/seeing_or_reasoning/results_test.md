# Stage T results: PIE test, Qwen2.5-VL-3B (frozen analysis)

Run on 7 Dec 2026. Analysis code, frozen choices and thresholds are unchanged from the val freeze. Nothing was tuned after the test data were seen. Full tables: `analysis_test.md` / `analysis_test.json`. Val numbers for comparison: `analysis_val.md`.

## Ten-line summary

1. **P1 (primary), R2 − R4, speed on:** **+0.103 [+0.03, +0.18]**. The CI excludes 0, so the perception gap replicates on test. It is about 40% of the val size (+0.244).
2. **S1 (supporting), R1-cues − R3:** **+0.163 [+0.07, +0.25]**. It replicates; val was +0.306.
3. **Oracle-to-VLM gap, R1-cues − R2 (speed off):** **+0.083 [+0.02, +0.15]**. The CI now excludes 0. The point estimate is the same as val (+0.076), but val's CI included 0.
4. **Frozen outcome row: C** (perception gap and prediction gap both present). Val was row **A**. The change comes from item 3 tightening, not from a change in direction.
5. **End-to-end R0 is much stronger on test (0.757) than on val (0.599).** R4 − R0 = −0.181 [−0.27, −0.06], so the cue-mediated pipeline is worse than the model watching the video. R2 − R0 = −0.078 [−0.17, +0.05], not separable.
6. **AUCs:** G 0.931; R1-full 0.952; R1 0.777; R2 0.680; R3 0.614; R4 0.577; R0 0.757; C2 (no speed) 0.602.
7. **Value beyond geometry:**
   - oracle cues add +0.021 [+0.01, +0.03] over G, and +0.110 [+0.06, +0.19] on U30;
   - perceived cues add nothing (−0.005 [−0.02, +0.01]);
   - the VLM scores add +0.014 (R2), +0.005 (R4) and −0.003 (R0).
8. **On U30 (hard subset):** P1 is +0.065 [−0.06, +0.21], which includes 0. P1 is clearly positive only on U70 (+0.119 [+0.05, +0.19]). The U30 − U70 interaction is −0.053 [−0.16, +0.07], not separable.
9. **Robustness:**
   - leave-one-clip-out P1 stays between +0.079 and +0.130, always > 0;
   - under the D24 policy the worst-case P1 shift is 0.018, below the CI lower bound of +0.028, so P1 is robust;
   - P1 is largest for the smallest-scale pedestrians (+0.173) and smallest for the largest (+0.047).
10. **Where perception fails:**
    - *looking* is almost never said "yes" (4% vs 26% true);
    - *walking* is over-called (67% vs 31%);
    - *intersection* is nearly always "yes" (95%);
    - control level 2 is mostly read as 1 (174 of 520).
    - The swap ablation points to walking and control as the cues whose perception costs most (all-perceived 0.614 → 0.727 with oracle walking, → 0.684 with oracle control).

## Val vs test, key rows

| Quantity | Val | Test |
|---|---|---|
| P1: R2 − R4 (speed on) | +0.244 [+0.17, +0.33] | +0.103 [+0.03, +0.18] |
| S1: R1-cues − R3 | +0.306 [+0.19, +0.41] | +0.163 [+0.07, +0.25] |
| R1-cues − R2 (speed off) | +0.076 [−0.04, +0.19] | +0.083 [+0.02, +0.15] |
| R4 − R0 | −0.082 [−0.22, +0.06] | −0.181 [−0.27, −0.06] |
| R2 − R0 | +0.162 [−0.04, +0.37] | −0.078 [−0.17, +0.05] |
| R1-full − G | +0.027 [+0.01, +0.04] | +0.021 [+0.01, +0.03] |
| AUC R0 / R1 / R2 / R3 / R4 / G | 0.599 / 0.804 / 0.761 / 0.498 / 0.517 / 0.910 | 0.757 / 0.777 / 0.680 / 0.614 / 0.577 / 0.931 |
| Frozen outcome row | A | **C** |

## Per-cue perception (frozen best view), test

| Cue | view | AUC | yes-rate | prevalence |
|---|---|---|---|---|
| walking | person | 0.771 [0.72, 0.82] | 67% | 31% |
| looking | person | 0.660 [0.60, 0.71] | 4% | 26% |
| crosswalk | full | 0.882 [0.82, 0.93] | 79% | 76% |
| signal | scene | 0.841 [0.80, 0.89] | 50% | 75% |
| intersection | full | 0.835 [0.77, 0.89] | 95% | 75% |

The cues are ranked fairly well (AUC 0.66–0.88). The yes/no thresholds, however, are far off for walking, looking and intersection. That is what R3/R4 use, and it is where the perception gap comes from.

## Cue-flip (how the VLM uses each cue when given it), test

- **Same direction as the data:** walking and control (1 vs 0, 2 vs 0).
- **Opposite direction to the data:** looking (the VLM raises crossing probability; the data trend is about 0) and intersection (the VLM lowers it slightly; the data raise it).
- **Control 2 vs 1:** about 0 in the VLM, against −0.33 in the data.

This matches the val pattern.

## What this means (plain language)

- **Main finding replicates.** When the same model is handed correct cues (R2) instead of its own perceived cues (R4), it predicts crossing clearly better on unseen test clips. Errors in *seeing* the cues cost real accuracy.
- **On test, the model also loses some accuracy in turning correct cues into a prediction.** A simple supervised model on the same cues (R1) beats the VLM given the same cues (R2) by about 0.08 AUC. On val this gap had the same size but was not statistically separable. So the frozen outcome moves from row A ("perception only") to row C ("both").
- **Watching the video end-to-end (R0) beat the cue pipeline on test.** Splitting the task into "name the cues, then reason from them" is not a better way to use this model. Its own cue read-outs are too poorly calibrated.
- **Neither the cues nor the VLM add much once geometry (G) is known.** The exception is the hard subset, where oracle cues help (+0.11) and perceived cues do not.
- **The gap is smaller on test than on val.** Report the test numbers as the confirmatory ones and val as exploratory.

## Validity of the test runs

All checks below passed.

| Run | Jobs | NaN | Notes |
|---|---|---|---|
| TC (R2 + cue-flip) | 16,656 / 16,656 | 0 | fp32 head, determinism 0 |
| TD3a / b / c (perception) | 4,620 / 4,620 / 4,640 | 0 | a and b on a second account (D29). 694 tracks covered, no overlap, none missing |
| TD5 (R4) | 2,776 / 2,776 | 0 | determinism 0 |
| TR0 (end-to-end) | 2,776 / 2,776 | 0 | 16 temporary NaN passes, all re-scored by the retry |

DIAG (the determinism diagnostic) shows 0 difference for clean within-process rescoring; see D29. R0V done (8 Dec): fresh scores match the pilot's on all 239 val tracks (r = 0.9996; max |Δs| 0.014 C1, 0.018 C2; val AUC C1 0.599 → 0.599, C2 0.526 → 0.525). It is a side check and does not feed the frozen analysis.

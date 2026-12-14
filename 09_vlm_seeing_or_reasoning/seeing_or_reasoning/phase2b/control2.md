# Step 3: control-2 sensitivity (Qwen2.5-VL-3B, test)

**Tag: diagnostic on frozen test scores.** Pre-registered in `prereg_2b.md` §4 (commit `823f073`).
The frozen 3-level estimands (commit `c80ba7b`, row C) are unchanged. The 2-level numbers sit next to them, not in place of them.

- **Why:** only 6 test tracks have control level 1 (marked crossing only, no signal). Any claim that rests on
  marked-only vs signal-controlled stands on n = 6.
- **What changes:** control is collapsed to **none (0) vs any (levels 1–2)**. Perceived "any" = frozen-rule perceived level > 0.
  R1/R3 are refitted on the 2-level feature (CPU). R2/R4 use new text passes with the 2-level sentence (GPU, run TC2L).
- **Data:** test, 694 tracks, 197 crossers, 19 clips. Brackets are 95% clip-cluster CIs.

## Run health (TC2L_qwen, Kaggle second account, D-2b-02)

| Check | Value |
|---|---|
| Passes / expected | 16,656 / 16,656 |
| NaN / retries | 0 / 0 |
| Head dtype | fp32 for all 16,656 |
| Determinism (repeat max \|Δs\|) | 0.0 |
| Yes/No mass, median (min) | 0.995 (0.979) |
| Ties in R2 / R4 ranking (speed off / on) | oracle2 678 / 396; perceived2 680 / 446 |

## Results

| Quantity | 2-level | Frozen 3-level |
|---|---|---|
| R1 (true cues) | 0.778 [0.72, 0.83] | 0.777 [0.72, 0.83] |
| R3 (fixed R1 + perceived cues) | 0.668 [0.59, 0.75] | 0.614 |
| R2 speed on / off | 0.685 / 0.734 | 0.680 / 0.694 |
| R4 speed on / off | 0.597 / 0.591 | 0.577 / – |
| **P1 = R2 − R4, speed on (primary)** | **+0.088 [+0.02, +0.16]** (DeLong p 0.002) | **+0.103 [+0.03, +0.18]** |
| P1, speed off | +0.143 [+0.08, +0.21] | – |
| **S1 = R1 − R3** | **+0.110 [+0.05, +0.18]** | **+0.163 [+0.07, +0.25]** |
| **Gap = R1 − R2, speed off** | **+0.044 [−0.01, +0.09]** (track CI [+0.01, +0.08]) | **+0.083 [+0.02, +0.15]** |
| R1-3L − R1-2L | −0.001 [−0.005, +0.001] | – |

**Control perception (2-level):** 526 tracks truly have control and 578 are perceived to. Accuracy is 0.867.
Confusion (true → perceived):

| True | Perceived none | Perceived any |
|---|---|---|
| None | 96 | 72 |
| Any | 20 | 506 |

**Cue-flip, Δs = cue present − cue absent, same track** (train data direction: walking +0.296, looking −0.015, intersection +0.131, control_any +0.222):

| Cue | Δs speed on | Δs speed off | Sign agrees with data |
|---|---|---|---|
| walking | +0.462 [0.453, 0.471] | +0.662 | yes / yes |
| looking | +0.127 [0.117, 0.137] | +0.320 | **no / no** |
| intersection | +0.035 [0.032, 0.040] | −0.087 | yes / **no** |
| control_any | +0.440 [0.431, 0.451] | +0.468 | yes / yes |

Val, CPU part only: R1-2L 0.812, R3-2L 0.533, S1-2L +0.279 [+0.16, +0.36].

## What it shows

1. **The seeing cost survives the collapse.** P1-2L is +0.088, against +0.103 frozen, and its CI still excludes 0.
   S1-2L is +0.110, against +0.163, and its CI also excludes 0. The level-1 vs level-2 distinction does not drive the perception finding.
2. **R1 loses nothing from the collapse** (−0.001). Telling marked-only from signal-controlled adds no
   predictive value on test.
3. **The cue-use gap shrinks** from +0.083 to +0.044, and its clip CI now includes 0. Part of the frozen gap
   came from how the VLM treats the marked vs signal wording. The rest is mainly looking: the model reads "looking" as a
   crossing sign (Δs +0.13 / +0.32), while in the train data looking slightly lowers crossing (−0.015).
4. Collapsing control raises R3 (0.614 → 0.668), because the frozen rule's main error (missed signals read as
   marked only) disappears when both levels count as "any". The remaining perception cost comes mostly from walking.

## Claims in `RESULTS_OVERALL.md` that rest on marked-only vs signal-controlled (n = 6 on test): **not supported**

| Line | Claim | Status |
|---|---|---|
| ~201 (§4 table) | level 1 "6 (67%)" used as a crossing rate | **not supported** (n = 6) |
| ~394 (§7.5) | "67% at a marked crossing without a signal … pushing a signal-controlled scene into 'marked only' makes crossing look much more likely" | **not supported** |
| ~468 (§7.9) | "the signal-vs-marked distinction carries less weight in the R1 model on test" | **not supported** |
| ~480 (§7.10) | "control: marked vs none … yes, but too weak" | **not supported** |
| ~482 (§7.10) | "control: signal vs marked … barely tells them apart" | **not supported** |
| ~489 (§7.10) | "barely separates signal-controlled from marked-only … 34% against 67% cross" | **not supported** |
| ~605 (§9.1) | "signal and marked crossings barely told apart" | **not supported** |
| ~612 (§9.2 item 4) | the "signal vs marked crossings" part of dataset-specific cue use | **not supported** |

Still supported: missed signals at signal-controlled crossings (327 of 520 found, n = 520), and every claim
that uses only none vs any control.

## Exploratory (not in the prereg)

- R4 with speed off (0.591) and P1 with speed off (+0.143) are reported for completeness. The pre-registered P1 is with speed on.
- The track-level CI for the gap ([+0.01, +0.08]) is shown alongside the pre-registered clip CI. The clip CI is the one that counts.

Files: `control2_test.json`, `control2_test_predictions.csv`, `control2_test_cpu.json`, `control2_val.json`;
scores `outputs/t_tc2l/scores_TC2L_qwen.parquet`.

# SCR phase-matched follow-up: pre-registration addendum

Addendum to `prereg_scr.md` (commit 12ac970). Written and committed **before any VLM pass on a phase-matched window**. Deviations go in `deviations_scr.md` (SC-xx).

## 1. Why

- SC-02: within-bin stratification on the existing windows is not a valid phase control. G rose (0.931 → 0.964), and so did the speed-free box baseline G6 (0.871 → 0.899; `scr_g6.py`, SC-04).
- The test that can settle what H1 means is a re-sampled set: non-crossers get new windows matched to the crossers' relative track position, and the frozen readers are applied unchanged.

## 2. What was already seen when this was written

All of these are VLM-free and were computed on CPU before this addendum (`scr_g6.py`, `pm_windows.py`):

| Reader (frozen, fitted on PIE train S1) | S1 test | Phase-matched test |
|---|---|---|
| G (10 features) | 0.931 | 0.756 (reproduces the Phase 2b audit exactly) |
| G6 (box only, no speed) | 0.871 | 0.702 |
| Speed only (4 features) | 0.889 | 0.823 |
| R1 (true cues, frozen `R1_cues`) | 0.777 | 0.729 |

No VLM score, probe feature or SCR reader output exists for any re-sampled window.

## 3. Windows (frozen)

- Rule: `phase2b/src/audit_geometry.py::phase_matched`, seed 0, applied to PIE test S1 (set03). Unchanged from Phase 2b.
- Crossers (197) keep their S1 windows. The 497 non-crossers are re-windowed: 494 get a new window and 3 draw their own S1 window.
- Window list: `outputs/pm/pm_windows_test.jsonl`, **sha256 6d54cac3d4bb73a99b749424b72aa81bc9ec1517e86a8be6d7ee0b56c267ba82**. The audit's sampling log and its G AUC (0.7562) are reproduced exactly.
- True cues for the new windows: the frozen `stageA_cues.py`. On the 200 unchanged windows it matches `cues_test.csv` in every column.

## 4. Passes (Qwen2.5-VL-3B, everything frozen)

- **Kernel 1 (CPU):** frames at w672 and person/scene crops for the 494 new windows. It reuses the frozen decode loop of `pid-vlm-pilot-data-test` and the crop code of `pid-vlm-sor-crops-test`, inlined verbatim by `build_pm.py`.
- **Kernel 2 (GPU, 2×T4):** `probe/src/probe_kernel.py`, unchanged. Per track there are 12 passes:
  - **probe passes:** 5 PR passes, order YN, at the frozen views (walking person, signal scene, crosswalk full, looking person, intersection full). Hooks are on, and visual states are stored for the 3 primaries, as in the probe run;
  - **native passes:** 5 P passes, order NY, at the same views;
  - **R0-C2:** full view, no speed sentence, YN and NY.
- **Anchors:** 10 test crossers (seed 0) at their unchanged S1 windows get the same 12 passes. Every anchor pass carries its cached S1 score.
- Jobs: 504 tracks × 12 = 6,048, **sha256 838af81761ea3655faf7b8b31fa0f2a2270300c543fffddcddefb52445ca20f4**. Samples file: sha256 f11306647656fa6714e9421074effdaffa537aabda46c0768131e5149a3a9efc.
- Hook check (hooked against unhooked, same process): 10 anchors and 10 new tracks (seed 1). Determinism: 3 tracks per GPU.

## 5. Data-validity checks (only these may stop the analysis)

1. Frames and crops are complete for every row (16 frames per view, target inside every crop). The embedded-rows sha256 matches.
2. All 6,048 passes are present, with no NaN logits and no non-finite features.
3. **Anchors reproduce S1:**
   - **scores:** |s − cached| ≤ 2e-2 on every anchor pass, the PR-12 tolerance;
   - **features:** the anchors' stored probe features reproduce the S1 test features within the probe run's determinism level.

   A larger miss means the new kernel is not the frozen pipeline, and the run stops.

## 6. Readers (frozen; nothing is refitted)

| Reader | Definition on the phase-matched set |
|---|---|
| SCR-probe-3B | The model fitted by `scr_analysis.py` (commit 57a0701), on frozen-probe logit(p) for walking, signal and crosswalk, plus native s (mean of YN and NY) for looking and intersection. It must reproduce the stored S1 test predictions before it is applied |
| SCR-native-3B | As in `scr_analysis.py`: native s for all 5 cues |
| R0-C2-3B | Mean of s over YN and NY (frozen `order_mean`) |
| R1, G, G6, speed only | As in §2 |

- Frozen probes: `probe/stage4_fit.py` primaries (walking Q27, signal VIS32 static, crosswalk VIS36 static), applied with their frozen scaler, PCA and LR.
- For crossers and the 3 unchanged non-crossers, every score is the stored S1 score. Only the 494 new windows use new passes.

## 7. Tests

- **Primary (one test, no multiplicity):** Δ_PM = AUC(SCR-probe-3B) − AUC(R0-C2-3B) on the phase-matched set (694 tracks, 197 crossers).
  - Clip bootstrap: B = 2000, seed 0, `probe/stage5_eval.boot_draws` on the 19 test clips (the same draws as SCR).
  - One-sided p = (1 + #{Δ* ≤ 0}) / (B + 1).
  - **The primary test holds if the 95% percentile lower bound is above 0.**
- **Secondary (two-sided, descriptive):**
  - SCR-probe-3B − G;
  - SCR-probe-3B − G6;
  - SCR-native-3B − R0-C2-3B;
  - closure toward R1: (SCR-probe-3B − R0-C2-3B) / (R1 − R0-C2-3B), with a bootstrap CI;
  - S1 → phase-matched change for every reader, paired on the same tracks;
  - AUC by box-height tercile, using the frozen `tercile_edges_px` on the scored window's `box_h_last`;
  - per-cue AUC of the frozen probes against native on the new windows, for walking and looking only. These are the only cues whose true value changes with the window.

## 8. Decision

| Outcome | Statement |
|---|---|
| Primary holds | The soft-cue repair survives phase control. The main positive claim (3B, PIE) stands |
| Primary fails | The soft cues partly read the sampling artefact. Say so. The contribution is the binary-interface explanation; the repair is not claimed |

In either case the scope stays as stated in `results_scr.md`: 3B, in-domain, no 7B gain (H2, H3), no JAAD transfer (H4), and the gain sits in large pedestrians.

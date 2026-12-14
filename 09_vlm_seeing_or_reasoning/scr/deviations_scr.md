# SCR deviations (SC-xx)

Each entry says what differs from `prereg_scr.md` (commit 12ac970), why, and whether it was decided before or after a test result was seen.

## SC-01: SCR-native-7B, C selection undefined on PIE val (found after results)

- **What happened.**
  - The pre-registered rule chooses C by the mean fold AUC over GroupKFold(5) on PIE val clips.
  - PIE val has 11 clips. One of them, set06/video_0009 (49 tracks, **0 crossers**), forms fold 0 on its own.
  - So every C has a NaN mean AUC, and GridSearchCV falls back to the first grid value, C = 0.001.
  - The fitted reader is almost fully shrunk: standardised coefficients are within ±0.02. With the scores standardised, that makes it close to a weighted sum of the cues' univariate associations.
- **What counts.**
  - The pre-registered H2 and H3 use this reader, because that is what the frozen procedure produces. They are reported as run.
- **Post hoc sensitivity** (`scr_posthoc.py`, written after results were seen; not confirmatory):
  - C chosen by **pooled** out-of-fold AUC on the same folds gives C = 100. Fixed C = 1 is also reported.
  - Both refits do worse: full PIE test 0.646 and 0.650, against 0.712 for the pre-registered fit.
    - They learn a large negative crosswalk weight (−1.4) and a large positive intersection weight (+1.5), which is val-specific.
  - H2 becomes −0.104 [−0.201, −0.016] and H3 becomes −0.040 [−0.096, +0.020].
  - **Neither changes a decision:** H2 and H3 fail under every version.
- **SCR-native-7B-cf (test cross-fitted)** is not affected: all 19 test clips contain crossers. Its 0.577 is a real result.

## SC-02: the phase-stratified sanity check failed (found after results; analysis unchanged)

- **What happened.**
  - The prereg expected G to drop a lot under phase stratification, as it did under phase-matched re-sampling (0.931 → 0.756).
  - Instead, G **rose**, from 0.931 to 0.964. Within-bin G AUC is 0.92–0.99 in all five bins.
- **What it means.**
  - Comparing crossers and non-crossers *within quintiles of window position*, on the existing windows, does not remove what geometry exploits.
  - Phase-matched re-sampling changed the non-crossers' **windows**, and with them their box features. Stratification keeps the original windows.
  - So the stratified estimand is **not a validated phase control**. H1 is computed and reported as pre-registered. But the reading "the SCR gain survives with the phase artefact controlled" is **not established** by it.
- **What follows.** True phase-matched re-sampling (GPU option ii) is the test that can settle H1's interpretation.

## SC-03: anchored-probe λ at the top of the grid for walking and signal (noted, not changed)

- **What happened.**
  - The val-selected λ is 1000, the largest grid value, for walking and signal. For crosswalk it is 278.
  - Even at λ = 1000, ‖β‖ is 0.2–0.5, so the anchored probe has not reduced to native. For crosswalk on JAAD, it stays below native at every λ (0.752 at λ = 1000, against native 0.790).
- **Decision.** The grid is **not** extended. Extending it now would be a choice made after seeing JAAD.

## SC-04: G6 (box only, no speed) added to the PIE tables (post hoc, requested after results were seen)

- **What was done.** `scr_g6.py` fits G6 (G_cx, G_cy, G_w, G_h, G_dcx, G_dh) and a speed-only model (4 features) exactly like G: `stageB.fit_G` on PIE train S1, applied once to test.
  - Checks: the refit full G equals the stored G (max diff 1e-16), and G6 equals the audit's `drop_speed` row (0.871).
- **Results** (clip bootstrap, same draws; two-sided):

  | Reader | Full | Phase-stratified | Within-bin range |
  |---|---|---|---|
  | G | 0.931 | 0.964 | 0.93–0.99 |
  | G6 (box only) | 0.871 | 0.899 | 0.79–0.97 |
  | Speed only | 0.889 | 0.949 | 0.90–0.99 |
  | SCR-probe-3B | 0.762 | 0.804 | 0.77–0.87 |

  - SCR-probe-3B − G6: −0.109 [−0.174, −0.059] full; −0.095 [−0.157, −0.036] stratified.
  - G − G6: +0.060 [+0.033, +0.087] full; +0.065 [+0.036, +0.103] stratified.
- **What it means.**
  - G6 does **not** drop within bins. So "binning cannot remove speed" does not explain SC-02: box geometry also keeps its advantage within position bins.
  - The fair speed-free geometry baseline beats SCR-probe-3B by about 0.10 on S1, full or stratified.
  - On the phase-matched windows (SC-05), the order reverses for the geometry components. G6 falls most (0.871 → 0.702), speed only falls less (0.889 → 0.823). So the phase artefact sits mainly in the **box** features, not in ego speed.

## SC-05: phase-matched follow-up (GPU option ii) approved; addendum `prereg_scr_pm.md`

- The user approved option (ii) only. Option (i), 7B PIE-train perception, is deferred.
- Frozen before any pass:
  - the window list (sha256 6d54cac3…);
  - the job list (sha256 838af817…);
  - readers, tests and the decision table: `prereg_scr_pm.md`.
- Already seen when the addendum was written, all VLM-free: G 0.756, G6 0.702, speed only 0.823 and R1 0.729 on the phase-matched set.
- The pass list is smaller than the costing in `results_scr.md` (12 passes per window, not 15–17). C1 and order-YN native duplicates are not needed: the YN native score comes from the probe pass itself. Expected cost is about 6 GPU-h of pass time, about 3–3.5 h wall on 2×T4.

## SC-06: phase-matched run stopped at data-validity check 3 (anchor scores), 12 Dec

- Kernel `siddheshnadkarni/pid-vlm-scr-pm-pass` completed: 6,048 / 6,048 passes, 0 missing, 0 NaN logits, 0 non-finite features, 32 fp32-vision retries (D12; 2 on anchors), max hook difference 0.0, 3.81 kernel-hours.
- `pm_analysis.py` stopped at prereg §5 check 3 (|s − cached| ≤ 2e-2 on every anchor pass), as the prereg requires.
  - 2 of 120 anchor passes exceed the tolerance: `3_10_671|P|intersection|full|NY` 0.02008 and `3_10_634|P|crosswalk|full|NY` 0.02007. The next largest are 0.0178 and 0.0157.
  - Median |Δs| 0, mean 0.0025. 5 of the 10 anchor tracks match exactly on every pass. The mismatches sit in 5 tracks (3_10_634, 3_10_671, 3_10_678, 3_16_937, and 3_11_714 at most 0.0014).
  - Both failing tracks were cached from TD3a.
- No result was computed past the check. Whether to proceed (for example under the PR-12b/PR-15 device-specific explanation) is the user's decision.

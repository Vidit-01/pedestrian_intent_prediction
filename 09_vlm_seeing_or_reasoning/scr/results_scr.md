# Soft-cue route (SCR): results

**Study:** "Seeing or Reasoning?" on Qwen2.5-VL (3B rev 6628554, 7B rev cc594898, both frozen).
- Pre-registration: `prereg_scr.md` and `frozen_scr.json`, commit **12ac970**, made before any SCR result on PIE test or JAAD test.
- CPU only, existing outputs only. No new GPU passes.
- Scripts:
  - `scr_analysis.py` (pre-registered analysis);
  - `scr_posthoc.py` (post hoc, SC-01 and SC-02);
  - `scr_figures.py`.
- Outputs: `outputs/scr_results.json`, `outputs/scr_posthoc.json`, `outputs/predictions_{pie,jaad}_test.csv`, and the figures.
- Deviations: SC-01 to SC-03 in `deviations_scr.md`.

**Validity checks (all passed):**
- input files unchanged since the freeze (sha256);
- the frozen probes, applied to recomputed features, reproduce the stored PIE test and JAAD primary predictions;
- the cross-fitted train probe probabilities reproduce A3's `oof_probe_train.csv` (difference < 1e-6);
- the A3 readers, rebuilt, reproduce §21.6's PIE test AUCs exactly (0.737, 0.676);
- the phase edges reproduce the Phase 2b audit exactly;
- all scores are finite;
- all anchored-probe fits converged.

## Headline

| Test | Estimate [95% CI] | Holm p | Outcome |
|---|---|---|---|
| **H1** SCR-probe-3B − R0-C2-3B, phase-stratified | **+0.222 [+0.094, +0.308]** | **0.0015** | **Holds.** But the phase control failed its own sanity check (SC-02) |
| **H2** SCR-native-7B − R0-C2-7B, phase-stratified | −0.006 [−0.076, +0.044] | 0.59 | Fails |
| **H3** SCR-native-7B − R3(a)-7B, full test | +0.026 [−0.012, +0.062] | 0.19 | Fails (closure 0.29 [−0.20, 0.77]) |
| **H4** JAAD: SCR-anchored-3B − SCR-native-3B (non-inferiority at −0.03) | −0.056 [**−0.119**, +0.004] | – | **Fails** (lower bound −0.119) |

**In plain words:**
1. **On PIE with 3B, the soft-cue route works.**
   - A logistic reader on probe scores reaches 0.762, against 0.602 for asking the model directly without speed.
   - It comes within 0.015 (n.s.) of the true-cue reader R1, closing 91% of the R3(a)-to-R1 gap.
   - The gain is just as large when crossers and non-crossers are compared only within the same track-position bin.
2. **That bin comparison is not a valid phase control.**
   - Geometry (G) gets *better* under it (0.931 → 0.964), whereas it dropped to 0.756 under true phase-matched re-sampling.
   - So these data cannot show that the SCR gain survives the phase artefact. That needs re-sampled windows (GPU option ii).
3. **On 7B, a soft reader on the model's own scores does not help.**
   - It does not beat asking directly (0.712 against 0.708), and not clearly beat R3(a) (+0.026).
   - The pre-registered fit was nearly degenerate (SC-01), and the post hoc refits were worse.
4. **On JAAD, the repair does not transfer.**
   - Anchoring the probe to the native score recovers part of what the frozen probe lost (+0.036 over SCR-probe-3B).
   - But it stays below the reader on native scores (−0.056). The repair is PIE-specific.

## Step A: full PIE test

| Reader | AUC [95% CI] | Note |
|---|---|---|
| G (geometry, model-free) | 0.931 [0.896, 0.957] | |
| R1 (true cues) | 0.777 [0.716, 0.830] | oracle |
| **SCR-anchored-3B** | **0.767** [0.697, 0.815] | |
| SCR-probe-all-3B (secondary) | 0.764 [0.695, 0.819] | |
| **SCR-probe-3B** (primary) | **0.762** [0.691, 0.810] | |
| R0-C1-3B (speed on, **leakage-prone**) | 0.757 [0.657, 0.820] | |
| A3 learned-probe-3B (§21.6, probabilities) | 0.737 [0.663, 0.800] | reproduced |
| **SCR-native-3B** | 0.677 [0.588, 0.751] | |
| A3 learned-native-3B | 0.676 [0.588, 0.748] | reproduced |
| R3(a)-3B | 0.614 [0.539, 0.692] | |
| **R0-C2-3B** (direct, speed off) | 0.602 [0.516, 0.691] | |
| R4(a)-3B, speed on / off | 0.577 / 0.585 | |
| R0-C1-7B (leakage-prone) | 0.777 [0.678, 0.846] | |
| R4(a)-7B, speed on / off | 0.742 / 0.593 | |
| **SCR-native-7B** (fitted on val) | 0.712 [0.637, 0.773] | SC-01 |
| **R0-C2-7B** | 0.708 [0.623, 0.777] | |
| R3(a)-7B | 0.686 [0.599, 0.765] | |
| SCR-native-7B-cf ("test cross-fitted", secondary) | 0.577 [0.500, 0.669] | |

| Paired difference | Estimate [95% CI] | One-sided p |
|---|---|---|
| SCR-probe-3B − R0-C2-3B | **+0.160 [+0.057, +0.258]** | 0.002 |
| SCR-probe-3B − SCR-native-3B | **+0.085 [+0.021, +0.150]** | 0.006 |
| R1 − SCR-probe-3B | +0.015 [−0.050, +0.089] | 0.31 |
| SCR-probe-3B − R3(a)-3B | **+0.147 [+0.061, +0.221]**; closure to R1 **0.91** [0.51, 1.46] | 0.0005 |
| SCR-probe-all-3B − SCR-probe-3B | +0.002 [−0.019, +0.025] | – |
| SCR-native-7B − R0-C2-7B | +0.004 [−0.058, +0.058] | 0.44 |
| SCR-native-7B − R3(a)-7B | +0.026 [−0.012, +0.062] | 0.10 |
| R1 − SCR-native-7B | **+0.065 [+0.013, +0.128]** | 0.006 |
| SCR-probe-3B − G (two-sided) | −0.169 [−0.237, −0.118] | – |

- **This step confirms §21.6, as expected (descriptive).** The logit scale helps a little over probabilities: 0.762 against 0.737.
- Probe scores beat native scores in the same reader by +0.085.
- Using probes for all five cues adds nothing (+0.002).
- **No reader comes near G.** Model-free geometry stays the best predictor on PIE test.

**What the readers learned** (standardised coefficients, in the input order walking, signal, crosswalk, looking, intersection; "truth" is the true cue's direction on the fitting set):

| Reader | walking | signal | crosswalk | looking | intersection | Sign against truth |
|---|---|---|---|---|---|---|
| Truth (train AUC of true cue → crossing) | 0.674 (+) | 0.601 (+) | 0.647 (+) | 0.483 (−) | 0.635 (+) | |
| SCR-probe-3B (C 0.01) | +0.26 | +0.19 | +0.33 | −0.08 | −0.01 | intersection (tiny) |
| SCR-probe-all-3B (C 0.03) | +0.41 | +0.13 | +0.31 | −0.16 | +0.31 | all agree |
| SCR-native-3B (C 0.01) | +0.24 | +0.12 | +0.11 | −0.08 | +0.08 | all agree |
| SCR-anchored-3B (C 0.03) | +0.36 | +0.24 | +0.46 | −0.10 | −0.12 | intersection |
| SCR-native-7B (val, C 0.001) | +0.01 | +0.00 | −0.01 | −0.01 | +0.02 | crosswalk (shrunk fit, SC-01) |

- **Looking gets a negative weight in every reader,** and that matches the data: on PIE train, pedestrians who look at the vehicle cross slightly *less* often (true-cue AUC 0.483).
- **The probe readers lean most on crosswalk and walking.** The native reader leans mainly on walking.
- **Intersection drops out when native intersection sits next to probe crosswalk.** The probe crosswalk score already carries the scene information.

## Step B: phase-controlled PIE test (pre-registered; see SC-02)

**Bins:** 5 quintile bins of window position. All five qualify; bin 4 has exactly 5 crossers. Pair weights are 3,900 / 4,180 / 3,392 / 1,968 / 670.

| Reader | Full AUC | Phase-stratified [95% CI] | Change |
|---|---|---|---|
| **G** | 0.931 | **0.964** [0.937, 0.984] | **+0.033 (sanity check expected a large drop)** |
| SCR-probe-3B | 0.762 | **0.804** [0.752, 0.840] | +0.042 |
| SCR-anchored-3B | 0.767 | 0.807 | +0.040 |
| SCR-probe-all-3B | 0.764 | 0.808 | +0.044 |
| R0-C1-3B (leakage-prone) | 0.757 | 0.791 | +0.034 |
| SCR-native-3B | 0.677 | 0.696 | +0.019 |
| R1 | 0.777 | 0.759 [0.685, 0.829] | −0.018 |
| R3(a)-3B | 0.614 | 0.636 | +0.022 |
| R0-C2-3B | 0.602 | **0.582** [0.504, 0.682] | −0.020 |
| R4(a)-3B | 0.577 | 0.534 | −0.043 |
| R0-C1-7B (leakage-prone) | 0.777 | 0.840 | +0.063 |
| R0-C2-7B | 0.708 | 0.768 [0.704, 0.835] | +0.060 |
| SCR-native-7B | 0.712 | 0.762 [0.682, 0.838] | +0.050 |
| R4(a)-7B | 0.742 | 0.746 | +0.004 |
| R3(a)-7B | 0.686 | 0.714 | +0.028 |

**Within-bin AUCs** (bins 0 to 4, early to late window):

| Reader | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| G | 0.925 | 0.979 | 0.986 | 0.966 | 0.978 |
| SCR-probe-3B | 0.768 | 0.793 | 0.818 | 0.870 | 0.812 |
| R0-C2-3B | 0.713 | 0.610 | 0.539 | **0.365** | 0.496 |
| SCR-native-7B | 0.748 | 0.819 | 0.746 | 0.733 | 0.657 |
| R0-C2-7B | 0.802 | 0.839 | 0.731 | 0.668 | 0.603 |
| R1 | 0.816 | 0.817 | 0.724 | 0.582 | 0.761 |

**Family F1** (Holm over H1–H3; one-sided p = (1 + #{Δ* ≤ 0}) / 2001):

| | Estimate [95% CI] | Raw p | Holm p | Holds |
|---|---|---|---|---|
| H1: SCR-probe-3B − R0-C2-3B (stratified) | +0.222 [+0.094, +0.308] | 0.0005 | **0.0015** | **yes** |
| H2: SCR-native-7B − R0-C2-7B (stratified) | −0.006 [−0.076, +0.044] | 0.59 | 0.59 | no |
| H3: SCR-native-7B − R3(a)-7B (full) | +0.026 [−0.012, +0.062] | 0.095 | 0.19 | no |
| SCR-probe-3B − G (stratified; two-sided, not decisive) | −0.160 [−0.218, −0.117] | 0.001 (two-sided) | – | – |

Sensitivity with Holm at m = 4: H1 0.002, H2 0.59, H3 0.19. Nothing changes.

**Reading:**
- **H1 holds as computed.** SCR-probe-3B beats the direct prompt inside every position bin, and the gap is widest in late bins, where R0-C2-3B falls below chance (bin 3: 0.365).
- **But G does not drop.** It stays at 0.92–0.99 in every bin. Stratifying on the existing windows keeps whatever window-placement cue G exploits; phase-matched re-sampling changed the windows themselves.
- **So H1 does not establish "with the phase artefact controlled"** (SC-02).
- **A narrower statement is supported:** the SCR-over-direct-prompt gain is not explained by crossers and non-crossers sitting at different *relative positions* in their tracks.

## Step C: 7B readout repair (H3)

- **The result:** SCR-native-7B − R3(a)-7B = +0.026 [−0.012, +0.062], one-sided p 0.095, Holm p 0.19. **H3 fails.**
- **Closure** toward R1 is 0.29 [−0.20, 0.77].
- SCR-native-7B − SCR-native-3B = +0.036 [−0.024, +0.105], descriptive.
- **Why this is weak evidence either way.**
  - 7B has native scores on PIE val (239 tracks) only. The pre-registered C selection is undefined there, because one val clip has no crossers, and it fell back to the most shrunk reader (SC-01).
  - The post hoc refits (C 100, C 1) are *worse*: 0.646–0.650, with H3 at −0.04.
  - The test-cross-fitted reader, which has valid CV, reaches only 0.577.
- **What can be said:** a linear reader on 7B's five native scores does not recover the readout loss on this data. The scene scores rank well (AUC 0.91–0.93), but combined linearly they do not predict crossing better than R3(a).
- Fitting on PIE train (GPU option i) would remove the val-size problem.

## Step D: JAAD transfer with a native-anchored probe

**Anchored probes** (PIE train; λ chosen on PIE val):

| Cue | λ selected | Val AUC: anchored / native / frozen probe | a (weight on native s) | ‖β‖ |
|---|---|---|---|---|
| walking | 1000 (grid top, SC-03) | 0.861 / 0.803 / 0.855 | 0.89 | 0.21 |
| signal | 1000 (grid top) | 0.885 / 0.847 / 0.883 | 1.13 | 0.31 |
| crosswalk | 278 | 0.933 / 0.801 / 0.940 | 1.65 | 0.54 |

**Per cue:**

| Cue | Data | Anchored | Native | Frozen probe | Anchored − native | Anchored − probe | Yes-rate: anchored / probe / native (prevalence) |
|---|---|---|---|---|---|---|---|
| walking | JAAD | **0.899** | 0.863 | 0.890 | **+0.036 [+0.012, +0.062]** | +0.009 [+0.000, +0.022] | 70% / 71% / 87% (78%) |
| signal | JAAD | 0.537 | 0.507 | 0.528 | +0.031 [−0.123, +0.129] | +0.010 | 10% / 16% / 1% (11%) |
| crosswalk | JAAD | 0.741 | **0.790** | 0.673 | −0.048 [−0.110, +0.008] | **+0.068 [+0.020, +0.118]** | **17%** / 12% / 62% (63%) |
| walking | PIE test | 0.862 | 0.771 | 0.862 | +0.091 | +0.000 | 23% / 26% / 67% (31%) |
| signal | PIE test | 0.936 | 0.841 | 0.938 | +0.095 | −0.002 | 79% / 76% / 50% (75%) |
| crosswalk | PIE test | 0.950 | 0.882 | 0.949 | +0.069 | +0.001 | 78% / 77% / 79% (76%) |

- **On PIE, anchoring costs nothing:** the anchored probe equals the frozen probe on every cue.
- **On JAAD it recovers part of the crosswalk loss:** +0.068 over the frozen probe. But it is still 0.048 below native, and it still almost never says yes (17% against 63%).
- Figure 2 shows the λ curve. JAAD crosswalk AUC rises steadily with λ and never reaches native within the grid.

**Crossing readers on JAAD test** (all PIE-fitted, applied unchanged):

| Reader | AUC [95% CI] |
|---|---|
| R1 (true cues) | 0.745 [0.658, 0.829] |
| R3(a)-3B | 0.665 [0.546, 0.780] |
| **SCR-native-3B** | **0.655** [0.552, 0.753] |
| R4(a)-3B | 0.632 |
| R0-C2-3B | 0.630 [0.537, 0.723] |
| R3(a)-7B / R0-C2-7B | 0.627 / 0.613 |
| **SCR-anchored-3B** | **0.599** [0.497, 0.703] |
| SCR-probe-all-3B | 0.574 |
| SCR-native-7B | 0.571 [0.449, 0.680] |
| **SCR-probe-3B** | **0.562** [0.449, 0.671] |
| G | 0.486 |

- **Family F2, H4:** SCR-anchored-3B − SCR-native-3B = −0.056 [**−0.119**, +0.004]. The lower bound is below −0.03, so **H4 fails**.
- SCR-anchored-3B − SCR-probe-3B = **+0.036 [+0.003, +0.073]**: anchoring helps relative to the unanchored probe.
- SCR-probe-3B − SCR-native-3B = −0.093 [−0.170, −0.021].
- On PIE test, SCR-anchored-3B − SCR-native-3B = +0.090 [+0.027, +0.152] (descriptive, as expected).

## Step E: small pedestrians (AUC by box-height tercile)

| PIE test | small (n 169, 50 crossers) | mid (209, 33) | large (316, 114) |
|---|---|---|---|
| G | 0.947 | 0.926 | 0.908 |
| R1 | 0.698 | 0.754 | 0.813 |
| SCR-probe-3B | **0.650** | 0.708 | **0.843** |
| SCR-anchored-3B | 0.654 | 0.706 | 0.853 |
| SCR-native-3B | 0.506 | 0.647 | 0.759 |
| R0-C2-3B | 0.637 | 0.626 | 0.565 |
| R3(a)-3B | 0.534 | 0.526 | 0.697 |
| SCR-native-7B | 0.564 | 0.590 | 0.794 |
| R0-C2-7B | **0.792** | 0.649 | 0.663 |
| R3(a)-7B | 0.499 | 0.593 | 0.779 |

| JAAD test (edges 122 / 179 px from JAAD val) | small (52, 32) | mid (57, 36) | large (97, 64) |
|---|---|---|---|
| R1 | 0.581 | 0.711 | 0.833 |
| SCR-native-3B | 0.523 | 0.634 | 0.724 |
| SCR-anchored-3B | 0.478 | 0.657 | 0.637 |
| SCR-probe-3B | 0.459 | 0.620 | 0.583 |
| R0-C2-3B | 0.509 | 0.689 | 0.660 |
| R0-C2-7B | 0.306 | 0.569 | 0.792 |

- **On PIE, the soft-cue gain over the direct prompt sits in large pedestrians** (0.843 against 0.565). For small pedestrians, SCR-probe-3B and R0-C2-3B are about equal (0.650 against 0.637).
- The 3B probe still helps small pedestrians relative to native scores: 0.650 against 0.506.
- **On JAAD, every cue-based reader is near chance for small pedestrians,** including R1 (0.581).

## Figures

- **Figure 1** (`outputs/fig1_scr_auc.png`): crossing AUC, full and phase-stratified, for G, R0-C2, R4(a), R3(a), SCR-native, SCR-probe (3B) and R1, for both models.
- **Figure 2** (`outputs/fig2_jaad_lambda.png`): anchored-probe AUC on JAAD (and PIE val) against λ for each cue, with native and frozen probe on JAAD as reference lines and the val-selected λ marked.

## Decision rows (pre-registered table)

| Row | Status |
|---|---|
| H1 (and H2) hold → "the soft-cue route beats asking the VLM directly, even with the phase artefact controlled" | **Only partly.** H1 holds and H2 fails. The phase control failed its sanity check (SC-02), so "even with the phase artefact controlled" is **not** supported. Supportable: *on PIE with 3B, a soft reader on probe scores beats the direct prompt (+0.160 full; +0.222 within position bins) and closes 91% of the gap to true cues.* It does not replicate on 7B |
| H3 holds → "scale moves the failure to the readout; a soft reader on the model's own scores repairs it" | **Not supported** (H3 fails; 7B evidence limited by the val-only fit, SC-01) |
| H4 holds → "anchoring preserves transfer" | **Not supported** |
| H1 fails under phase control | Not triggered as computed. Because the stratified control is invalid, true phase matching is still needed |
| H4 fails → the repair is PIE-specific | **Triggered.** State it as a limitation: anchoring narrows the JAAD loss (+0.036 over the unanchored probe) but stays below native scores (−0.056) |

## Addendum: speed-free geometry and the phase-matched follow-up (post hoc, SC-04 and SC-05)

- **G6 (box only, no speed) does not drop within phase bins either:** 0.871 full, 0.899 stratified. Speed only goes from 0.889 to 0.949. So SC-02 is not explained by speed.
- **SCR-probe-3B trails G6 by about 0.10:** −0.109 [−0.174, −0.059] full and −0.095 [−0.157, −0.036] stratified. G adds +0.06 over G6.
- **On the true phase-matched windows (VLM-free readers only so far):**

  | Reader | S1 test | Phase-matched |
  |---|---|---|
  | G | 0.931 | 0.756 |
  | G6 | 0.871 | 0.702 |
  | Speed only | 0.889 | 0.823 |
  | R1 | 0.777 | 0.729 |

  The phase artefact sits mainly in the box features.
- The VLM passes on the 494 re-windowed non-crossers are pre-registered in `prereg_scr_pm.md`.

## GPU follow-ups (costed before approval)

Costs come from per-pass times logged in earlier runs on Kaggle T4.

1. **7B perception on PIE train (fit SCR-native-7B on train).**
   - Passes: 843 tracks × 5 cues × 2 orders = **8,430 passes**.
   - Measured 7B time per pass at the frozen views: person crop 0.82–0.86 s; full frame 7.84–7.86 s (T7-D3). That is about 50.5 s per track.
   - The T7-D3 kernels ran about 4,620 passes in 7.0–7.6 kernel-hours, so kernel-hours ≈ summed pass time.
   - **Estimate: about 12 GPU-h.** That is **over the 6 GPU-h flag**. It would run as 3 kernels of about 4 h across accounts.
   - It fixes the val-size problem behind SC-01, so it would give H2 and H3 a fair test.
2. **True phase-matched re-sampling (3B).**
   - Crossers keep their S1 windows. The **497 non-crossers** get re-sampled windows.
   - Per window: perception at the frozen 3B views (10 passes, about 34 s), probe state passes (5, about 16 s) and R0-C2 (2, about 12 s), so about 63 s. Adding C1 makes it about 75 s.
   - **Estimate: about 9–10 GPU-h of pass time**, or about 5 h wall-clock if it runs on 2×T4 as the probe run did (3.1 h of pass time in 1.84 kernel-hours). Frame and crop extraction for the new windows comes on top.
   - This is more than the 2–3 GPU-h in the brief.
   - It is the only test that can settle H1's interpretation (SC-02).

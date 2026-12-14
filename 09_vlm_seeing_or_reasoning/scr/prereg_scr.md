# Soft-cue route (SCR): pre-registration

**Study:** "Seeing or Reasoning?" on Qwen2.5-VL. Models are frozen: 3B rev 6628554, 7B rev cc594898.
**Status when written:** no SCR result has been computed on PIE test or JAAD test. This file, `frozen_scr.json` and `freeze_scr.py` are committed before `scr_analysis.py` runs. `freeze_scr.py` reads only three things: the S1 window positions with the PIE test crossing labels (for the phase-bin edges and per-bin class counts), the JAAD val box heights (for tercile edges), and the sha256 of each input.
**Deviations:** SC-01, SC-02, … in `deviations_scr.md`.
**No new GPU passes.** Everything below uses existing outputs only.

## 0. What has already been seen (honesty)

- §21.6 (probe study A3) already reported a learned reader on PIE test:
  - with probe *probabilities*: 0.737;
  - with native probabilities: 0.676;
  - the difference: +0.061 [+0.025, +0.106];
  - R1 minus the probe reader: +0.040 (n.s.).
- SCR-probe-3B and SCR-native-3B differ from those readers only in using logit-scale inputs. **Step A for the 3B variants is therefore descriptive confirmation, not a new test.**
- §16 and the Phase 2b audit already reported that G falls from 0.931 to 0.756 on a phase-matched sample.
- **The new confirmatory tests are H1–H3 (family F1) and H4 (family F2).** No SCR reader has been scored before under phase control, on 7B, or with an anchored probe on JAAD.

## 1. The SCR reader (fixed design)

- **Model:** StandardScaler, then L2 logistic regression (`seeing_or_reasoning/src/stageB.fit_lr_grouped`).
  - C is chosen from logspace(−3, 2, 11) by GroupKFold(5) on clips, scored by ROC-AUC, taking the first maximum (the smallest C on ties).
  - Rows are sorted by (clip, track_id). There is an intercept.
- **Inputs:** five logit-scale cue scores, in the order walking, signal, crosswalk, looking, intersection. No binarisation and no sentences.
  - **Probe probability:** logit(p), with p clipped to [1e-6, 1 − 1e-6].
  - **Native score:** s = logP(Yes) − logP(No), averaged over the YN and NY orders, at the model's frozen view.
    - 3B views come from `frozen_probe.json`: walking person, looking person, crosswalk full, signal scene, intersection full.
    - 7B views come from `frozen_7b.json`: walking person, looking person, crosswalk full, signal full, intersection full.

| Variant | Cue scores | Fitted on |
|---|---|---|
| **SCR-probe-3B** (primary) | Probe for walking, signal and crosswalk (frozen primaries, logit); native s for looking and intersection | PIE train (843). Train probe inputs are cross-fitted as in A3: 5 clip-grouped folds, frozen combination and C, scaler+PCA refitted per fold. They must reproduce `probe/outputs/stage6/oof_probe_train.csv` |
| SCR-probe-all-3B (secondary) | Probe for all 5 cues (looking and intersection use their frozen secondary probes, Q36 static) | PIE train, cross-fitted the same way |
| **SCR-native-3B** | 3B native s for all 5 cues | PIE train |
| **SCR-native-7B** | 7B native s for all 5 cues (frozen 7B views) | **PIE val (239 tracks, 11 clips)**. 7B has no train scores |
| SCR-native-7B-cf (secondary) | Same | Cross-fitted on PIE test: 5 clip-grouped outer folds, with C chosen by inner GroupKFold(5) on each outer training part. Labelled **"test cross-fitted"** |

**Applied unchanged** to PIE test, and to JAAD test with JAAD's own native scores (3B or 7B) and the frozen probe's JAAD outputs. There is no refitting on any test set.

**Reference rows** come from the frozen prediction files; columns are listed in `frozen_scr.json`.
- R0-C2: direct prompt, speed off.
- R0-C1: speed on. **Flagged as leakage-prone**: the speed sentence carries ego-vehicle information.
- R4(a): the frozen primary, speed on. R4(a) with speed off is shown as an extra line.
- R3(a), R1 (true cues) and G.
- For 3B, the A3 readers are rebuilt and must reproduce §21.6: 0.737 and 0.676 on PIE.

**Coefficients.** Each reader's standardised and raw-scale coefficients are reported.
- **Data direction** is sign(AUC(true cue → crossing) − 0.5) on the reader's fitting set. The true-cue columns are walking, signal_S, crosswalk_C, looking and intersection.
- The univariate direction of the input score on the fitting set is also reported.
- A coefficient whose sign disagrees with the data direction is flagged.

## 2. Step A: full PIE test (descriptive confirmation for 3B)

AUC with clip-bootstrap 95% CI (B = 2,000, seed 0, using the same draws as §21) for every variant and reference.

**Paired differences, each with CI:**
- SCR-probe-3B − R0-C2-3B;
- SCR-probe-3B − SCR-native-3B;
- R1 − SCR-probe-3B, with closure toward the oracle, i.e. (SCR-probe-3B − R3(a)) / (R1 − R3(a));
- SCR-probe-3B − R3(a)-3B;
- SCR-native-7B − R0-C2-7B, SCR-native-7B − R3(a)-7B, and R1 − SCR-native-7B.

## 3. Step B: phase-controlled PIE test (NEW, confirmatory)

**Phase position:** (f1 − track_start) / (track_end − track_start + 1) of each test track's S1 window. This is the Phase 2b definition, and the values reproduce its quintile edges exactly.

**Bins:** 5 bins at the quintiles of the pooled test positions. Edges: 0.4038, 0.6434, 0.7583, 0.8475. They are fixed in `frozen_scr.json` from positions only.

| Bin | Crossers | Non-crossers | Qualifies (≥5 of each) |
|---|---|---|---|
| 0 | 100 | 39 | yes |
| 1 | 44 | 95 | yes |
| 2 | 32 | 106 | yes |
| 3 | 16 | 123 | yes |
| 4 | 5 | 134 | yes (exactly 5 crossers) |

**Phase-stratified AUC.**
- Definition: concordant crosser × non-crosser pairs inside the same qualifying bin (ties count ½), divided by all such pairs.
- This equals the within-bin AUCs averaged with weights n_pos × n_neg.
- **Bootstrap:** the same clip draws, with each track keeping its bin. A bin missing a class in a draw contributes no pairs.

**Reported** for SCR-probe-3B, SCR-native-3B, SCR-native-7B, SCR-probe-all-3B and SCR-native-7B-cf, and for R0-C2 (3B, 7B), R0-C1, R4(a), R3(a) (3B, 7B), R1 and G.
**Sanity check:** G should drop a lot relative to its full-test AUC (0.931 → 0.756 on the phase-matched sample).

**Family F1 (Holm, α = 0.05, one-sided p = (1 + #{Δ* ≤ 0}) / (B + 1)):**
- **H1:** SCR-probe-3B − R0-C2-3B > 0, phase-stratified.
- **H2:** SCR-native-7B − R0-C2-7B > 0, phase-stratified.
- **H3:** see §4.

**Also reported in F1, but not decisive:** SCR-probe-3B − G, phase-stratified. It is two-sided (CI and two-sided p) and is not in the Holm set. As a sensitivity line, Holm is also shown with m = 4.

## 4. Step C: 7B readout repair (NEW, confirmatory, F1)

- **H3:** SCR-native-7B − R3(a)-7B > 0 on the full PIE test.
- **Closure** = (SCR-native-7B − R3(a)-7B) / (R1 − R3(a)-7B), with a bootstrap CI.
- SCR-native-7B − SCR-native-3B is reported descriptively.

## 5. Step D: JAAD transfer with a native-anchored probe (NEW, confirmatory, F2)

**Anchored probe, per cue (walking, signal, crosswalk), PIE train only.**
- **Model:** logit p = a·s_native + b + βᵀ·PC.
  - PC is the frozen probe's 256 PCA components (frozen scaler + PCA on the frozen combination).
  - s_native is the 3B native score for that cue.
- **Objective:** Σ logloss + (λ/2)‖β‖². a and b are **unpenalised**; L-BFGS-B (scipy).
- **λ grid:** logspace(−2, 3, 10). For reference, the frozen probe without anchor corresponds to λ = 1/C ≈ 316.
- **Selection:** the model is fitted on all of PIE train for each λ, and λ is chosen by **PIE val AUC**, with ties going to the larger λ. **JAAD is never used to choose λ.** The full λ curve on JAAD test is reported as a descriptive robustness plot (Figure 2).
- **Validity check:** the frozen probe's own LR, applied to the recomputed PCs, must reproduce the stored test and JAAD primary predictions.

**Per-cue evaluation (JAAD test, and PIE test as a descriptive check):**
- AUC of the anchored probe, native and frozen probe, with paired differences.
- Yes-rate against prevalence: p > 0.5 for the probes, s > 0 for native.

**SCR-anchored-3B.**
- The SCR reader is fitted on PIE train. Its walking, signal and crosswalk inputs are the logit of cross-fitted anchored-probe probabilities: the same folds as A3, scaler+PCA refitted per fold, at the selected λ. Looking and intersection use native s.
- It is applied with no refitting to PIE test and JAAD test, using anchored probes fitted on all of PIE train.
- It is compared with SCR-native-3B and SCR-probe-3B, both PIE-fitted and applied unchanged.

**Family F2 (non-inferiority, single test):**
- **H4:** on JAAD test, SCR-anchored-3B − SCR-native-3B has a **lower 95% bound** (2.5th percentile of the JAAD clip bootstrap: B = 2,000, seed 0, 93 clips) **> −0.03**.
- Also reported on PIE test: SCR-anchored-3B − SCR-native-3B (descriptive; expected > 0).

## 6. Step E: small pedestrians and figures (descriptive)

- **AUC by box-height tercile** for every SCR variant and reference.
  - PIE test uses the frozen `tercile` column.
  - JAAD test uses tercile edges from JAAD val box heights (122.0 and 179.0 px), as in probe A4.5.
- **Figure 1:** AUC, full and phase-stratified, for G, R0-C2, R4(a), R3(a), SCR-native, SCR-probe (3B only) and R1, shown for 3B and 7B with CIs.
- **Figure 2:** the JAAD λ curve. Anchored-probe AUC against λ for each cue, with native and frozen probe as horizontal lines, and the val-selected λ marked.

## 7. Decision table

| Result | Paper claim |
|---|---|
| H1 (and H2) hold | **The soft-cue route beats asking the VLM directly, even with the phase artefact controlled.** This is the main repair claim |
| H3 holds | **Scale moves the failure to the readout,** and a soft reader on the model's own scores repairs it, with no probe needed |
| H4 holds | **Anchoring the probe to the model's own concept preserves transfer;** the repair survives JAAD |
| H1 fails under phase control | The SCR gain on full test is largely the phase artefact. Report this and drop the repair-beats-VLM claim |
| H4 fails | The repair is PIE-specific; state it as a limitation |

"Holds" means Holm-adjusted one-sided p < 0.05 in F1, and the non-inferiority bound met for H4.

## 8. Outputs and stopping

- `scr/results_scr.md` covers Steps A–E, F1 and F2, the coefficients, both figures, the decision rows and the deviations.
- `scr/outputs/scr_results.json` holds the results, and `scr/outputs/predictions_*.csv` the per-track scores.
- **Stop after the CPU steps and report.** The GPU follow-ups need approval:
  1. 7B perception on PIE train, to fit SCR-native-7B on train;
  2. true phase-matched re-sampling with new 3B passes.

  The report gives a cost estimate for each, measured from earlier runs' logged throughput.

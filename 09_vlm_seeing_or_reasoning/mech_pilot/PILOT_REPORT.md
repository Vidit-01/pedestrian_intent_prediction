# Pilot report: temporal cue localization and causal pathways in Qwen2.5-VL-3B

**Date:** 14 Dec 2026. **Model:** `Qwen/Qwen2.5-VL-3B-Instruct` at revision `66285546d2b821cf421d4f5eb2576359d3770cd3`, fp16, frozen.
**Data:** PIE S1 windows (16 frames, 672 px, red box on the target) from the "Seeing or Reasoning?" study's splits.
**Compute:** 9.63 GPU-h on 2 × T4 (Kaggle), within the 10–20 GPU-h budget; see `GPU_USAGE.md`.

The design was frozen in `EXPERIMENT_CONFIG.md` before any GPU result existed. Five deviations (MP-01 to MP-05) are logged in `deviations_mech.md` and summarised in section 7. Every layer and site computed is in `results/`; the figures show all of them, not only the best ones.

---

## 1. Short version

- **No temporal localization.** Each cue is about as decodable from one 2-frame temporal group as from any other, and pooling all 8 groups is as good as or better than any single group. Static cues (crosswalk, signal, intersection) are decodable at AUC 0.76–0.85 already at the LM input (layer 0), from the *person* tokens. Walking reaches 0.73 there.
- **No reliable dynamic-vs-static difference.** The two pre-specified contrasts are not significant (Holm p = 0.17 and 0.84). Their CIs are wide (11 val clips), so this is unresolved, not a demonstrated absence.
- **Text cue pathway: clear, reproducible causal sites.** The cue word's own position carries the effect of an injected cue sentence up to layer 8–18 (test recovery 0.77–0.99, all 5 cues confirmed). The effect is identical with an unrelated video, so this path does not depend on the video. The answer position takes over from about layer 26–28.
- **Visual pathway: causal but small.** Restoring the clean *person* tokens at layer 2 restores the crossing score in a same-clip person-swap experiment (test recovery 0.95, random-location control ≈ 0; confirmed). But the swap moves the crossing score by only 0.03 logits, and on test that shift is not specific to swapping in a person with the opposite walking label.
- **Steering at that site moves the cue report, not the prediction's accuracy.** Adding the train-set walking mean-difference direction at person@2 (α\* = 0.5) shifts the walking report by +0.79 / −0.43 logits and the crossing score by +0.13 / −0.09 logits, well beyond random directions. Neither walking AUC nor crossing AUC improves. Unrelated cue reports move 3–5 × more than under random directions.
- **Recommendation:** do not expand the full mechanistic study to Qwen-7B and InternVL-8B. At most, run one narrow check on Qwen-7B (person@2 patching and steering with a stronger visual corruption, about 3 GPU-h) before deciding anything larger (section 9).

---

## 2. Methodology

Full details are in `EXPERIMENT_CONFIG.md`.

**Token layout.** Qwen2.5-VL merges each pair of frames into one temporal group, so 16 frames become **8 temporal groups** (t = 0..7) on a 28 × 48 grid: 2,712 prefix positions. There is no per-frame resolution in the token sequence.

- **person (t)** = grid cells under the target's box (dilated by 1 cell) in group t.
- **scene (t)** = all other cells in group t.
- **_pool** = mean over the 8 groups.
- **final_own / final_cross** = last prompt position of the cue's own yes/no question, or of the crossing question.
- **Layers:** l = 0 is the LM input; l = 1..36 are the decoder block outputs.

**Split pass.** One cached prefill over the video, then each prompt as a continuation; hooks capture, patch or add at any (layer, position set). The smoke gate validated this (section 3).

**A: representational localization.** For each cue (walking, looking, crosswalk, signal, intersection) at 759 locations (37 layers × person_t, scene_t, pools, final positions, plus the 8-group person concatenation), a linear probe is fitted. Probe: StandardScaler → PCA(256) → L2 logistic regression.

- C is chosen by grouped 5-fold CV over clips on **train** (843 tracks, 23 clips), and the probe is evaluated on **val** (239 tracks, 11 clips) with a clip-bootstrap 95% CI.
- **Control:** labels permuted within clip.
- **Decodable** = CI lower bound > 0.5 and AUC ≥ shuffle + 0.05.
- **Peaks** are chosen by train CV, not val.
- **Pre-specified contrasts:** D1 (person − scene, dynamic − static) and D2 (8-group concatenation gain, dynamic − static), Holm-corrected.

**B1: text-cue patching.** A minimal-pair cue sentence is inserted before the crossing question: present ("The pedestrian is walking.") vs absent ("… standing."), differing in exactly one token.

- Clean activations are patched into the corrupted run at the cue word, the sentence, the positions after it, or the final position, at every even layer.
- **Controls:** pre-word position and sham (both must give exactly 0); random-donor (another track's video, same text); complete patch.
- **Recovery** R = mean(s_patch − s_corr) / mean(s_clean − s_corr).
- **Data:** 48 val tracks for site discovery, then the frozen sites confirmed on 40 test tracks (19 clips), Holm-corrected.

**B2: visual person-swap patching.** In each recipient's video, the target's box region is replaced in every frame by a **same-clip** pedestrian with the **opposite walking label** (corrupted), by its own crop resampled the same way (clean), or by a same-label pedestrian (label control).

- Clean activations are patched at person@l, scene@l, person_t@l and final@l.
- **Controls:** random-location (scene cells, same count); random-donor (the same-label control's person tokens); sham; complete patch at l = 0, which must reproduce clean.
- **σ-signed recovery:** σ = +1 for walking recipients.
- **Data:** 40 val pairs (10 clips) for discovery; 30 test pairs (18 clips) for confirmation.

**C: steering.** Only run because a site was confirmed.

- **Site:** B2 person@2. **Directions:** the train-only walking mean difference (md) and probe weight (lr) of A's person_pool probe at layer 2, unit-normalised; 3 Gaussian random directions as controls.
- **Steering:** ±α · r̄ is added to every person token at layer 2 (r̄ = 111.7, the mean token norm over 10 train tracks).
- **α\*:** chosen on 60 val tracks by the frozen rule = 0.5 (MP-05).
- **Test:** 80 tracks; readouts are all 5 cue reports and the crossing prediction, both answer orders.

**Scores** are log P(Yes) − log P(No) at the answer position, averaged over the two option orders unless stated.

---

## 3. Execution and technical validity

| Check | Result |
|---|---|
| Split pass = frozen full pass (8 val tracks) | max \|Δs\| 0.008 (≤ 0.02 ✓) |
| Full pass = the study's cached val crossing scores | 0.005 ✓ |
| Capture hooks neutral; prefill from embeddings = pixels | 0.0, 0.0 ✓ |
| Temporal mapping (graying frames 6–7 changes only group 3) | off-group change 0.0; on-group ≥ 46.6 ✓ |
| B1 patch identities (complete, pre-word, final@36) | 0.0 ✓ (and 0.0 on every val and test track) |
| B2 identities | sham 0.0 ✓; complete patch at l = 0 reproduces clean exactly on every val and test pair ✓ (MP-01 replaced the infeasible l = 18 check) |
| Determinism | smoke: exact. A re-extraction: scores within 0.0098 logits, pooled fp16 states within 2.2 (norm ≈ 100). C: the unsteered test scores of the two C runs agree exactly (0.0) |
| Non-finite outputs | 2 tracks NaN in fp16 (5_1_1746 val, 3_12_795 test). A recovered them with an fp32-vision retry (4 tracks retried); B1 and C exclude them (MP-03, MP-05) |
| Run failures | none; all kernels exited 0 |

**Statistical power (limiting).**

- Val has only **11 clips** and test **18–19**. Clip-bootstrap CIs on val AUC are ±0.05–0.15.
- B2 has 40 val and 30 test pairs.
- Labels are mostly constant within a clip for the static cues. The within-clip shuffle therefore keeps a clip-level signal: its null AUC is 0.48–0.66, not 0.5, so the "decodable" margin is judged against it.

---

## 4. Results: A (where each cue is decodable)

Figures: `figures/A_layer_profiles.png`, `A_temporal_heatmaps.png`, `A_temporal_vs_pooled.png`. Full grid: `results/a_probe_grid.csv`.

### 4.1 Where each cue is most decodable

| Cue | Peak location (train CV) | Val AUC [95% CI] | Shuffle null at peak (mean / max of 20) | Same location at l = 0 | Model's own yes/no answer, val AUC |
|---|---|---|---|---|---|
| walking | final_own, l = 25 | 0.759 [0.610, 0.838] | 0.605 / 0.692 | 0.500 | 0.655 [0.553, 0.706] |
| looking | final_own, l = 18 | 0.593 [0.518, 0.676] | 0.481 / 0.583 | 0.500 | 0.565 [0.496, 0.658] |
| crosswalk | person_pool, l = 23 | 0.879 [0.820, 0.931] | 0.615 / 0.700 | 0.851 | 0.801 [0.702, 0.884] |
| signal | final_own, l = 30 | 0.937 [0.900, 0.970] | 0.657 / 0.755 | 0.500 | 0.791 [0.703, 0.881] |
| intersection | scene t = 7, l = 17 | 0.838 [0.736, 0.918] | 0.593 / 0.720 | 0.841 | 0.850 [0.777, 0.909] |

The final positions are 0.5 at l = 0 by construction, because the last prompt token's embedding does not depend on the video.

### 4.2 Best location within each token group (val AUC)

| Cue | person, one group | scene, one group | person pooled | scene pooled | person, 8 groups concat. | final_own | final_cross |
|---|---|---|---|---|---|---|---|
| walking | l=36 t=6: 0.736 | l=34 t=7: 0.705 | l=17: 0.733 | l=34: 0.723 | l=14: 0.679 | l=25: 0.759 | l=24: 0.768 |
| looking | l=20 t=5: 0.656 | l=22 t=5: 0.571 | l=25: 0.638 | l=18: 0.496 | l=12: 0.573 | l=18: 0.593 | l=33: 0.639 |
| crosswalk | l=19 t=5: 0.868 | l=33 t=7: 0.923 | l=23: 0.879 | l=34: 0.941 | l=24: 0.862 | l=21: 0.905 | l=23: 0.910 |
| signal | l=36 t=6: 0.862 | l=36 t=6: 0.948 | l=34: 0.861 | l=34: 0.931 | l=36: 0.882 | l=30: 0.937 | l=21: 0.920 |
| intersection | l=17 t=7: 0.791 | l=17 t=7: 0.838 | l=1: 0.764 | l=17: 0.840 | l=2: 0.778 | l=4: 0.810 | l=6: 0.821 |

### 4.3 How widespread decodability is

| Cue | Decodable locations | of which at l = 0 |
|---|---|---|
| walking | 724 / 759 | 19 / 21 |
| looking | 302 / 759 | 7 / 21 |
| crosswalk, signal, intersection | 757 / 759 each | 19 / 21 |

### 4.4 Pre-specified contrasts (dynamic = walking, looking; static = the other three)

| Contrast | Estimate [95% CI] | Holm p |
|---|---|---|
| D1: (person − scene pooled AUC), dynamic − static | 0.072 [−0.026, 0.153] | 0.172 |
| D2: (8-group concatenation − person pooled), dynamic − static | −0.021 [−0.053, 0.026] | 0.837 |

D3 (descriptive): train-CV peak layer of person_pool is walking 17, looking 25, crosswalk 23, signal 34, intersection 1.

### 4.5 Reading

- **Decodable almost everywhere, from the start.** Static cues are as decodable from the *person* tokens as from the scene tokens. This is expected from the vision encoder's full-frame attention within each temporal group and from clip-level labels, so "which tokens carry the cue" cannot be read off these probes.
- **Walking is the only cue that improves with depth**, from 0.73 at l = 0 to 0.76–0.77 at the final positions around l = 24, but the CIs overlap.
- **Probes exceed the model's own answers.** The walking probe at the final position (0.76) beats the model's own walking answer (0.66), but the CIs overlap.
- **The time axis carries no recoverable structure.** The 8-group concatenation never beats the pooled mean (D2), and single groups do not beat the pool.

---

## 5. Results: B (activation patching)

Figures: `figures/B1_recovery_{val,test}.png`, `B2_recovery_{val,test}.png`, `B2_temporal_groups_val.png`. Tables: `results/b{1,2}_{val,test}*.{json,csv}`.

### 5.1 B1: text cue sentence

**Effect of the sentence on the crossing score.** Δ is clean − corrupted, in logits, test, 40 tracks, 19 clips.

| Cue | Δ, val | Δ, test |
|---|---|---|
| walking | +0.225 | +0.25 [0.23, 0.27] |
| looking | −0.168 | −0.19 [−0.21, −0.17] |
| crosswalk | −0.039 | −0.02 [−0.04, −0.00] |
| signal | −0.069 | −0.07 [−0.10, −0.04] |
| intersection | −0.070 | −0.06 [−0.08, −0.05] |

All are non-zero, but they are small: the largest is a quarter of a logit. Saying the pedestrian is *watching the car* lowers the crossing score, and so do the three static cues.

**Pattern on val (all positions and layers).**

- Patching the cue word alone recovers about 100% up to l ≈ 16–18, then drops.
- The positions after the sentence peak at l = 20–24.
- The final position reaches ≥ 0.8 from l ≈ 28.
- At the word position, a random-video donor gives the same recovery as the clean run.

**Frozen test sites.** Confirmed means Holm p < 0.05 and the (rec − random-donor) lower bound > −0.1.

| Cue | Site | Test recovery [95% CI] | Random-donor recovery | rec − donor [95% CI] | Holm p | Confirmed |
|---|---|---|---|---|---|---|
| walking | word@18 | 0.85 [0.81, 0.88] | 0.85 | −0.00 [−0.06, 0.05] | 0.005 | **yes** |
| looking | word@16 | 0.77 [0.72, 0.82] | 0.77 | −0.00 [−0.05, 0.04] | 0.005 | **yes** |
| crosswalk | word@16 | 0.91 [0.57, 3.23] | 0.85 | 0.06 [−0.00, 0.57] | 0.012 | **yes** |
| signal | word@8 | 0.79 [0.53, 0.92] | 0.79 | −0.01 [−0.03, 0.02] | 0.005 | **yes** |
| intersection | word@8 | 0.99 [0.93, 1.06] | 0.98 | 0.01 [0.00, 0.02] | 0.005 | **yes** |
| walking | final@28 | 0.80 [0.79, 0.82] | 0.79 | 0.01 [−0.27, 0.31] | 0.005 | no |
| looking | final@28 | 0.89 [0.87, 0.91] | 0.92 | −0.03 [−0.63, 0.42] | 0.005 | no |
| crosswalk | final@26 | 0.75 [0.46, 2.94] | 0.73 | 0.02 [−1.60, 2.22] | 0.012 | no |
| signal | final@28 | 0.57 [0.39, 0.66] | 0.63 | −0.06 [−1.75, 1.53] | 0.005 | no |
| intersection | final@28 | 0.84 [0.81, 0.88] | 0.88 | −0.04 [−1.32, 1.21] | 0.005 | no |

- **Final sites** recover strongly and significantly but fail the donor criterion only through imprecision. The random donor's final state also carries that donor's own video evidence, which makes the difference CI very wide. The point estimates match.
- **Crosswalk** CIs are wide because its Δ is tiny (0.02 logits), so the recovery ratio is unstable.

### 5.2 B2: visual person swap (same clip, opposite walking label)

**Corruption effect** (σ-signed, logits).

| Readout | Split | Effect E | Label specificity (E − same-label control) | Status |
|---|---|---|---|---|
| crossing | val | 0.042 [0.010, 0.077] | 0.024 [−0.016, 0.059] | effective |
| crossing | test | 0.029 [0.007, 0.049] | 0.001 [−0.029, 0.030] | effective, not label-specific |
| walking | val | 0.063 [−0.009, 0.125] | — | not effective → no sites frozen |
| walking | test | 0.098 [0.037, 0.161] | 0.068 [0.008, 0.129] | descriptive only |

The swap changes the person tokens by about 10–14% of their norm (scene tokens by about 3%). A same-label swap changes them as much.

**Val, crossing readout (all sites).**

- person@l recovers about 1.0 for every l ≤ 16, then 0.72 at l = 20 and 0.16 at l = 24.
- person@2: 1.07 [0.85, 1.62]; random location −0.01; rec − random location lower bound 0.88.
- scene@18: 0.38 [0.17, 0.87].
- final@l rises from l = 28 (0.83 [0.69, 0.93]).
- **Single temporal groups (person_t):** the later groups t = 4, 5, 7 recover the most (0.40–0.66); the rest are lower. All are about 0 by l = 24. The information is spread over groups with a mild late-frame tilt, not localized in one group.

**Test confirmation** (crossing readout; one-sided 90% lower bounds; Holm over the 3 frozen sites).

| Site | Recovery | Lower bound | rec − random-location lower bound | Holm p | Confirmed |
|---|---|---|---|---|---|
| person@2 | 0.95 | 0.69 | 0.66 | 0.013 | **yes** |
| final@28 | 0.85 | 0.70 | n/a (MP-02) | 0.013 | **yes** |
| scene@18 | −0.19 | −0.83 | −2.17 | 0.98 | no (random location recovers 0.88 there) |

Descriptive, walking readout on test: person@2 recovery 0.93 [0.69, 1.02] (random donor 0.67); final@28 0.80.

### 5.3 Do probe peaks and causal sites coincide?

`results/a_b2_coincidence.json`.

- **Correlation across layers.** Spearman between the B2 person@l recovery and A's walking person_pool AUC is 0.46 (p = 0.050) for the crossing readout and 0.45 for the walking readout.
- **Peak layers:** 2 (patching) vs 18 (probe). They are **not** within 4 layers, so they do not coincide by the frozen rule.
- **Projection onto the walking probe direction.** The swap's projection is 0.01–0.04, against a between-track spread of 0.5–0.9, and has the expected sign in only 55–67% of pairs. The opposite-label swap barely moves the representation along the probe's walking axis.

---

## 6. Results: C (steering at person@2)

Figure: `figures/C_steering_test.png`. Tables: `results/c_test.{json,csv}` (α\* = 0.5, primary), `results/c_test_alpha2.*` (α = 2, secondary), `results/c_alpha_val.json`.

**α selection on val** (59 finite tracks; mean intended walking shift, average of both signs):

| α | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|
| md | 0.28 | **0.61** | 0.55 | 0.09 |
| lr | 0.03 | 0.06 | 0.01 | 0.01 |

The rule picks α\* = 0.5. At α = 2 both signs lower the walking score, the signature of a broad perturbation.

**Test, α\* = 0.5** (79 tracks, 18 clips; shift vs unsteered, logits, 95% clip CI):

| Direction | Walking report | Crossing prediction | Walking − random mean | Crossing − random mean | Mean \|shift\| on crosswalk / signal / intersection | Walking AUC | Crossing AUC |
|---|---|---|---|---|---|---|---|
| none (unsteered) | — | — | — | — | — | 0.585 [0.39, 0.74] | 0.604 [0.40, 0.74] |
| md + | **+0.79** [0.72, 0.89] | **+0.13** [0.06, 0.19] | +0.79 [0.71, 0.89] | +0.14 [0.07, 0.20] | 0.34 / 0.46 / 0.36 | 0.507 | 0.468 |
| md − | **−0.43** [−0.48, −0.35] | **−0.09** [−0.13, −0.06] | −0.41 [−0.46, −0.33] | −0.08 [−0.12, −0.05] | 0.25 / 0.21 / 0.22 | 0.632 | 0.551 |
| lr + | +0.09 [0.05, 0.13] | +0.02 [0.01, 0.04] | +0.09 [0.06, 0.13] | +0.04 [0.02, 0.05] | 0.08 / 0.11 / 0.19 | 0.583 | 0.592 |
| lr − | −0.09 [−0.11, −0.06] | −0.03 [−0.04, −0.01] | −0.07 [−0.09, −0.04] | −0.02 [−0.03, −0.01] | 0.08 / 0.08 / 0.09 | 0.572 | 0.589 |
| random (3 dirs × 2 signs) | −0.10 … +0.05 | −0.08 … +0.03 | — | — | 0.06–0.11 | 0.54–0.60 | 0.57–0.63 |

**How each check came out:**

- **Cue-report change:** yes, for md. Both signs move the walking report in the intended direction, 8–20 × the random directions. The val shift (+0.77 / −0.45) reproduces on test (+0.79 / −0.43). The probe-weight direction (lr) is only slightly above random.
- **Crossing prediction change:** yes, small. md moves the crossing score with the sign that walking predicts (+0.13 / −0.09), beyond random. That is about 1/6 of the walking-report shift. Random directions reach ±0.08 on crossing, so the margin is modest.
- **Prediction quality:** no improvement. Walking AUC 0.585 → 0.51 / 0.63; crossing AUC 0.604 → 0.47 / 0.55. All CIs overlap the unsteered value. A shift of the same direction for every track cannot add track-specific information, so this is expected.
- **Damage to unrelated predictions:** yes. md changes the crosswalk, signal and intersection reports by 0.21–0.46 logits, 3–5 × the random directions. md+ is not a generic "yes" push (it *lowers* signal by 0.45), so the mean-difference direction is entangled with scene cues, as A's clip-level decodability predicts.
- **Reproducibility:** α\* and the shifts reproduce from val to test. The unsteered test scores are bit-identical across the two C runs.
- **α = 2 (secondary run):** every direction, random included, lowers the walking report by 0.19–0.53, and the unrelated reports change by 0.2–0.55. This is a broad perturbation with no direction-specific content.

---

## 7. Deviations and numerical issues

| ID | What | Effect |
|---|---|---|
| MP-01 | B2 identity gate moved from "complete patch at l = 18 = clean" to "at l = 0" (the l = 18 version cannot hold: earlier text layers already read the corrupted video) | none on validity; l = 18 kept as a descriptive ceiling |
| MP-02 | B2 final sites frozen at the earliest layer with recovery lower bound > 0.5; judged on recovery alone at test | which final layer is tested |
| MP-03 | NaN track 5_1_1746 excluded from B1 (no fp32 retry in the B1 worker) | 47/48 val tracks |
| MP-04 | C site = B2 person@2 with the walking person_pool l = 2 directions; B1 word sites have no A direction | C probes the visual person path only |
| MP-05 | The NaN val track made the α rule fall back to α = 2; α\* recomputed on the 59 finite val tracks = 0.5; test re-run at 0.5; test NaN track 3_12_795 excluded | +0.82 GPU-h; the α = 2 run is reported as secondary |

Other numerical notes:

- **4 A tracks** needed the fp32-vision retry.
- **A re-extraction is not bit-exact.** Scores agree within 0.01 logits; pooled fp16 states differ by up to 2.2 in norm ≈ 100. This is negligible for probes fitted on 256 PCA components.

---

## 8. Limitations

1. **Labels and leakage.**
   - Cue labels are mostly constant within a clip, and the vision encoder attends across the whole frame. "Decodable from person tokens" therefore does not mean the cue is represented locally.
   - The within-clip shuffle control keeps the clip signal (null 0.48–0.66), so it is a weak control.
2. **Small samples.** 11 val clips and 18–19 test clips. The A contrasts and all val-based selection have wide CIs, and the null contrasts are underpowered rather than negative.
3. **B2 uses a crude intervention with tiny effects.**
   - The person swap is a pixel paste with hard edges and the donor's own background margin.
   - It moves the crossing score by 0.03–0.04 logits, and on test it is not specific to the walking label.
   - Recovery ratios on such small denominators are unstable (val CI up to 1.62).
   - So the confirmed person@2 site shows that the early person tokens carry *whatever the swap changed*, not specifically walking.
4. **B1 tests text, not perception.** It shows how an injected cue *statement* travels to the answer, not how a *perceived* cue does.
5. **Steering sites.** Steering used one site and one cue, and was a constant additive shift. It cannot test whether the model *uses* walking information track by track.
6. **Model scope.** Only Qwen2.5-VL-3B with the full-frame view. 16 frames give only 8 temporal groups, so finer temporal localization cannot be measured in this architecture.

---

## 9. Answers to the pilot questions

**1. Is cue information temporally localized in intermediate representations?**
**No.**
- Single temporal groups decode each cue about as well as one another, and never better than the pool.
- The 8-group concatenation adds nothing (D2 ≈ 0).
- In B2, single-group patches recover only part of the effect each, spread over groups with a mild tilt toward the later groups.

**2. Do dynamic and static cues exhibit different representational profiles?**
**No reliable difference.**
- D1 is 0.072 [−0.026, 0.153] (Holm p = 0.17) and D2 is −0.021 [−0.053, 0.026] (Holm p = 0.84).
- The only descriptive difference is that walking gains a little with depth while the static cues are already near their maximum at layer 0.
- The power is too low to call this a negative result.

**3. Are probe-decodable locations causally involved in crossing prediction?**
**Partly.**
- The person tokens at early layers (decodable for walking at about 0.70–0.73) are causally involved: restoring them at l = 2 restores the crossing score (test recovery 0.95, beyond random locations).
- The final positions (decodable 0.75–0.94) carry the effect from about l = 26–28 in both B1 and B2.
- But the probe's walking axis barely moves under the swap, the causal and decodability peaks do not coincide (2 vs 18), and the causal effect is not walking-specific on test.
- So decodability and causal involvement overlap in location without evidence that the *decoded* walking information is what drives the prediction.

**4. Where does activation patching produce the strongest reproducible effects?**
1. **Cue-word positions of an injected text cue**, layers 8–18: recovery 0.77–0.99, all 5 cues confirmed on test, independent of the video.
2. **The final answer position** from l ≈ 26–28: recovery 0.57–0.89 on test in B1, 0.85 in B2.
3. **Person tokens at l ≤ 16** (confirmed at l = 2) for the visual swap. This one is reproducible in ratio but rests on a 0.03-logit effect.

**5. Can steering at those locations improve prediction beyond appropriate controls?**
**No.**
- Steering along the walking mean-difference direction at person@2 reliably changes the walking *report* (+0.79 / −0.43 logits vs random ≤ 0.10) and moves the crossing score in the matching direction (+0.13 / −0.09 vs random ≤ 0.08), reproducibly from val to test.
- It does not improve walking or crossing AUC.
- It disturbs unrelated cue reports 3–5 × more than random directions.
- The probe-weight direction has almost no effect.

**6. Is there sufficient evidence to justify expanding this investigation to Qwen-7B and InternVL-8B?**
**Not for the full study.**
- The robust findings are the text pathway and the final-position hand-off. They are clear but expected for a decoder LM, and they do not touch the study's question of whether the model *perceives* the cues.
- The visual findings that would justify a larger study are small and not cue-specific: a 0.03-logit swap effect, peaks that do not coincide, and steering that shifts reports without improving prediction.
- **Recommendation:** at most, one narrow 7B check of about 3 GPU-h before any wider expansion:
  - B2 at person@2 and final@28 with a stronger, label-specific visual corruption (for example, same-person standing vs walking windows from the same track instead of pastes);
  - md steering at α\* = 0.5;
  - larger clip counts.
- Expand to InternVL-8B only if the 7B swap effect is label-specific and at least about 0.2 logits.

### Classification of findings

| Finding | Category |
|---|---|
| Text cue statement → crossing score via the cue-word position (l ≤ 18) | **Causally influential but not captured by the linear probes** (A probed only video and final positions, so this path was never probed) |
| Final answer position (l ≈ 26–28) carrying cue and crossing evidence (B1, B2) | **Decodable and causally influential** (expected for the answer position) |
| Early person tokens (person@2) → crossing score under the visual swap | **Decodable and causally influential** in location, but the effect is 0.03 logits and not walking-label-specific on test |
| Walking information along the probe's axis (lr direction; probe projection under the swap) | **Decodable but not demonstrably causally influential** |
| Walking mean-difference direction at person@2 | **Decodable and causally influential** on the walking report (+0.79 / −0.43) and weakly on crossing (+0.13 / −0.09); entangled with scene cues; no gain in prediction |
| Static cues (crosswalk, signal, intersection) in visual tokens | **Decodable but not demonstrably causally influential** (no visual intervention targeted them) |
| Looking | **Decodable but not demonstrably causally influential** (weakly decodable, 302/759 locations; text path only) |
| Temporal localization within the 8 groups | **Diffuse or unresolved pathway** |
| Dynamic-vs-static representational difference (D1, D2) | **No reliable effect** (underpowered) |
| Scene tokens at l = 18 for crossing | **No reliable effect** (val 0.38; test −0.19; random location 0.88) |

---

## 10. Artifacts and versions

| What | Where |
|---|---|
| Frozen design | `EXPERIMENT_CONFIG.md`; deviations: `deviations_mech.md` |
| GPU code | `src/mech_core.py`, `src/mech_main.py`; notebooks built by `build.py` into `kernels/` |
| CPU analysis | `analysis/a_probes.py`, `a_tables.py`, `b_analysis.py`, `coincidence.py`, `c_analysis.py`, `figures.py`, `gpu_usage.py` |
| Results | `results/` (A grid and summary, B1/B2 val and test, frozen sites, coincidence, C at α\* and α = 2, α selection) |
| Figures | `figures/` (A ×3, B1 ×2, B2 ×3, C ×1, paste example) |
| Reproduction | `REPRODUCE.md`; compute: `GPU_USAGE.md` |
| Raw kernel outputs | `outputs/` (local only; feature .npz, jsonl and logs are not committed) |

**Software and settings:**
- **GPU:** torch 2.11.0+cu130, transformers 4.51.3, accelerate 1.6.0; deterministic cuBLAS/cuDNN, TF32 off.
- **CPU:** scikit-learn 1.7.2, numpy 2.2.6, pandas 2.3.2, scipy 1.16.2.
- **Seeds:**
  - track and pair selection: 3, 4, 7, 8, 9, 11, 22;
  - random-location controls: 1000 + pair index;
  - label shuffle: 0;
  - random steering directions: 0–2;
  - bootstrap: 0.
- **Code base:** branch `sor-study`. The design was committed at `27389cd` before any GPU result existed; this report, results and analysis were committed in `ae627f3`.

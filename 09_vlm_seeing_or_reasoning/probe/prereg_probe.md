# Pre-registration: layer-wise probes on frozen Qwen2.5-VL-3B

**Status: FROZEN (user approval, 10 Dec 2026, all four §9 proposals approved).** At the freeze commit no full extraction had run, no probe had been fitted, and no PIE test or JAAD probe metric existed.

## 0. Question

Phase 2a showed that a learned reader on Qwen's five final perception probabilities stays about 0.15 AUC below the annotated cues. This study asks two things:
- Is that cue information absent from Qwen's internal states, or present internally but lost at the yes/no answer?
- Does a frozen linear readout of those states recover part of the perception cost (S1, P1)?

Nothing about the model changes. Read-only forward hooks only: no fine-tuning, no steering, no weight edits.

## 1. Fixed setup (from Stage 0 and the Stage 1 smoke test)

| Item | Value |
|---|---|
| Model | Qwen/Qwen2.5-VL-3B-Instruct @ 66285546d2b821cf421d4f5eb2576359d3770cd3, fp16 backbone, final norm + lm_head fp32 (D14), sdpa, transformers 4.51.3, D24 determinism settings |
| Input | 16 frames as one video at fps 30, width 672; frozen views from `frozen.json` (walking, looking: person crop; signal: scene crop; crosswalk, intersection: full frame) |
| Prompts | `prompts.perception_prompt(cue, "YN")`, unchanged; answer order A = "Options: Yes / No." |
| Scorer | `sor_score.py` functions `load_model` … `set_determinism`, inlined verbatim; frozen NaN retry (vision tower fp32) |
| Token layout | `<|vision_start|>` + video tokens + `<|vision_end|>` + question. Video tokens start at position 23, after the system prompt and before the question, for every view. temporal_patch_size 2, so 16 frames give **T = 8 temporal groups**. 2×2 spatial merge on 14 px patches. Tokens per group: full 336 (grid 28×48); scene crop 48×W/4 (W varies with crop shape: 144–240 in the smoke); person crop 24×W/4 (36–96). Groups are stored t-major. |
| Question independence | Causal decoder with the visual tokens before the question. Smoke: ENC and VIS(L) were bit-identical across questions on the same (track, view), max \|Δ\| = 0.0, except on one NaN-retried pass (see §8). |
| Dimensions | 36 decoder layers, d = 2048. Patch-merger output (ENC) is also 2048-d. |
| Layers | L ∈ {4, 9, 14, 18, 23, 27, 32, 36}: output of decoder layer L (1-based), before the final norm (PR-03) |

## 2. Data and targets

| Split | Tracks | Clips | Use |
|---|---|---|---|
| PIE train | 843 | 23 | probe fitting, C selection by clip-grouped 5-fold CV |
| PIE val | 239 | 11 | selection of the primary probe per cue (§4) |
| PIE test | 694 | 19 | one frozen evaluation; **a previously analysed split** |
| JAAD test | 206 | 93 | strict transfer: PIE-trained probes, no refitting. This is the stronger evidence |
| JAAD val | 27 | — | extracted, descriptive only |

Labels, per track:
- PIE: `walking`, `looking`, `intersection`, `crosswalk_C` (signalized ∈ {C, CS}), `signal_S` (∈ {S, CS}); 3-level `control` (0/1/2) and 2-level control = `control ≥ 1`. This is the frozen coding in `cue_definitions.md`.
- JAAD: `walking`, `looking`, `intersection`, `crosswalk`, `signal`, `control`, `control_any`.

Primary cues: walking, signal, crosswalk. Secondary: looking, intersection.

Derived control from probe outputs, using the same frozen rule as perceived control: level 2 if p_signal > 0.5, else level 1 if p_crosswalk > 0.5, else level 0. 2-level control is level ≥ 1.

## 3. Features

Extraction passes per track:

| Pass | View | Question | Stored |
|---|---|---|---|
| P-walk | person crop | walking | ENC, VIS(L), Q(L) |
| P-sig | scene crop | signal | ENC, VIS(L), Q(L) |
| P-cw | full frame | crosswalk | ENC, VIS(L), Q(L) |
| P-look | person crop | looking | Q(L) only (the visual states equal P-walk's, §1) |
| P-int | full frame | intersection | Q(L) only (the visual states equal P-cw's) |

The cue-to-view pairing is fixed. Each cue is probed on the visual states of its frozen view, and on Q(L) from its own question.

Pooled representations, fp16:
- ENC: mean over each temporal group's spatial tokens, giving T × d.
- VIS(L): the same pooling, per layer.
- Q(L): the final prompt position, d.

Feature sets per (cue, location X):
- **Static** (all X): mean over the 8 groups (d dims). For Q(L), the vector itself.
- **Temporal** (ENC and VIS only): [mean over groups; mean \|g_{t+1} − g_t\|; g_8 − g_1] (3d dims). Primary for walking. Secondary for the other cues, where static is primary.

Candidate grid per cue:
- ENC (static, temporal);
- VIS(L) × 8 layers × (static, temporal);
- Q(L) × 8 layers.

That is 2 + 16 + 8 = 26 combinations. For walking, ENC and VIS use the temporal set as primary, and static is reported alongside.

## 4. Probe protocol

- **Pipeline:** StandardScaler → PCA(256) → L2 logistic regression (lbfgs, max_iter 5000, no class weighting). Scaler and PCA are fitted on the training folds only. When a training fold has fewer than 256 rows, PCA keeps min(256, n_train − 1) components.
- **C:** 13 values log-spaced over 1e-4 … 1e2. C is chosen by clip-grouped 5-fold CV on PIE train (`GroupKFold(5)` on clip, sorted clip order), maximising mean fold AUC. Then the probe is refitted on all of PIE train with that C. Seed 0 everywhere.
- **Output:** probability p. The decision threshold is 0.5. No recalibration. Brier is reported.
- **Selection on PIE val** (no test data used):
  - **Primary probe per cue** = the val-AUC-best of the 26 combinations. Ties go to the earlier layer, then static over temporal.
  - **Fixed comparison members:** ENC-best-on-val (best of ENC static/temporal), VIS-best-on-val, and Q-best-on-val (best of the 8 Q layers).
  - All of these are written into `frozen_probe.json` with fitted-object hashes and committed before Stage 5.
- **AUC unit:** one row per track. Native score = mean of the two cached answer orders' s at the frozen view (the frozen perception score).

## 5. Baselines and controls (same train → val → test protocol)

1. **Native:** cached native perception score s (order-averaged, frozen view); its AUC is the reference. Also native + Platt (1-D LR on PIE train) for Brier and the 0.5-threshold comparison.
2. **Box-motion baseline (walking only):**
   - PIE: the frozen geometry set G10 (`G_v0, G_v1, G_dv, G_v_mean, G_cx, G_cy, G_w, G_h, G_dcx, G_dh`), with an LR (same C grid and CV) trained on PIE train to predict walking. Also probe + G10 concatenated (G standardised, appended after PCA).
   - JAAD: **G6 box-only** (`G_cx, G_cy, G_w, G_h, G_dcx, G_dh`). JAAD has no numeric ego speed, so G10 cannot transfer. G6 is also reported on PIE so the JAAD comparison has a PIE counterpart. *(Decision needed, see §9.)*
3. **Shuffled-label control:** train labels permuted within clip (seed 0), same pipeline and selection. Expected AUC ≈ 0.5.
4. **Optional, secondary, only after the primary analysis:** DINOv2-base mean per-frame CLS on the same crops/frames, same probe protocol.

## 6. Hypotheses and tests

Paired clip-cluster bootstrap, B = 2000, seed 0. Resampling is of clips with replacement, and a statistic is recomputed only when both classes are present. One-sided p = (1 + #{Δ* ≤ 0}) / (B + 1). Holm correction within each family.

- **H1, information present.** Family: walking, signal, crosswalk. Δ = AUC(primary probe) − AUC(native) on PIE test. The lower 95 % bound must be > 0 (Holm-adjusted p < 0.05). The same is reported on JAAD test as strict transfer (separate family, same three cues).
- **H2, where it is lost (descriptive with 95 % CIs).**
  - ENC-best, VIS-best and Q-best on test, with paired differences ENC − Q and VIS − Q;
  - per-layer AUC curves for VIS(L) and Q(L), with ENC and native as horizontal lines.
- **H3, downstream payoff.** Family: S1, P1.
  - **S1:** R3-probe − R3(a), with paired CI. R3-probe = the frozen R1 reader on probe walking and probe control, with native rule-(a) looking and intersection. Closure = (R3-probe − R3(a)) / (R1 − R3(a)) is the summary.
  - **P1:** R4-probe − R4(a), with paired CI. R4-probe = the frozen R4 prompt with probe-derived cue text, both orders, speed on and off, scored text-only on Kaggle. Closure = (R4-probe − R4(a)) / (R2 − R4(a)).
  - Primary control coding: frozen 3-level. 2-level reported alongside.
  - JAAD: the R1 and R4 definitions the JAAD results used (`jaad/prereg_jaad.md`).
  - Before R4-probe runs, the rebuilt R4(a) prompts with native cues must reproduce the frozen TD5 prompts byte for byte.

## 7. Interpretation table (filled in at the end)

| Observation | Reading | Observed |
|---|---|---|
| ENC high, VIS stays high, Q high, native low | Information is present through the network; the yes/no readout loses it. Probe heads are a direct fix. | |
| ENC high, VIS falls across layers, Q low | Encoded visually, lost inside the language model. | |
| ENC high, VIS high, Q low | Visual tokens carry it; the question position doesn't collect it. | |
| All locations ≈ native | Not in Qwen's states at this input; better input or a different visual component needed. | |
| Walking probe ≈ box-motion baseline, and probe + G ≈ G | The walking probe reads box motion, not body motion. | |
| H1 holds, H3 doesn't | Better cue perception that doesn't help crossing prediction. | |

## 8. Technical acceptance (from the smoke test; applies to Stage 3)

| Check | Smoke result | Rule for the full extraction |
|---|---|---|
| Hooks don't change the score (hooked vs unhooked, same process) | max \|Δs\| = **0.0** over 50 passes | Re-run on 20 random tracks per split; must be 0 (≤ 1e-6) |
| Hooked score vs cached native order-A score (brief's check, 1e-3) | median 0.0. 14 of 50 passes > 1e-3, max 0.0106 (walking/person 0.0106, crosswalk/full 0.0096) | **Approved:** ≤ 2e-2, the documented cross-run drift of the same frozen pass (D24/D28; R0V 0.014–0.018). Reported in full. *(Decision needed, §9.)* |
| Determinism (repeat passes, same process) | 19 of 20 passes identical to the bit in s and every feature. The exception is the one pass whose first run hit NaN logits and took the frozen fp32-vision retry, while its repeat did not hit NaN and stayed fp16 (\|Δs\| 1.5e-3; the repeat matches the cached score). Max feature differences there: Q 0.375, VIS 0.125, ENC 0.004, against layer magnitudes up to 347. That is a different code path, not run-to-run noise | Bit-identical on non-retried passes; retried passes listed separately |
| NaN/inf | logits: 2 of 50 passes hit NaN, both on track 5_1_1746 full view; both were fixed by the frozen retry, 0 remained. Features: 0 non-finite | Count; frozen retry; 0 non-finite features required |
| Storage | 0.33 MB per pass with ENC+VIS; 0.033 MB Q-only | ~2.1 GB for all splits, fits /kaggle/working |
| Determinism (Stage 3) | — | 10 tracks per run (5 per GPU) re-extracted at the end of each run |

## 9. Decisions (approved 10 Dec 2026)

1. **Cached-score tolerance:** accept ≤ 2e-2 against cached scores, with hooked = unhooked exactly, in place of 1e-3 (§8).
2. **JAAD box baseline:** G6 box-only on JAAD (and on PIE alongside G10).
3. **JAAD control coding for H3:** the brief makes 3-level primary. The JAAD study pre-registered 2-level as primary (signal is 11 % on JAAD test). Proposed: 3-level primary on PIE; on JAAD, 2-level primary with 3-level alongside, matching the JAAD pre-registration.
4. **Shards with a time guard.** Accounts (PR-08, user decision): PIE val on `rushabh26` (fits its remaining ~1.3 h); JAAD test+val, PIE train and PIE test on `sumeetnadkarni`, whose PIE frames and crops are rebuilt by the unchanged data kernels and used only after an exact match with the reference builds.

## 10. Cost (from smoke timings, with hooks)

Seconds per pass: person 0.58, scene 3.08, full 6.73.
- Primary passes: 10.4 s per track. Secondary: 7.3 s per track.
- Tracks: 843 + 239 + 694 + 206 + 27 = 2,009, run across 2 GPUs in parallel.
- Primary ≈ 2.9 h, secondary ≈ 2.0 h. With ~20 % for frame loading and model load, about **6 GPU-hours** in total.

## 11. Secondary analyses (pre-declared, not tested)

- Scale terciles (frozen pixel cut-offs: <90, 90–132, >132 px): probe vs native AUC.
- Yes-rate vs prevalence, probe vs native.
- R3-learned-probe: cross-fitted LR on probe p (walking, signal, crosswalk) + native (looking, intersection), trained on PIE train, against R3-learned-native computed the same way.
- Incremental AUC over geometry: G + R3-probe vs G.
- Secondary-cue probes (looking, intersection) and their effect on R3.

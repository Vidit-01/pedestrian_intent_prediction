# Do Vision-Language Models Use Pedestrian Visual Cues? Controlled input attribution for zero-shot crossing prediction

*v3. Revised after the external review (7.5/10, "proceed with revisions"). Changes from v2 are listed at the end.*

**Target:** IEEE IV or ITSC (6 pages, empirical). **Compute:** T4 or Kaggle; RTX 3050 only for debugging. **Time:** about 4 weeks to a draft.

---

## 1. Claim and positioning

**Question.** When a zero-shot VLM predicts whether a pedestrian will cross, how much of its score depends on information in the pedestrian region, how much on the surrounding scene, and how much on ego-speed text? And does that attribution survive changes in how benchmark windows are sampled?

**What we claim:** input dependence, measured by controlled input interventions. **What we do not claim:** attention or "semantic understanding". A drop under pedestrian masking shows dependence on the pedestrian region, nothing more.

**Positioning against the two closest works**

| Work | What it already shows | What we add |
|---|---|---|
| [Shekh et al. 2026](https://doi.org/10.3390/vehicles8120324) | For **trained bbox models** on PIE, the speed gain is significant under event-anchored sampling and not after phase matching | Same question for **zero-shot VLMs**, plus the pedestrian/scene attribution that they do not test. We adopt their sampling control; it is not our contribution |
| [DriveBench 2025](https://doi.org/10.48550/arXiv.2501.04003) | Driving VLMs often answer as well without the image; behaviour labels are imbalanced | A pedestrian-specific, region-level breakdown (pedestrian vs background vs box vs scene), with paired threshold-free scores |

**Contributions**
1. A controlled evaluation of visual and non-visual inputs in zero-shot VLM crossing prediction on PIE (JAAD for development).
2. Pedestrian-region vs equal-area-background vs scene-context attribution.
3. Speed reliance under event-anchored sampling, phase-matched sampling, and a reaction-free subset.
4. A short re-scoring of published VLM PID numbers against majority and always-cross baselines (no compute; see the review). Plus a released protocol.

**Terminology.** The primary label is the **crossing action** (benchmark standard), so the task is "crossing prediction". PIE's annotator-based **intention** label is a secondary analysis. The two are never used interchangeably.

## 2. Data and sampling (fixed before any PIE run)

- **Development:** JAAD (beh and all) plus PIE **validation** (set05/06), for the harness, prompt wording, masking checks and throughput.
- **Confirmatory:** PIE **test** (set03). One paired observation per track per condition. No prompt or threshold choices are made on it.
- **Observation:** **16 frames** (benchmark), the same in every condition. If compute is short, reduce image resolution or the number of tracks, never the frame count.
- **Unit of analysis:** the pedestrian track. One window per track. Bootstrap resamples **videos**, so tracks from the same video are not treated as independent.

**Three sampling protocols**

| ID | Definition | Purpose |
|---|---|---|
| S1 event-anchored | Kotseruba: window end at TTE drawn uniformly from 30–60 frames (seed 0); event = crossing start, or last observable frame for non-crossers | Reproduces the published setting |
| S2 phase-matched | Positive windows exclude any crossing-annotated frame. Non-crossing windows are resampled so the relative position (window end ÷ track length) matches the positives in 10 bins | Removes the temporal-position confound (after Shekh; align details once their PDF is read) |
| S3 reaction-free subset | S1 windows where ego speed changes < 2 km/h across the 16 frames and the 1 s before | Speed text cannot encode a driver's deceleration in response to the pedestrian |

S3 is the temporal-validity control the review asked for. It answers whether any speed effect remains when the speed text cannot carry a driver reaction. A lagged-speed variant (speed window ending 1 s before observation end) is an optional second check.

## 3. Conditions

All frames are rendered on the **same canvas size and coordinates**. The target always has a red box outline unless stated otherwise.

**Visual factor (V), 6 levels**

| V | Image content | Isolates |
|---|---|---|
| Full | Original frames | Reference |
| PedMask | Box interior filled with local mean colour; scene kept (= context-only) | Pedestrian-region information |
| AreaMask | Same-size, same-shape patch masked at a random background location in the same frame (seeded; no overlap with the target) | Generic image corruption |
| PedOnly | Box region (×1.5) kept **in place at its original location and scale**; rest gray | Pedestrian-region information without scene |
| BoxOnly | Gray canvas with only the red box outline per frame | Position, size and box motion |
| Gray | Gray canvas, no box | Nothing visual (blind) |

**Speed factor (S):** on (Azarmi's time-conscious sentence) or off.

That gives a **6 × 2 grid = 12 conditions**, plus:
- **CF-speed:** Full frames, with the speed trajectory replaced by that of a **real matched track**. The donor has an initial speed within ±5 km/h and the opposite sign of speed change. This is realistic, not a synthetic inversion.

**Answer order.** Every condition is scored in both "Yes/No" and "No/Yes" orderings. The analysis uses the mean score. The order effect is reported separately.

**Priority if compute is short**

| Priority | Conditions |
|---|---|
| Essential | {Full, PedMask, AreaMask, Gray} × S on/off |
| High | PedOnly ± S, BoxOnly ± S, CF-speed |
| Under S2/S3 only | Full ± S, Gray ± S (the speed questions) |

## 4. Scoring

- s(x) = log P(Yes | x) − log P(No | x), using **sequence log-likelihoods** of the verbalizers after a fixed "Answer:" stem. This holds even if a verbalizer is several tokens. Check each model's tokenizer.
- Never parse generated text or explanations.
- **Primary metric:** AUC of s.
- **Secondary metrics:**
  - balanced accuracy at a threshold fixed on PIE val;
  - yes-rate;
  - test-set positive rate, reported next to every number.
- **Statistics:** paired, video-level bootstrap (2,000 resamples). Effect sizes are reported, not just verdicts.

## 5. Hypotheses (frozen before PIE test)

| H | Statement | Test |
|---|---|---|
| H1 | Speed-only approaches full input under S1 | **Non-inferiority:** lower 95% bound of AUC(Gray+S) − AUC(Full+S) > −0.03 |
| H2 | Pedestrian-region removal hurts more than equal-area background removal | Δ_target − Δ_bg > 0, CI excluding 0, where Δ_target = AUC(Full+S) − AUC(PedMask+S) and Δ_bg = AUC(Full+S) − AUC(AreaMask+S). Also tested with S off |
| H3 | Speed changes shift scores systematically | Paired Δs_i = s_i(CF) − s_i(orig). Report mean, median, fraction that change sign, and bootstrap CI. Label-flip rate is secondary. Called a **sensitivity analysis**, not causal attribution |
| H4 | Speed reliance shrinks under temporal controls | Speed gain G = AUC(Full+S) − AUC(Full), compared across S1 vs S2 vs S3 (paired where tracks overlap) |
| H5 | A structured baseline matches the zero-shot VLM | Logistic regression or a small GRU on bbox + speed (trained on PIE train): AUC ≥ AUC(VLM, Full+S) |

**Readouts.** PedOnly vs PedMask separates pedestrian information from scene information. BoxOnly vs Gray isolates box geometry.

**The strongest paper** is "A + B + C":
- **A:** the model scores well without seeing the pedestrian (H1).
- **B:** the speed advantage shrinks under S2/S3 (H4).
- **C:** visual input still matters, but the information is not necessarily what papers assume (H2 with PedOnly/BoxOnly).

Any subset of these is still reportable.

## 6. Models

- Qwen2.5-VL-3B-Instruct and InternVL3-2B: two families. Main results.
- Qwen2.5-VL-7B in 4-bit only if throughput allows.
- No prompt search. One fixed prompt template, adapted from Azarmi, chosen on JAAD and PIE val only.

## 7. Plan

| Step | What | Time | Gate |
|---|---|---|---|
| P0 | Download JAAD and PIE (sets 03, 05, 06 video). Build S1 sample lists. Print n and positive rate per split | 2 days | — |
| P1 | Renderer for the 6 visual levels. Eyeball 20 samples per level | 1 day | Masks are on the right pedestrian; canvas and coordinates are identical across levels |
| P2 | Scorer (sequence log-likelihood, both orders). **Measure throughput** on a T4 at 16 frames | 1 day | Records seconds per pass. Re-plan if more than 3 s |
| P3 | **Pilot as specified in `pilot.md`.** A 40-track *smoke test* (G0: pipeline only) is followed by the *full PIE-val pilot* (~240 tracks; G1/G2 go/no-go). `pilot.md` is authoritative where this table differs | 1–2 days | See `pilot.md` §7–8 |
| P4 | Freeze H1–H5, S2/S3 definitions and thresholds (write them in `prereg.md`) | ½ day | — |
| P5 | PIE test × the full grid × 2 models (S1); speed subset under S2/S3 | 2–4 GPU-days (Kaggle in parallel) | — |
| P6 | H5 baseline; bootstrap analysis; one figure (ΔAUC per condition with CIs) and one table | 2 days | — |
| P7 | Re-scoring of published numbers (Table 1); write-up | 1 week | — |

**Compute (to be confirmed at P2):**
- PIE test is about 719 tracks.
- Conditions: 13 per track, × 2 orders.
- Models: × 2.
- Total ≈ 37k forward passes, + about 5k for S2/S3.
- At 1–2 s per pass (16 frames, reduced resolution, one scoring pass per verbalizer with a shared prefix cache) that is **about 12–25 GPU-hours**. That is about 2 Kaggle T4 sessions in parallel per model.

## 8. Risks

- **Overlap with your driver-reaction leakage project.** S3 measures the same mechanism. Treat it as a control here. If leakage v2 produces a reaction-onset detector, use that to define S3 instead of the speed threshold.
- **Shekh's exact procedure is unknown** (only the abstract has been read). Get the PDF before P4 so that S2 matches it or is a clearly stated variant.
- **Masking artefacts.** Covered by AreaMask. Repeat PedMask with blur in place of mean-fill as a robustness check.
- **JAAD has only descriptive speed tags**, so all speed claims rest on PIE.

## Changes from v2 (after the review)

- Retitled. The claim is input dependence, not attention.
- The phase-matched sampling control is credited to Shekh. Added the reaction-free subset (S3).
- The visual conditions are now a full 6-level grid crossed with speed on/off: added PedOnly (in place) and BoxOnly, and PedOnly is now also run without speed.
- The counterfactual is now realistic (a matched real trajectory), measured by paired score shifts.
- Scoring now uses sequence log-likelihoods with both answer orders.
- The observation window is 16 frames everywhere.
- H1 is now a non-inferiority test. Added H4 (sampling) and H5 (structured baseline).
- JAAD and PIE-val are for development; PIE test is confirmatory only. The bootstrap is clustered by video.
- Added a 40-track pilot and a throughput gate before the main runs.

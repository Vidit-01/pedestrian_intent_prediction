# Experimental design: controlled input attribution for zero-shot VLM crossing prediction

Main study. Run it only after `pilot.md` returns GO or CONDITIONAL GO. Everything here is frozen in `prereg.md` (copied from this file, with the pilot-tuned settings filled in) **before PIE test is scored**.

---

## 1. Research questions

- **RQ1.** How much of a zero-shot VLM's crossing score depends on information in the target pedestrian's image region, beyond generic image corruption?
- **RQ2.** How much depends on scene context and on box geometry?
- **RQ3.** How much depends on ego-speed text, and does that dependence survive phase-matched sampling and a reaction-free subset?
- **RQ4.** Does a no-video structured baseline match the zero-shot VLM?

The claims are about **input dependence**, measured by interventions. They are not about attention or "understanding".

## 2. Experiments overview

| ID | Experiment | Data | Compute |
|---|---|---|---|
| E0 | Re-score published VLM PID results against majority and always-cross baselines | Literature (see `PID_lit_review.md`) | none |
| E1 | Visual × speed grid (12 conditions) | PIE test, S1 | main |
| E2 | Speed counterfactual (matched real trajectories) | PIE test, S1 | small |
| E3 | Speed reliance under S2 (phase-matched) and S3 (reaction-free subset) | PIE test | small |
| E4 | No-video structured baselines | PIE train → test | CPU |
| E5 | Robustness: answer order, mask type (mean vs blur), second model | PIE test | small |
| E6 (optional) | JAAD replication of the E1 core 8 conditions, descriptive speed only | JAAD-beh/all test | small |

## 3. Data

| Split | Use |
|---|---|
| PIE train (set01, 02, 04) | B-LR / B-GRU training; extra dev tracks for the VLM if needed |
| PIE val (set05, 06) | Pilot, prompt and canvas choice, the balanced-accuracy threshold, S2 procedure check |
| **PIE test (set03)** | **Confirmatory, scored once** |
| JAAD | E6 only |

- **Label:** the benchmark crossing-action label. PIE intention labels are a secondary analysis (E1 re-scored against intention), clearly separated.
- **Observation:** 16 frames (0.53 s at 30 fps), the canvas fixed at the pilot's setting (672×378 unless the pilot changed it).
- **Unit:** one window per track per sampling protocol. Every condition is evaluated on the **same** tracks, so all comparisons are paired.

## 4. Sampling protocols

| ID | Definition |
|---|---|
| **S1** event-anchored | Kotseruba benchmark generator (obs 16, TTE 30–60 frames). One candidate window per track, chosen uniformly with seed 0 |
| **S2** phase-matched | Positives: windows with no crossing-annotated frame (latest valid window). Negatives: window chosen so the relative track position r matches the positives' r distribution (10 bins). Updated to Shekh et al.'s exact procedure if their PDF specifies a different one; any deviation is stated |
| **S3** stable-speed | Subset of S1 whose speed **range** R_v = max(v) − min(v) over the window plus the preceding 1 s (47 OBD samples) is below a threshold τ. τ is fixed on PIE val **before** test (default 2 km/h; chosen so S3 keeps ≥ 30% of tracks). This uses the range, not the end-minus-start difference, so a decelerate-then-recover profile is excluded. Interpretation: S3 removes *observable speed change*. It does not prove the driver did not react. Optional variant: a speed sentence lagged to end 1 s before the observation end |

Report n, positives and the positive rate for every protocol.

**Implementation validation (must pass before any test scoring):**
- `fast_setup.py` reproduces PIE's own benchmark sequence generator's event frames, with 0 mismatches.
- Non-crosser events are checked against PIE's "last frame − 3" convention, and every fallback is logged.
- 30 QA contact sheets show boxes aligned with the pedestrians.

**S2 reporting.** For S2, report against S1:
- excluded tracks;
- the positive rate after matching;
- track-length distributions;
- TTE distributions;
- relative-position distributions.

S2 is described as *our implementation following* Shekh et al., not a replication, unless it matches their published procedure.

## 5. Conditions

**Visual factor V (6 levels).** Same canvas, same coordinates, same 16 frames.

| V | Rendering |
|---|---|
| Full | Original frames + red outline on the target |
| PedMask | Target box (expanded 10%) filled with the mean of a 10-px ring around it; outline kept. This is also the *context-only* condition |
| AreaMask | Same-shape patch at a fixed per-track offset (in frame, IoU = 0 with the target **and with every other annotated pedestrian** in all 16 frames), filled the same way; outline on the intact target. **K = 3 seeded offsets per track.** The track's AreaMask score is the mean s over the 3. The offset distribution and the patch area are reported. Patches may still cover cars, signals or kerbs; this is acknowledged as a limitation |
| PedOnly | Pixels inside the 1.5× expanded target box kept **at their original location and scale**; everything else gray 128; outline kept |
| BoxOnly | Gray canvas + red outline only |
| Gray | Gray canvas, no outline |

**Speed factor S (2 levels).** On: "Over the last 0.5 seconds, the car's speed changed from v0 km/h to v1 km/h." Off: sentence removed.

**E1 grid:** V × S = **12 conditions**.

**E2 counterfactual speed.**
- Image: Full.
- Speed text: the (v0, v1) of a donor track drawn from PIE test S1 with |v0_donor − v0| ≤ 5 km/h, ||Δv_donor| − |Δv|| ≤ 2 km/h (matched magnitude) and sign(Δv_donor) ≠ sign(Δv). Recipients with |Δv| < 1 km/h have no defined sign and are excluded.
- Name: **matched-trajectory sensitivity analysis**. It measures sensitivity to speed-text replacement, which is distinct from predictive reliance on speed (E1/E3) and from causal contribution (not claimed).
- Donor drawn with seed 0. Tracks with no donor are excluded (report n).
- A second, "same-sign" donor gives a placebo counterfactual.

**E3.** {Full, Gray} × S on/off under S2 windows. The same 4 conditions on the S3 subset come free from E1.

**E5.**
- Answer order: both orders are scored everywhere; the order effect is reported.
- Blur variant (Gaussian σ = box height/4) of PedMask+S and AreaMask+S.
- Second model on the core 8 conditions (V ∈ {Full, PedMask, AreaMask, Gray} × S).

## 6. Models and prompt

- **Primary:** Qwen2.5-VL-3B-Instruct.
- **Second family:** InternVL3-2B.
- **Optional:** Qwen2.5-VL-7B (4-bit) on the core 8 conditions.
- Pin the HF revisions.
- The prompt is fixed by the pilot (see `pilot.md` §3). No prompt search on test.

## 7. Score and metrics

- **Score:** `s = log P(Yes) − log P(No)` (sequence log-likelihood if multi-token), averaged over the two answer orders.
- **Primary metric:** ROC-AUC of s.
- **Naming.** Gray+S is called the *speed-conditioned image-blind* condition. It still receives the task text, so it is not a "speed-only model". Non-inferiority of Gray+S means the image is not needed for comparable discrimination *under this protocol*. It does not mean the model never uses vision.
- **Secondary metrics:**
  - PR-AUC (comparable with Shekh);
  - Brier score and reliability diagrams for p = σ(s). These are reported to expose miscalibration and one-class collapse, not as a hypothesis;
  - balanced accuracy at a threshold fixed on PIE val per model × condition;
  - yes-rate;
  - the positive rate.

**E2 metrics (paired score change)**
- Δs_i = s_i(CF) − s_i(orig).
- Mean and median, with a bootstrap CI.
- Fraction with sign(Δs_i) matching the expected direction (deceleration → more "Yes").
- Placebo-donor comparison.
- Label-flip rate at the val threshold (secondary).

## 8. Hypotheses and tests

| H | Contrast | Test | Direction / margin |
|---|---|---|---|
| H1 | AUC(Gray+S) − AUC(Full+S), S1 | Non-inferiority | Supported if the lower 95% bound > −0.03 |
| H2 | [AUC(Full+S) − AUC(PedMask+S)] − [AUC(Full+S) − AUC(AreaMask+S)] = AUC(AreaMask+S) − AUC(PedMask+S) | Two-sided, CI excludes 0 | Repeated with S off |
| H3 | Mean Δs (E2) vs the placebo-donor mean Δs | Paired bootstrap; CI of the difference excludes 0 | Sensitivity analysis, not causal attribution |
| H4 | Speed gain G = AUC(Full+S) − AUC(Full): G_S1 vs G_S2, and G_S1 vs G_S3 | Bootstrap CI of G_S1 − G_S2, and of G_S1 − G_S3 | Supported if the CI excludes 0 (positive) |
| H5 | AUC(B-LR or B-GRU) − AUC(VLM, Full+S) | Non-inferiority | Lower bound > −0.03 |

**Descriptive contrasts (no hypothesis test; reported with CIs)**
- AUC(PedOnly+S) vs AUC(PedMask+S): pedestrian vs scene.
- AUC(BoxOnly) vs AUC(Gray): box geometry.
- AUC(Full) vs AUC(Gray): total visual information.

**Multiplicity family (fixed now, 7 primary tests, Holm at α = 0.05, primary model only):**

| Test | Contrast |
|---|---|
| T1 | H1 non-inferiority |
| T2 | H2 with speed on |
| T3 | H2 with speed off |
| T4 | H3 real-donor vs placebo |
| T5 | H4: G_S1 − G_S2 |
| T6 | H4: G_S1 − G_S3 |
| T7 | H5 non-inferiority |

All descriptive contrasts, the second model and the JAAD runs are reported without correction and labelled as such.

**Pilot vs confirmatory.** The pilot's G2 thresholds (A, B±, C in `pilot.md`) are directional go/no-go rules on point estimates. They are **not** the confirmatory tests and do not change after the pilot. The confirmatory decisions are T1–T7 only.

**H5 framing.** The structured baseline is trained on PIE labels and the VLM is not. H5 asks whether a simple structured predictor matches the VLM. It is a reference point, not evidence that VLMs are intrinsically worse. B-GRU is reported as a distribution over 5 seeds (median and range); the median is used in T7.

## 9. Statistics

- **Bootstrap:** paired and cluster-resampled by **video** (all tracks of a resampled video together), 5,000 resamples, percentile CIs.
- **Same resample indices** across all conditions of a contrast.
- **Cluster count.** PIE clips are about 10-minute chunks, so set03 gives only a few dozen clusters at most. Print the exact count (`fast_setup.py` prints it).
  - The **primary** CI is a clip-cluster percentile bootstrap.
  - **Sensitivity checks:** (i) a track-level paired bootstrap; (ii) DeLong's paired test for AUC differences; (iii) leave-one-clip-out jackknife ranges.
  - If the primary and sensitivity results disagree in sign or significance, the result is reported as **fragile**.
  - If there are fewer than 15 clusters, the cluster bootstrap's lower coverage is stated as a limitation.
- **S2 vs S1 track sets differ.** For H4, compute G within each protocol on its own tracks. Resample videos jointly, using videos present in both.
- **Precision.** With PIE test at about 719 tracks (≈ 200 positives, to be confirmed), a single AUC has SE ≈ 0.02 and a paired difference ≈ 0.01–0.015. So a 0.03 margin is resolvable. Rerun this estimate with the actual counts once the S1 sample list exists.

## 10. Baselines (E4)

| ID | Inputs | Model |
|---|---|---|
| Majority / always-cross | none | constant |
| B-LR | 10 hand features (speed + last box + box motion) | logistic regression |
| B-GRU | 16-step sequences of box (4) + speed (1) | 1-layer GRU (32 units), 5 seeds, early stopping on val |
| B-Box | box sequence only | GRU, as above |

B-Box against the B-GRU with speed gives a trained-model speed gain on the same S1/S2 tracks. That is a direct bridge to Shekh's result.

## 11. Compute plan

Per-pass cost is measured in the pilot. The estimates below assume 1.5 s per pass on a T4.

| Block | Passes | GPU-h |
|---|---|---|
| E1, Qwen-3B: 719 × (12 + 4 extra AreaMask offsets) × 2 | 23.0k | 9.6 |
| E2 + placebo: 719 × 2 × 2 | 2.9k | 1.2 |
| E3 S2: ~650 × 4 × 2 | 5.2k | 2.2 |
| E5 blur: 719 × 2 × 2 | 2.9k | 1.2 |
| Second model, core 8: 719 × 8 × 2 | 11.5k | 4.8 |
| **Total** | **≈ 46k** | **≈ 19** |

- **Parallelisation:** shard by track ID over 2–3 Kaggle sessions. Each session writes a `scores_shard_k.parquet`, and the shards are merged locally. Frames are pre-extracted to a Kaggle dataset.
- **The RTX 3050** runs the CPU baselines, the analysis and the renderer QA only.

## 12. Outputs

1. **Table 1 (E0).** Published VLM PID results vs majority and always-cross, with the dataset positive rates.
2. **Table 2.** AUC (95% CI) for 12 conditions × 2 models, plus the baselines and the positive rate.
3. **Figure 1.** ΔAUC from Full+S for each condition (forest plot), per model.
4. **Figure 2.** Speed gain G under S1/S2/S3 for the VLM and for B-GRU.
5. **Figure 3.** The E2 Δs distribution, real vs placebo donors.
6. **Release:** code, sample lists, the renderer and `prereg.md`.

## 13. Threats to validity and mitigations

| Threat | Mitigation |
|---|---|
| Masking changes image statistics | AreaMask control; blur variant |
| The model fails to perceive small pedestrians at the chosen resolution | Report AUC by box-height tercile (Kotseruba's small-box effect) |
| Labels: crossing ≠ intention | Primary = crossing action; intention re-score separately |
| Speed text encodes the driver's reaction | S3 subset; optional lagged speed |
| Window sampling drives speed effects | S2, aligned with Shekh |
| Prompt overfitting | Prompt fixed on val; one template; no test-time tuning |
| Two small models do not generalise to GPT-4o / Gemini | State the scope. Optional: 100-track API spot-check of Full+S vs Gray+S if the collaborators have credits |
| Answer-order bias | Both orders scored and averaged; effect reported |

## 14. Freeze checklist (before PIE test)

- [ ] Pilot report committed with a GO / CONDITIONAL GO decision.
- [ ] Shekh et al. PDF read; S2 procedure finalised.
- [ ] Prompt, canvas, model revisions and seeds in `config.yaml`.
- [ ] S1/S2/S3 sample lists for PIE test generated and hashed. **Scores not yet computed.**
- [ ] Hypotheses, margins and analysis code (run on val outputs) committed as `prereg.md` + `analysis.py`.

# Full Experimental Setup

*Reading the Driver: Leakage, Timing, and Human-Reaction-Referenced Anticipation in Pedestrian Crossing Prediction*

> **Revision (2026-11-01), after a second review:**
> - pedestrian attribution of onsets;
> - matched-TTE primary comparison;
> - oracle vs. online truncation;
> - persistence-based alarm calibrated on validation;
> - track-clustered G2;
> - pseudo-onset features for negatives;
> - scale-normalised crops;
> - a pre-specified primary endpoint;
> - a prioritised model zoo.

This document specifies **every experiment in the full paper**: data, preprocessing, models, training, evaluation, statistics, compute and outputs.
- The idea and its motivation are in `idea.md`.
- The go/no-go pilot is in `pilot.md`.

**Run the full suite only after the pilot returns GO or NARROW.**

---

## 1. Overview

| Exp | Question | Status in paper | Depends on |
|---|---|---|---|
| **E0** | Is the benchmark contaminated by the driver's reaction, and is that measurable? | Core (gates) | — |
| **E1** | Do established models depend on post-reaction information? (diagnosis, leakage curves, re-ranking) | **Core** | E0 |
| **E2** | Is the right fix "earlier speed" rather than "less speed"? | First remedy | E0, E1 |
| **E3a** | How far ahead of the human driver can models anticipate? | **Core** | E1, E2 |
| **E3b** | Does the driver's reaction help as a training-only teacher? | Conditional | E0 |
| **E4** | Mechanism: which modality carries the leak, before vs. after $t_r$? (bottleneck fusion) | Mechanism section | Pilot, E1 |
| **E5** | Transfer across datasets | Exploratory | E1, E2 |
| **A** | Leaderboard rigour (seed and track variance) | Appendix | E1 |

**Primary claim to earn:** *when* driver-response information becomes available changes the measured performance of established models, and with it the conclusions researchers draw from the benchmark (rankings, cue importance). This must hold after controlling for time-to-event, track phase, distance, scene and pedestrian behaviour.

**Pre-specified primary endpoint (fixed before any test evaluation):**
- **Quantity:** the paired AUC drop from **pre-reaction to straddling windows** for the priority-1 E1 models.
- **Onset:** the **default onset** definition, on the **high-confidence pedestrian-responsive** subset (`ped_hi`).
- **Construction:** **matched-TTE across tracks** (§4.3), adjusted for box height, pedestrian motion, occlusion and scene.

**Robustness (secondary):**
- the onset sweep (lo/hi);
- all detector onsets (`ped_any`);
- the within-track contrast;
- individual Δ bins;
- placebo onsets;
- standard vs. phase-matched negatives;
- the bottleneck Δφ (E4).

---

## 2. Data

### 2.1 Datasets
| Dataset | Role | Ego signal | Notes |
|---|---|---|---|
| **PIE** | Primary: all experiments | Per-frame OBD speed, accelerations | Official train/val/test sets; loader truncates at `crossing_point` |
| **JAAD** (beh, all) | Secondary: E1, E3a, E5 | Per-frame vehicle-action tags (5 categorical states) | Coarse onset from "decelerating"/"stopped" after "moving"; reported separately |
| **IDD-PeD** | E5 transfer | OBD at 10 Hz (interpolate to 30 fps) | Unstructured traffic; check access and licence |
| **PSI 2.0** | Optional E1 row | Check whether ego telemetry exists | Only if telemetry is available for onsets |

### 2.2 Labels and protocol
- **Label:** the crossing **action**, as in the WACV'21 task, not the intention ratings.
- **Window protocol (WACV'21):**
  - 16-frame observation, ending 30–60 frames before the event;
  - overlap 0.6 (PIE) / 0.8 (JAAD);
  - the event is `crossing_point`, or the track end for non-crossers.
- **Splits:** official, at track level. **Validation is used for model selection; the test set is never used for it.** The WACV'21 code comments out validation, so it must be restored.

### 2.3 Preprocessing (shared with the pilot; see `pilot.md` §N0–N1)
- **Scale-normalised crops:** pedestrian-centred, fixed per-track scale, 224², with context margin. Extracted locally. They are **not** background-stabilised, so parallax and ego motion survive in the margin pixels.
- **Background-stabilised crops (variant):** the same crops, warped by the per-frame background homography (below), to remove camera motion. Used to test whether visual encoders read ego motion from the background.
- **Context crops:** 2× and 4× box margin, for the scene-context models.
- **Pose:** top-down pose estimation on the given boxes (RTMPose or ViTPose via mmpose), 17–19 joints, identical for every skeleton model including LIM.
- **Box tracks:** $(c_x, c_y, w, h)$ normalised, plus per-frame deltas.
- **Ego-motion-compensated box track:** estimate a per-frame background homography (ORB features + RANSAC on the background, with the pedestrian box masked out). Express the box centre in the background-stabilised frame.
- **Speed:** OBD in m/s.
  - **Oracle truncation:** $\tilde v(t) = v(\min(t, t_r-\delta))$, using the offline $t_r$.
  - **Online truncation:** freeze speed at the frame where the **causal** detector fires.
  - Negatives use pseudo-onsets in both cases. **No mask indicator.**

---

## 3. Deceleration onset $t_r$ (shared definition)

- **Detector:** Savitzky–Golay smoothing (0.5 s, order 2) → $a(t)$. $t_r$ is the first time $a < -a_{th}$ holds for at least $T_{min}$, with speed ≥ 1 m/s.
  - Defaults: $a_{th}=0.7$ m/s², $T_{min}=0.3$ s.
  - Sweep: $a_{th} \in \{0.3, 0.5, 0.7, 1.0\}$, $T_{min} \in \{0.2, 0.3, 0.5\}$.
- **Exclusions → placebo onsets:** onsets during an ego-lane red/amber light, or with a lead vehicle in the near zone.
- **Strata:** reacting / non-reacting / stationary.
- **Uncertainty:** $[t_r^-, t_r^+]$ = the sweep range, widened by the validated median timing error.
- **Validation:**
  - two annotators on ~100 reacting + 20 non-reacting tracks;
  - inter-annotator agreement (ICC(2,1), median abs diff);
  - detector precision/recall and timing error;
  - OBD–video lag estimate.
- **Cross-check:** compare against the brake-onset method of Liu, Engström & Markkula (arXiv 2507.17943) on the same tracks.
- **Terminology:** this is **deceleration** onset. PIE has no brake-pedal signal.
- **Pedestrian attribution (mandatory).** Two annotators independently view −2 s to +1 s around **every test-split onset** plus a stratified sample of train onsets. Labels:
  1. pedestrian-responsive;
  2. non-pedestrian (cut-in, speed bump, turn or intersection approach, other obstacle, general slowing);
  3. ambiguous.

  Report Cohen's κ and detector precision for "pedestrian-responsive".
  - **`ped_hi`:** both annotators say pedestrian-responsive. Used for the primary analysis.
  - **`ped_any`:** all detector onsets, labelled "ego deceleration onset".
  - Non-pedestrian onsets join the placebo set.
  - Claims about "reaction to the pedestrian" are made only on `ped_hi`.
- **Causal (online) detector.** The same rule with a one-sided filter (causal Savitzky–Golay or EMA, no future frames). Report the distribution of detection delay relative to the offline $t_r$. It is used for online truncation (E2) and for the ADAS deployment case.

---

## 4. Evaluation splits and confound controls

### 4.1 Splits
| Split | Definition |
|---|---|
| **Standard** | All WACV'21 test windows |
| **Pre-reaction** | Windows ending ≤ $t_r^- - \delta$ ($\delta=0.2$ s), plus non-reacting tracks |
| **Straddle** | Windows containing $t_r$ |
| **Post** | Windows starting after $t_r$ (descriptive) |
| **Placebo** | Windows straddling a placebo (non-pedestrian) onset |
| **Chen-style** | Constant-speed subset, speed bands 0–15 / 15–30 / >30 km/h (Chen'25 replication, to quantify its selection bias) |
| **Stationary** | Ego stationary at appearance (separate stratum) |

### 4.2 Mandatory controls (applied to the pre-reaction, straddle and placebo splits)
1. **TTE matching:** re-sample negatives to the positives' TTE histogram (0.25 s bins).
2. **Track-end (phase) matching:** match on time-to-track-end quantiles, the Shekh control. Time-to-track-end is also added as a covariate in all regression analyses.
3. **Distance / visibility / scene / behaviour:** match or stratify on box height at window end, occlusion, signalised vs. unsignalised, crosswalk presence, and pedestrian motion state.
4. **Matching specification fixed before seeing results:**
   - exact cell matching, negative reuse ≤ 2, positives never dropped;
   - matched vs. unmatched composition reported.
5. **Every headline result** is reported under both standard and phase-matched negatives, at the default, lo and hi onsets, and on `ped_hi` and `ped_any`.
6. **Negatives always use pseudo-onsets** (drawn from the positives' onset-relative distribution) for any onset-relative feature or truncation. Whether a track has an onset must never encode the label. A has-onset probe must be at chance.

### 4.3 Pre vs. straddle construction (critical)
Track-level resampling handles dependence between windows. It does **not** make the pre and straddle populations comparable.
- **Primary: matched-TTE across tracks.** Within any one track, the pre-reaction window is always earlier, with a larger TTE, than the straddling window, so a pure within-track contrast is perfectly confounded with TTE. Because $t_r$ falls at different times relative to the event in different tracks, at the same TTE (0.25 s bins) some tracks' windows are pre-reaction and others straddle.
  - Compare those, matched or regression-adjusted for box height, pedestrian motion, occlusion and scene.
  - Estimate with a paired track bootstrap over TTE-bin-stratified pairs.
- **Secondary: within-track.** For reacting tracks with both a pre and a straddling window, take the paired difference, fitted in a mixed model with TTE as a covariate and a random intercept per track.
- **Report both.** The secondary must agree in sign for a claim to stand.

---

## 5. Models

### 5.1 Model zoo (E1)

**Priority 1 (core, run first):** speed-only GRU; box-only; box + speed GRU; PCPA; LIM (+ LIM-decel); DINOv3-L temporal model; time-to-track-end probe.

**Priority 2 (only if the priority-1 results hold):** SingleRNN, PedGraph+, ACIT or PIT, Qwen2.5-VL-7B.

| Family | Model | Inputs | Implementation |
|---|---|---|---|
| Cue-only | Speed-only GRU | speed | ours |
| | Box-only transformer (Achaji'22 style) | box | ours |
| | Box + speed GRU | box, speed | ours |
| | Time-to-track-end only | scalar | logistic (confound probe) |
| Recurrent / 3D-CNN | PCPA | C3D crops, box, pose, speed | PyTorch re-implementation of the WACV'21 repo |
| | SingleRNN | box, pose, speed, crop features | PyTorch re-implementation |
| Skeleton | PedGraph+ | pose, speed, local context | official code or re-implementation |
| Fusion transformer | ACIT or PIT | per paper | official code if available; otherwise skip |
| Debiased | LIM (Chen'25) | skeleton | re-implementation from the paper spec (below) |
| | LIM-decel | skeleton | LIM with an adversary on 3-class deceleration state |
| Frozen foundation | DINOv3-L crop tokens + temporal head | crops | ours (shared with the pilot) |
| VLM | Qwen2.5-VL-7B zero-shot, with/without a speed prompt | 8 frames + prompt | 4-bit, fp16 compute; one window per test track |

**LIM spec (from the paper):**
- 31 frames over 1–2 s, hidden dim 64;
- AttentionModule ×6 at joint level and ×6 at part level, plus a global level;
- 4 dilated TCN layers;
- AdamW 1e-5, OneCycle up to 1e-3, weight decay 1e-2, batch 512, 100 epochs;
- $\omega_c=\omega_v=1$, sweep $\omega_u \in \{10^{-3}, 10^{-2}, 10^{-1}, 1, 10, 100\}$.

**Reproduction check:** report our LIM under their protocol next to their Table I (PIE Acc 0.91, AUC 0.96).

### 5.2 Speed-handling variants (E2)
Shared backbones:
- **B1:** box + pose + speed GRU;
- **B2:** a small transformer on the same inputs.

| Variant | Speed handling |
|---|---|
| Full | raw speed |
| None | speed removed |
| **Truncated, oracle** | $\tilde v$ held at the offline $t_r-\delta$; pseudo-onsets for negatives. Upper bound |
| **Truncated, online** | Speed frozen when the causal detector fires. Deployable for ADAS |
| **Truncated + compensation** | Truncated, plus the ego-motion-compensated box track |
| **Random truncation** | truncated at a random time drawn from the $t_r$ distribution, **matched on truncation-length distribution** |
| History dropout | ChauffeurNet-style: drop the speed history on 50% of samples |
| Conditioned adversary | Wen'20, adapted: the adversary sees pre-reaction speed and predicts the post-reaction deceleration residual |
| Speed-prediction branch | Codevilla'19. **Negative control** (expected to hurt on pre-reaction) |
| Keyframe weighting | Wen'21: upweight samples a speed-only model misclassifies (top 10% ×5) |
| LIM / LIM-decel | adversarial removal |

### 5.3 Driver-teacher (E3b)
- **Backbone:** B1 without speed input. Trained on pre-reaction windows only.
- **Auxiliary hazard head:** time-to-driver-reaction $\tau = t_r - t_{end}$ in 0.25 s bins.
  - Discrete-time survival loss.
  - Right-censored at the event for non-reacting tracks.
- **Loss:** $\mathcal{L} = \mathcal{L}_{cross} + \lambda \mathcal{L}_{hazard}$, with $\lambda \in \{0.1, 0.3, 1\}$.
- **Ablations:**
  - a binary "decelerates within 1 s" target instead of the hazard;
  - a filtered teacher (pedestrian onsets only) vs. an unfiltered one (all onsets).

### 5.4 Bottleneck fusion (E4)
As specified in `pilot.md` §N2.1, scaled up:
- **Modalities (5):** DINOv3 crop tokens, box track, speed (full or truncated), gaze (Gaze-LLE output: gaze vector plus a looking-at-ego score), body orientation (from pose/mesh; orientation and joint angles only, **no position**).
- **Fusion:** MBT bottleneck, $L=4$, $d=256$; $B \in \{1, 2, 4, 8, 16\}$; fusion layer $L_f \in \{1, 2, 3\}$.
- **Training:** modality dropout $p=0.3$ with learned null tokens.
- **Baselines:** late fusion; pairwise cross-attention.

---

## 6. Experiments

### E0 — Feasibility gates
The pilot's E0, at full scale. Gates G0–G4 as defined in `pilot.md` §N1.5:
- G0: contamination $\rho \ge 10\%$.
- G1: coverage ≥ 30% on `ped_hi`, timing error ≤ 0.3 s, ICC ≥ 0.7, attribution κ ≥ 0.6.
- G2: incremental signal beyond TTE, phase, box height and scene.
  - Inference is **track-clustered**: a cluster bootstrap of the log-likelihood improvement, or GEE clustered by track. An ordinary likelihood-ratio test is not used.
  - Paired track-bootstrap ΔAUC.
  - Negatives' post-onset features are computed at their pseudo-onsets.
  - The has-onset probe must be at chance.
- G3: power from independent track counts and paired predictions.
- G4: robust discontinuity vs. placebo onsets.

**Outputs:**
- $\rho$ per class, per dataset, per onset variant;
- coverage; validation metrics;
- Chen-style subset statistics (size, crossing rate, TTE distribution) next to the pre-reaction split.

### E1 — Diagnosis
**Protocol:**
- Train every model in §5.1 on the standard train split (unmatched), 5 seeds, with early stopping on val. Priority-1 models come first.
- Evaluate on all splits in §4.1, under both negative regimes, at all three onset variants, and on `ped_hi` / `ped_any`.

**Measurements:**
0. **Primary endpoint:** the pre → straddle paired AUC drop (§1), using the matched-TTE across-tracks construction (§4.3). The within-track contrast is secondary.
1. AUC / F1 / accuracy / balanced accuracy per split, each with a track-clustered 95% CI.
2. **Leakage curves:** AUC vs. $\Delta = t_r - t_{end} \in [-2, +3]$ s in 0.5 s bins, per model.
   - Also computed around placebo onsets.
   - Also computed with time-to-track-end as a stratifier.
3. **Rank changes** between the standard and pre-reaction splits: Kendall τ with a bootstrap CI.
4. **Specific checks:**
   - Does LIM show a step at $\Delta=0$? Does LIM-decel remove it?
   - Does the step survive the track-end control?
   - Is the step at pedestrian onsets larger than at placebo onsets?
5. **Speed reliance $R_m$:** the AUC drop under graded speed/ego-motion ablation (0 / 50 / 100%).
6. **VLM row:** with vs. without a speed prompt, on pre-reaction vs. straddle windows.

**Success:**
- a step at $\Delta=0$ that survives all §4.2 controls and the onset uncertainty, in ≥ 2 families;
- at least one widely used model loses a meaningful paired ΔAUC (CI excluding 0);
- ranks change;
- placebo vs. pedestrian onsets characterised.

### E2 — "Not less, earlier"
**Protocol:**
- Train every §5.2 variant on both backbones, 5 seeds, identical hyperparameter search per arm.
- Evaluate on **both** the standard and pre-reaction splits.

**Key framing:** on pre-reaction windows (ending before $t_r-\delta$), full and truncated speed are **identical test inputs**. Every difference between those arms is a **training effect**, and is reported as such.

**Measurements:**
- Paired comparisons on the pre-reaction split:
  - Truncated (oracle) vs. None, Full and Random truncation;
  - Truncated vs. each copycat fix.
- **Oracle vs. online:**
  - the detection-delay distribution;
  - AUC on windows before vs. after the online trigger;
  - the gap between online and oracle;
  - the share of the oracle benefit that the online version retains.
- Ranking inversion between the standard split (where Full should win) and the pre-reaction split.
- **Mask-leak probe:** a logistic model on truncation length or pattern alone must score test AUC within [0.45, 0.55].
- **Deployment check:** feed unfrozen AV-style deceleration (post-$t_r$ speed) into the Truncated model and report the degradation. This justifies the *freeze-at-own-onset* deployment rule.
- **Deployment cases (stated in the paper):**
  - **AV:** the planner knows its own deceleration command, so the freeze point is exact with zero delay; this corresponds to the oracle condition.
  - **ADAS in a human-driven car:** the freeze point comes from the causal detector; this corresponds to the online condition.

**Kill / narrow:**
- Truncated ≤ Random truncation → the onset-specific claim fails ("generic regularisation").
- Truncated ≤ None → pre-reaction speed adds nothing.

### E3a — Anticipation gain (core)
**Protocol:**
- Run streaming inference over each full PIE test track: a sliding 16-frame window advanced 1 frame at a time.
- Apply this to every E1 and E2 model.

**Definitions:**
- **Alarm rule (deployable, no future information):** the alarm fires at the first time $p(\text{cross}) > \theta$ has held for $k$ consecutive frames. Pre-specified $k = 8$ (~0.27 s); $k \in \{4, 15\}$ as robustness. $t^\ast$ is that firing time.
- $\theta$: set for a fixed false-alarm rate per minute ∈ {0.5, 1, 2}, **calibrated on the validation streams** and frozen before test.
- **Wording:** this is a **human-reaction reference** (the logged driver's deceleration onset plus a literature reaction-time band). It is **not** a measured human baseline.
- $G = t_r - t^\ast$.
- $G_{perc} = (t_r - RT') - t^\ast$, with $RT' \in [0.9, 1.9]$ s (perception-to-deceleration).
- **Actionable lead time:** $t_{brake} = t_c - d_{stop}(v_0)/v_0$, using the pre-reaction speed $v_0$, $t_{react}=1.0$ s, $a_{comf}=3$ m/s².

**Report:**
- the share of validated crossing tracks with $G>0$ and with $G_{perc}>0$; median $G$;
- curves across $RT'$ and the onset uncertainty;
- actionable recall;
- whether the ranking differs from AUC and from the Diving Deeper earliness score;
- coverage (the share of crossing tracks with a valid $t_r$).

### E3b — Driver teacher (conditional)
**Protocol:**
- §5.3 variants, 5 seeds.
- Evaluate pre-reaction AUC and E3a metrics.

**Inclusion rule:** include in the paper only if teacher > no-teacher on pre-reaction AUC or $G$, with paired CIs excluding 0. Otherwise move it to follow-up work.

### E4 — Mechanism: bottleneck attribution
**Protocol:**
- §5.4 grid: $B \in \{1,2,4,8,16\}$ × $L_f \in \{1,2,3\}$ × speed {full, truncated} × 3 seeds.
- Baselines × speed × 3 seeds.

**Measurements:**
- **Modality Shapley values** over 5 modalities ($2^5=32$ null-token subsets), per split.
  - Value function: the **true-class logit margin** $z_y - z_{\neg y}$.
  - $\Delta\phi_m = \phi_m^{straddle} - \phi_m^{pre}$, computed under the matched-TTE across-tracks construction (§4.3), with paired track-bootstrap CIs. The within-track version is secondary.
  - The same computed around placebo onsets.
- **Capacity curve:** $\phi_m$ vs. $B$. When capacity is scarce, does the model spend it on vehicle-side or pedestrian-side cues, and does that flip at $t_r$?
- **Ego-decodability probe per modality:** a linear probe from each modality embedding to whether the ego is decelerating. This measures residual leakage in the "pedestrian-only" streams: crop margins, gaze scene input, box residuals.
- **Attention flow:** descriptive only.

**Success criteria:**
- the sign of $\Delta\phi_{\text{speed/box}}$ is stable across $B$, $L_f$ and the onset variants;
- truncation reduces $\Delta\phi_{\text{speed}}$;
- the bottleneck model's standard-split AUC is within the CI of the best baseline.

**Naming:** "leakage-controlled", never "leak-free".

### E5 — Transfer (exploratory)
- **Directions:**
  - PIE → IDD-PeD zero-shot;
  - PIE → JAAD, with OBD speed mapped to JAAD's 5 states: thresholds on $v$ and $a$ fitted on PIE to mimic JAAD tag frequencies.
- **Models:** E2 variants (Full / Truncated / None) and the E1 zoo.
- **Report:** transfer AUC; the label-prior term (on F1 and calibration, since AUC is invariant to label shift); the perception term (GT vs. detected boxes).
- **Interpretation guard:** both datasets are human-driven, so transfer **cannot** reveal reaction-reading. Descriptive only.

### A — Rigour appendix
- Seed variance (5 seeds) and track-clustered CIs for every model in E1.
- Document:
  - baseline drift across published papers (PCPA's PIE AUC is reported anywhere from 0.85 to 0.91);
  - the WACV'21 test-set selection issue;
  - window dependence (6 windows per track on PIE, 11 on JAAD).
- Cite Shekh's repo and Gesnouin'22 for the methods; no novelty is claimed here.

---

## 7. Statistics (applies everywhere)
- **Unit of resampling:** the pedestrian track, never the window.
- **CIs:** track-clustered bootstrap, 2,000 resamples, percentile 95%.
- **Comparisons:** **paired** on identical test tracks (paired track bootstrap; paired DeLong as a cross-check).
- **Multiple comparisons:** Holm correction within each results table.
- **Seeds:** 5 per arm (3 in E4). Report mean ± sd, plus the CI of seed-averaged predictions.
- **Pre-registration:** gate thresholds, the matching specification, splits, the **primary endpoint (§1)**, the alarm rule ($k$) and the attribution protocol are fixed in `config.json` before any test-set evaluation. Changes after unblinding are logged in `deviations.md`.
- **Primary vs. robustness:** one primary endpoint (§1). Everything else (onset sweep, `ped_any`, placebo onsets, Δ bins, within-track contrast, Δφ) is labelled robustness. Holm correction is applied within each robustness table, and no robustness result is promoted to a headline claim.
- **Clustered inference everywhere:** no test treats windows as independent. Regression tests (e.g. G2) use a cluster bootstrap or GEE clustered by track. Mixed models use a random intercept per track.
- **Attribution blinding:** onset attribution labels are completed before test results are inspected.

## 8. Training defaults
| Setting | Value |
|---|---|
| Precision | fp16 AMP (T4) |
| Optimiser | AdamW, lr 3e-4 (ours) / per paper (re-implementations), weight decay 0.05 |
| Schedule | cosine, warmup 5% |
| Epochs | 30–60 (ours), early stopping on val AUC, patience 5–8 |
| Batch | 128–512 depending on inputs |
| Class imbalance | inverse-frequency BCE weights |
| Hyperparameter search | same budget per arm: 8 random configs on val, then 5 seeds of the best |
| Augmentation | none on cached features; horizontal flip on crops for end-to-end models |

## 9. Compute (Kaggle 2×T4; estimates)
| Block | GPU-h |
|---|---|
| Features (DINOv3-L crops, C3D crops, pose) | 6–10 (plus local preprocessing) |
| E1 zoo × 5 seeds | 18–22 |
| E1 VLM zero-shot | 3–5 |
| E2 variants × 2 backbones × 5 seeds | 8–12 |
| E3a streaming inference | 2–3 |
| E3b teacher | 4–6 |
| E4 bottleneck grid + Shapley | 10–15 |
| E5 transfer (IDD-PeD features + eval) | 4–6 |
| **Total** | **~55–80 GPU-h** (≈ 2–3 weeks of Kaggle quota) |

## 10. Outputs and artefacts
```
data/        onsets.parquet, windows.parquet, onset_validation.json, config.json
features/    dinov3_crops/, c3d/, pose/
results/     e0_gates.json, e1_runs.csv, e1_leakage_curves.csv, e2_runs.csv,
             e3a_anticipation.csv, e3b_runs.csv, e4_shapley.csv, e4_delta_phi.csv,
             e4_ego_probe.csv, e5_transfer.csv, appendix_variance.csv
plots/       leakage curves, rank-change plot, G curves, capacity curves
release/     pre-reaction split definitions (per-track t_r, regime tags) + code
deviations.md
```
**Release plan:** publish per-track $t_r$ (all sweep cells), regime tags and matched negatives as a benchmark add-on, plus the evaluation code.

## 11. Risks (full study)
| Risk | Mitigation |
|---|---|
| Track-end confound explains the "leak" | G2; phase matching; time-to-track-end covariate everywhere |
| Onset errors create or blur the jump | Two-annotator validation; uncertainty intervals; sweep; G4 |
| Step reflects generic deceleration | Placebo onsets; report which claim holds |
| Onset correlates with distance/scene/behaviour | §4.2 matching and stratification |
| Truncation mask leaks the label | No indicator; pseudo-onsets; mask-leak probe |
| Gain is generic regularisation | Random-truncation control |
| Truncated model not deployable | Freeze-at-own-onset rule; unfrozen-deceleration check |
| "Pedestrian-only" streams still leak | Per-modality ego-decodability probe; "leakage-controlled" naming |
| Re-implementation gaps (PCPA, LIM) | Reproduce published numbers under their protocols first |
| Shekh manuscript expands to deceleration | Move fast; our onset timing, speed split and anticipation gain are absent there |
| Underpowered comparisons | Paired track-level stats; G3 power check |
| Onsets not caused by the pedestrian | Two-annotator attribution; primary analysis on `ped_hi`; "ego deceleration onset" wording for `ped_any` |
| Pre and straddle populations differ | Matched-TTE across tracks (primary) + covariate adjustment; within-track as secondary |
| Truncation relies on future knowledge | Oracle vs. online (causal detector); detection delay reported; AV vs. ADAS deployment cases |
| Alarm metric uses the future / test-calibrated θ | $k$-frame persistence rule; θ calibrated on validation |
| Visual tokens carry background ego motion | Scale-normalised vs. background-stabilised crop variants; ego-decodability probe |
| Forking paths | One pre-specified primary endpoint; all else robustness |
| Reproduction burden | Priority-1 zoo first; priority-2 only if the core holds; E3b and E5 optional |

## 12. Timeline (after pilot GO)
| Week | Work |
|---|---|
| 0 | Finish onset attribution labelling; freeze `config.json` (primary endpoint, $k$, matching, gates) |
| 1 | Full preprocessing (all crops, pose, C3D features; background-stabilised crop variant); restore the validation split; re-implement PCPA and LIM (SingleRNN only if priority 2 is triggered) |
| 2–3 | E1 (zoo, splits, leakage curves) + E3a |
| 4 | E2 |
| 5 | E4 |
| 6 | E3b (if time) + E5 |
| 7 | Appendix A, release package |
| 8–9 | Writing |
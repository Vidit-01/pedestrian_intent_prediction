# Crossing Before Passing: Pedestrian Crossing Prediction as a Competing-Risks, Censored Time-to-Event Problem

*Working title: "Crossing Before Passing: Censoring- and Competing-Risk-Aware Time-to-Event Modelling for Pedestrian Crossing Anticipation"*

Status: research idea, Nov 2026. **Not a confirmed result.** Only the annotation audit (§3) has been run, and its end-reason labels are heuristic and not yet verified against video (pilot gate G0). H1–H7 are untested; the pilot (`pilot.md`) has not been run. Experimental plan is in `experimental_setup.md`. The audit scripts and per-pedestrian tables used for §3 are in `audit/`.

---

## 1. Summary

The standard pedestrian crossing benchmark (Kotseruba et al., WACV 2021) defines the **event** as "the time the pedestrian starts to cross **or the last frame the pedestrian is observable** in case no crossing takes place". In the PIE annotations, a non-crosser's `crossing_point` is "the last frame − 3". So a *negative* label does not mean "this pedestrian will not cross". It means "**this pedestrian had not crossed by the time their track ended**".

Our audit of the PIE annotations (§3) shows why tracks end. Almost every non-crosser's track ends at the left or right image border while the ego vehicle is moving (median GPS speed 23 km/h). Crossers' tracks reach crossing onset with the ego almost stopped (median 1.4 km/h). **The binary label therefore records which of two events happened first: the pedestrian crossed, or the car drove past.** In JAAD, many tracks instead stop at the end of the video clip or under occlusion. That is ordinary right-censoring, and the binary protocol scores it as "not crossing".

Our proposal replaces the binary window classifier with a **discrete-time competing-risks hazard model with censoring**. At every moment a pedestrian is visible and has not yet crossed, the model estimates two hazards:
- **λ_cross(t | history):** the hazard that the pedestrian starts crossing in front of the ego vehicle in the next time bin.
- **λ_pass(t | history):** the hazard that the interaction ends without a crossing, because the ego passes or the pedestrian leaves the conflict zone.

Tracks ending for any other reason (clip end, occlusion, annotation stop) are **censored**. The quantity the benchmark scores is the cumulative incidence of crossing, $F_{\text{cross}}(h)$. It rises with λ_cross but falls with λ_pass: a pedestrian who would cross later is scored "not crossing" if the car passes first.

**Central claim to test.** A large part of what binary PID models learn, including the well-known ego-speed "shortcut" (Chen et al., T-ITS 2025) and the track-end sampling bias (the 2026 temporal-validity repository), is **λ_pass**. That is a property of the driver and the scene geometry, not the pedestrian. Separating the two hazards should give:
1. a crossing-hazard estimate that is less dependent on ego speed and more transferable;
2. calibrated "when will they cross" distributions, not one binary score;
3. an evaluation protocol in which **every pedestrian contributes at every moment they are at risk**, replacing event-anchored windows whose placement differs by class.

---

## 2. Motivation

| Problem in PID evaluation | Evidence | Response in this project |
|---|---|---|
| **Negatives are defined by track end, not by behaviour** | WACV'21 benchmark text; PIE README: `crossing_point` = "last frame − 3" for non-crossers; Diving Deeper (Rasouli et al., IV 2024) restates the same definition | Track end is a **typed outcome**: passed (competing event), or censored (clip end, occlusion, annotation stop) |
| **Class-dependent window placement** | Temporal-validity repo (Sept 2026): frames from anchor to track end are 32–62 for non-crossers vs 88–6,606 for crossers; this nuisance alone gives AUC = 1.0. Phase-matched resampling reduces it only to 0.79 "because negative tracks are shorter" | **Risk-set (landmark) sampling**: every pedestrian is a sample at every landmark while at risk, so no event-anchored windows are needed |
| **Ego speed dominates** | Speed-only AUC ≈ 0.83 on PIE (Azarmi'24); Chen'25 "causal confusion"; in the temporal-validity repo, LR on speed only gets 0.9335, falling to 0.8309 under phase matching | Hypothesis: ego speed mostly predicts **λ_pass** (how soon the car passes), not λ_cross. The decomposition makes this testable |
| **Censoring is scored as "not crossing"** | Our JAAD audit (§3): 41% of JAAD_all negatives end at the clip end, 14% under occlusion | Censoring-aware likelihood; sensitivity bounds for informative censoring |
| **One horizon, one number** | Binary AUC averages over TTE 1–2 s; accuracy drops by up to 20% as TTE grows 30→60 frames (WACV'21 Fig. 4a); Diving Deeper adds TTE-weighted metrics but stays binary | Full time-to-event distribution: horizon-consistent probabilities, time-dependent discrimination and calibration |
| **Recognition is mixed with anticipation** | Benchmark windows end 1–2 s before onset, but the pedestrian may already be walking toward the kerb | Stratify landmarks by pre-onset state (standing / walking / approaching) and report hazard skill per stratum |

---

## 3. Preliminary evidence: annotation audit (already run)

**What was run:** the official PIE and JAAD annotation interfaces (`pie_data.py`, `jaad_data.py`), with no video. For each pedestrian track we recorded:
- the crossing label;
- the final bounding box (is it within 3% of an image border?);
- the occlusion tag over the last 3 frames;
- whether the track ends at the last frames of the clip;
- PIE GPS speed at the track end, 60 frames before it, and at crossing onset.

Scripts and per-pedestrian CSVs are in `audit/`.

The heuristics are crude: the border margin, the occlusion flag and the use of GPS speed are all approximations. Visual verification is pilot gate P0b.

**PIE (1,842 pedestrian tracks: 519 crossers, 855 non-crossers, 468 "irrelevant")**

| | Crossers (1) | Non-crossers (0) | Irrelevant (−1) |
|---|---|---|---|
| `crossing_point` − last frame | median −237 frames (min −52, max −6,546) | −2 for almost all | −2 for almost all |
| Track ends at image border | 474 (91%) | **841 (98.4%)** | 449 (96%) |
| Track ends under full occlusion | 31 | 12 | 16 |
| Track ends at clip end | 4 | 0 | 1 |
| Track ends in image interior, visible | 10 | 2 | 2 |
| Ego GPS speed at track end (median, IQR; km/h) | 2.0 (0.2–8.5) | **22.9 (13.7–30.6)** | 13.7 (7.3–22.0) |
| Share with ego > 5 km/h at track end | 35.5% | **94.5%** | 83.1% |
| Ego speed at crossing onset (median, IQR) | 1.4 (0.2–8.2) | — | — |

**Reading.**
- In PIE, non-crossers' tracks almost always end because the **car drives past them**: they exit at a border while the ego is moving.
- Genuine censoring is rare (about 1.6% of non-crossers).
- So PIE's dominant problem is **competing risk, not censoring**. The negative label is "the car passed before any crossing".
- 45 of 519 crossers start crossing fewer than 46 frames after first appearance. They cannot form a 16 + 30-frame benchmark window and are silently dropped. That is a *left-truncation / delayed-entry* issue a hazard model handles natively.

**JAAD (686 behaviour-annotated pedestrians; 2,017 additional JAAD_all pedestrians)**

| How the track ends | JAAD_beh crossers | JAAD_beh non-crossers | JAAD_all extra pedestrians (all negatives) |
|---|---|---|---|
| Image border | 230 | 75 | 42.6% |
| **Clip end** | **256** | 16 | **40.6%** |
| Occluded | 8 | 0 | 14.1% |
| Interior, visible | 1 | 0 | 2.6% |

**Reading.**
- JAAD clips are short, so **right-censoring is common**: 41% of JAAD_all negatives were still in view when the clip ended.
- Scoring them as "not crossing" is a censoring bias, in the opposite regime from PIE.
- JAAD_beh non-crossers' `crossing_point` equals the last frame in only 40 of 91 cases. The definition for the rest is not documented, so compatibility must be checked before using JAAD event times.

**Conclusion for the reviewer's gate ("run E1 before building anything").** The audit supports the motivation, but in a refined form:
- PIE needs a **competing-risks** formulation.
- JAAD needs **censoring**.
- Both need risk-set sampling.

A pure "right-censoring" framing would have been weak on PIE (1.6%) and is replaced here.

---

## 4. Formulation

### 4.1 Data structure
- **Time.** For pedestrian $i$, time $t$ is measured in discrete bins of Δ = 6 frames (0.2 s at 30 fps), starting from the bin of first appearance $a_i$ (*delayed entry*).
- **Outcome** $(T_i, K_i)$, where $T_i$ is the bin of the first outcome and $K_i$ is its type:
  - **K = 1, cross:** crossing onset (`crossing_point` for crossers).
  - **K = 2, pass:** the track ends at an image border with the ego moving, without crossing. Variants for sensitivity: also include border exits with the ego stopped; treat "irrelevant" pedestrians as K = 2, or as a separate not-at-risk stratum.
  - **K = 0, censored:** the track ends for any other reason: clip end, occlusion, interior disappearance, annotation stop.
- **History** $\mathcal{H}_i(t)$: everything observed up to bin $t$:
  - box trajectory, optional pose, visual features;
  - ego speed and acceleration, in some variants only;
  - time since first appearance, as an explicit covariate in ablations.

### 4.2 Model: dynamic, discrete-time cause-specific hazards
At landmark bin $s$ (the end of an observation window), for horizon bins $u = 1..H$:

$$
\lambda_k(s{+}u \mid \mathcal{H}(s)) = P\big(T = s{+}u,\ K = k \;\big|\; T \ge s{+}u,\ \mathcal{H}(s)\big), \quad k\in\{1,2\}
$$

The hazards are produced by a softmax over {cross, pass, no event} for each future bin, which is a multinomial logistic hazard.

The survival and cumulative incidence functions follow:

$$
S(s{+}u) = \prod_{v=1}^{u}\big(1 - \lambda_1(s{+}v) - \lambda_2(s{+}v)\big), \qquad
F_1(s{+}u) = \sum_{v=1}^{u} S(s{+}v{-}1)\,\lambda_1(s{+}v).
$$

**Likelihood with censoring and delayed entry.** For each landmark $s$ at which pedestrian $i$ is in the risk set ($a_i \le s < T_i$):
- an event of type $k$ at $T_i$ contributes $\log \lambda_k(T_i) + \sum_{v<T_i}\log(1-\lambda_1(v)-\lambda_2(v))$;
- a censored track contributes only the survival terms up to its last observed bin.

This is the standard discrete-time competing-risks likelihood: multinomial-logit hazards with person-period expansion (Tutz & Schmid 2016), with the landmark structure of van Houwelingen (2007) for dynamic prediction. **Methodologically nothing is new; the novelty is the application and what it reveals.**

**Binary-compatible score.** $\hat p_{\text{cross}} = F_1(s{+}H)$ is directly comparable to a binary classifier's output on benchmark windows.

### 4.3 What is and isn't identifiable
- **Identifiable (Putter et al. 2007):** cause-specific hazards and cumulative incidence functions, without assuming the two risks are independent.
- **Not identifiable from these data:** the "net" crossing hazard if the car never passed. Treating "pass" as censoring would estimate that only under an independence assumption that is false here, because the driver reacts to the pedestrian. We report cause-specific hazards and CIFs only, and say so.
- **Interpretation.** λ_pass is endogenous: drivers slow down for pedestrians who look like they will cross. So λ_cross and λ_pass are *predictive* decompositions, not causal ones. The claim is "binary models mostly predict exposure", **not** "ego speed has no causal role".
- **Informative censoring.** In JAAD, clip boundaries were chosen by annotators around interactions, and occlusion may correlate with behaviour. We bound its effect with sensitivity analyses: censored treated as crossing at the next bin, or as never crossing.

---

## 5. Hypotheses

| ID | Hypothesis | Test | Falsified if |
|---|---|---|---|
| **H1 Exposure explains binary scores** | On standard benchmark windows, much of a binary model's discriminative signal is predictable from **remaining exposure** (time until "pass") | (a) AUC of an exposure-only model (predicted time-to-pass from ego speed and box growth) on benchmark labels; (b) partial correlation of binary logits with $\hat F_2$ vs. with $\hat\lambda_1$; (c) binary AUC drop under the phase-matched control and on risk-set landmarks | Exposure-only AUC < 0.75, **and** the binary AUC drop under exposure matching < 0.03 |
| **H2 Formulation, not capacity** | With the *same* backbone and features, a competing-risks head matches a binary head on standard windows (non-inferior) and beats it on exposure-matched and landmark-based evaluation | Paired comparison, same encoder | Worse on standard windows by > 0.02 AUC, or no gain anywhere |
| **H3 Ego speed belongs to λ_pass** | Removing ego speed hurts λ_pass prediction much more than λ_cross prediction | Cause-specific time-dependent concordance, with vs. without ego speed | Equal or larger drop for λ_cross |
| **H4 Censoring bias (JAAD)** | Treating censored tracks as negatives under-estimates crossing incidence and biases calibration | Aalen–Johansen CIF vs. naive proportions; CIF calibration of naive vs. censoring-aware models | Difference < 3 percentage points at 3 s |
| **H5 Horizon consistency** | Binary models trained per TTE give non-monotone or inconsistent probabilities across horizons; CIFs are monotone by construction and calibrated across horizons | Calibration at 1/2/3 s; rate of monotonicity violations for per-horizon binary models | Binary per-horizon models equally calibrated and consistent |
| **H6 Anticipation vs. recognition** | The hazard model's advantage is concentrated in pre-movement landmarks (standing, or walking parallel to the kerb) | Skill stratified by pedestrian state at the landmark | No difference by stratum |
| **H7 Transfer** | λ_cross transfers PIE→JAAD better than a binary score, because λ_pass is dataset- and driver-specific | Cross-dataset time-dependent AUC | Binary transfers equally well |

---

## 6. Novelty: claims and boundaries

**Literature checked (Nov 2026):**
- **Connectors:** OpenAlex (keyword searches, plus a *full-text* search for censoring / survival / hazard terms in PID papers), Lacuna, and Consensus.
- **Read in depth:** the WACV'21 benchmark, Diving Deeper (2024), DeepHit, the PIE and JAAD annotation code and READMEs, and the temporal-validity repository.
- **Read only partially, as summaries:** DRSA; D-calibration (Haider et al. 2020); UString (accident anticipation).
- **Elicit:** run manually by the author on 20 Nov 2026, as one semantic query plus one terminology query ("survival analysis", "hazard", "Cox", "time-to-event", "censoring", "competing risks", "cumulative incidence").
  - No PIE/JAAD/PSI paper was formulated as survival, hazard or competing-risk modelling; all were window-based classifiers.
  - The only survival hits model pedestrian *waiting time* or *red-light-violation timing* from VR or roadside data: DeepSurvival (deep Cox model for wait time); Kalatian & Farooq 2021; Dhoke et al. 2021; Raoniar et al. 2022. All are already on the "not claimed" list.
- **Unavailable:** Semantic Scholar, Scite and Google Scholar were not connected. The novelty claims below rest on these four sources, not on a complete audit.

**Claimed (no direct precedent found):**
1. The first formulation of ego-camera pedestrian crossing prediction as a **competing-risks, censored time-to-event problem**. The OpenAlex full-text search for PID papers with censoring, survival or hazard terms returned no such vision paper.
2. The **"crossing before passing"** account: the binary benchmark label is the cumulative incidence of crossing *before the ego passes*. This unifies the ego-speed shortcut and the track-end sampling bias under one mechanism (exposure), and is testable via the decomposition.
3. A **risk-set (landmark) evaluation protocol** for PID: time-dependent discrimination, cause-specific concordance and CIF calibration, plus exposure-matched binary AUC for comparability.
4. A **dataset-level audit** showing that PIE negatives are dominated by "pass" events and JAAD negatives by censoring (§3; still to be verified visually).

**Not claimed:**
- discrete-time or competing-risks survival modelling itself (Tutz & Schmid 2016; Fine & Gray 1999; Putter et al. 2007; DeepHit 2018; DRSA 2019);
- landmarking (van Houwelingen 2007);
- survival analysis of pedestrian waiting or crossing behaviour from roadside, tabular or VR data (Tiwari 2006; Yang 2015; Kalatian & Farooq 2021, deep Cox model in VR; Lanzaro 2026, AV–pedestrian waiting times; Zhang 2020, multi-state models); or of driver yielding (Gankhuyag & Olaverri-Monreal, ITSC 2023);
- time-to-cross regression (Pop et al., IEEE Access 2019, JAAD; no censoring);
- the existence of the track-end sampling bias (temporal-validity repo) or of ego-speed reliance (Chen'25; Azarmi'24);
- time-weighted or per-instance PID metrics (Diving Deeper 2024);
- time-aware anticipation losses and lead-time metrics (accident anticipation: DSA, UString/mTTA).

**Closest work, and the exact delta:**

| Work | What it does | Delta |
|---|---|---|
| Temporal-validity repo (Sept 2026) | Measures temporal leakage and the class-dependent track-end bias; fixes it by **resampling** negatives (phase matching), which cannot fully match (residual AUC 0.79) | We **change the estimand and sampling** (risk sets, competing risks), so no class-dependent anchor exists, and we explain *why* the bias exists (pass events) |
| WACV'21 benchmark; Diving Deeper | Define the event as crossing onset or last visible frame; add TTE-weighted and consistency metrics | We type the "last visible frame" outcome (pass vs. censored) and replace binary windows with hazards |
| Pop et al. 2019 | Regresses time-to-cross on JAAD | No censoring or competing risks; non-crossers have no time-to-cross |
| Chen, Xu & Qian, IEEE T-ASE 2026 ("Learning From Past and Future") | Uses the TTE period as *privileged* future input: a teacher sees future behaviour, a student sees a few frames. Still binary intent | TTE used as training-time information, not as the outcome; no hazards, censoring or competing events |
| Transport survival studies | Waiting-time hazards from roadside, tabular or VR data | Ego-camera video, dynamic history, competing "pass" event, and benchmark comparison |
| Accident anticipation | Per-frame risk with time-weighted losses; negatives are normal clips | No typed censoring or competing risks; a different event structure |

---

## 7. Why this is worth doing even if the hypotheses fail

- **If H1 fails** (exposure does not explain binary scores): the audit and the formulation still give the field a correctly typed estimand and a censoring-aware JAAD evaluation. That is a clean negative result about the shortcut literature.
- **If H2 fails** (the hazard head is worse): report that event-anchored binary windows are an easier, but differently defined, task, and quantify the gap.
- **The reusable output either way:** an event-typing tool for PIE and JAAD, and person-period datasets with risk-set landmarks.

## 8. Risks

| Risk | Mitigation |
|---|---|
| End-reason heuristics are wrong (border margin, occlusion, GPS) | Visual check of 100–150 stratified tracks (pilot P0b); report agreement; sensitivity to the margin (2/3/5%) |
| "Pass" is ill-defined for pedestrians walking parallel to the road ahead of a slow car | Alternative definition: pass = the box leaves the central conflict region; an "ego stopped" variant; report all of them |
| Few crossing events per bin (sparse hazards) | Coarser bins (0.4 s); pooled hazards across horizons; class weights; report effective events |
| JAAD event definitions inconsistent (`crossing_point` for beh non-crossers) | Use JAAD_all negatives plus crossers only, or re-derive onsets from per-frame `cross` labels |
| Reviewers see "just survival analysis" | Lead with the measured mechanism (H1, H3) and the audit; the method is deliberately standard |
| Endogeneity of λ_pass is misread as causal | Explicit §4.3 wording; no counterfactual claims |
| Overlap with the earlier driver-reaction leakage project | Different estimand: that project timed driver reactions inside windows; this one reframes the label and sampling. Cite it as complementary |
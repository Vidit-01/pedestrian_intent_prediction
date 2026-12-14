# Reading the Driver: Leakage, Timing, and Human-Reaction-Referenced Anticipation in Pedestrian Crossing Prediction

> **Revision note (2026-11-01).** This version incorporates a second external review:
> - pedestrian attribution of onsets;
> - matched-TTE primary comparison, with within-track as secondary;
> - oracle vs. online truncation, and AV vs. ADAS deployment cases;
> - a deployable persistence-based alarm, with the threshold calibrated on validation;
> - track-clustered inference for G2;
> - pseudo-onset features for negatives;
> - "scale-normalised" crops;
> - a pre-specified primary endpoint;
> - a trimmed model zoo.

## 1. One-line idea

In logged driving data, the human driver reacts to the pedestrian before the pedestrian acts. Models that see ego speed or ego motion partly predict the *driver*, not the pedestrian.

We time-align every sample to the driver's **deceleration onset** $t_r$. PIE's OBD log records speed, not the brake pedal, so $t_r$ marks when the car starts slowing, which lags the driver's foot on the pedal. Throughout, "reaction onset" means this deceleration onset.

**Attribution caveat.** A detected deceleration onset is not automatically a reaction *to the pedestrian*. Cut-ins, speed bumps, turns, unannotated obstacles and general slowing also decelerate the car. Every onset is therefore classified by two annotators as **pedestrian-responsive / non-pedestrian / ambiguous** (§5). Headline claims about "the driver's reaction to the pedestrian" use the **high-confidence pedestrian-responsive subset**. Results on all detector-defined onsets are reported alongside and described as "ego deceleration onset".

**Primary question:** how much does pedestrian crossing prediction depend on vehicle behaviour observed *after* the human driver's response begins, once the relevant confounds are controlled?

**The larger point to earn.** The paper is not only "models use driver reactions". It is that **the conclusions researchers draw from pedestrian-intention benchmarks** (rankings, which cues matter, how good models are) **depend materially on whether those reactions are available to the model.**

**Pre-specified primary endpoint (paper).** The paired AUC drop from pre-reaction to straddling windows for established models, under the default onset definition. Windows are compared **at matched time-to-event across tracks** and adjusted for box height, pedestrian motion, occlusion and scene, on the high-confidence pedestrian-responsive subset. All else is secondary or robustness: the onset sweep, placebo onsets, individual Δ bins, the within-track contrast and the bottleneck Δφ.

Then we:
1. **Diagnose** how much of the benchmark is contaminated by that reaction. This is the core: a defensible measurement paper even if steps 2–3 fail.
2. Test the first remedy, **not less speed but earlier speed**: speed before $t_r$ is a legitimate cause, speed after $t_r$ is leakage.
3. Measure how far ahead of the real human driver a model can anticipate (**anticipation gain**, core). Using the reaction as a training **teacher** is a conditional extension.

---

## 2. Why this matters

- The standard protocol (Kotseruba et al., WACV 2021) observes 16 frames ending 1–2 s before the crossing.
  - PIE's own loader already cuts each track at `crossing_point`, so **pedestrian look-ahead is blocked**.
  - Any remaining leak must therefore come from the **vehicle side**: deceleration before the pedestrian steps out.
- **Ego speed alone gives AUC 0.83 on PIE** (Azarmi'24).
- In Azarmi's PIE test split, **42%** of samples are decelerating or stopped.
- In Chen'25's hand-labelled sample of 100 events, the pedestrian drives the ego's speed change in **~92% (PIE) and ~80% (JAAD)** of events.
- In deployment, the AV's own planner sets its speed. A model that learned to read a *human* driver's braking has learned nothing the AV can use.

## 3. What is already known (credit it, don't claim it)

| Work | What it established | How we differ |
|---|---|---|
| CAPformer (Lorenzo et al. 2021) | Speed-fed models learn the driver, not the pedestrian | We time the leak |
| Azarmi et al. 2024 (arXiv 2409.07645) | Speed-only gives AUC 0.83; speed reflects ego behaviour. They re-express speed as a closing rate | We split speed in time, not in representation |
| Chen et al. 2025, T-ITS (LIM), **read in full** | Causality runs both ways ("causal confusion"). LIM is skeleton-only with an adversary on binary **moving/stationary**, evaluated on a constant-speed subset. No code release | (a) Their subset **selects on the driver's response**. (b) Their adversary removes motion state, not deceleration. (c) They remove *all* speed; we keep the causal part |
| Rasouli & Kotseruba 2024, "Diving Deeper" | Results by instantaneous speed bin; the drop when the ego is moving is read as perception difficulty | An onset-aligned analysis separates perception difficulty from leakage |
| Shekh, GitHub `pedestrian-intention-temporal-validity` (Sep 2026, not peer-reviewed; manuscript likely) | (a) **Track-end confound:** windows from pedestrians who never cross sit near the end of their track, so time-to-track-end separates the classes. (b) Rankings collapse under a resampling control. (c) Pedestrian-clustered bootstrap, 5 seeds, Holm correction | Has **no** driver reaction, onset, pre-reaction split, speed split or teacher. We must control its confound (§5) and cite its rigour |
| Gesnouin et al. 2022 | 5 runs per method, Friedman tests; "SOTA might come from noise" | We apply the same rigour to our own protocol |
| Imitation-learning copycat fixes: de Haan'19, Wen'20, Wen'21, Chuang'22, ChauffeurNet, Codevilla'19 | Remove the "effect" part of history while keeping the cause | Never applied to pedestrian prediction. **Used as baselines** (§6, E2) |
| Li et al. IROS'20 "Who Make Drivers Stop?", DROID (PAMI'23), RAID (arXiv 2603.05926) | Driver stop/go behaviour as weak supervision to find *risk objects* | They localise *after* the driver acts. We anticipate *before* the reaction and benchmark lead time against the human |
| PSI / ITSS'23 Track 3 | "Driver decision" labels | These are annotator judgements, not the recorded driver's reaction |

**Our claims, in priority order:**
- (i) **Core:** the first time-grounded measurement of the driver-reaction leak. The key result to earn is that *when* driver-response information becomes available changes the measured performance of established models, after confounds are controlled. Showing that removing speed hurts is not enough.
- (ii) **Core:** a lead-time metric referenced to the logged human driver's deceleration onset (anticipation gain), with a literature-derived reaction-time band. It is evaluation-only, and it is the component the novelty audit found most clearly open. This is a **human-reaction reference, not a measured human baseline**: no human-prediction study is run.
- (iii) **First remedy:** a principled split of ego speed at $t_r$.
- (iv) **Conditional extension:** the driver's reaction as a privileged teacher. Include it only if it yields a clear gain on the pre-reaction task.

---

## 4. Contributions

**A. Diagnosis**
1. Per-track driver-reaction onset $t_r$.
2. Contamination fraction $\rho$.
3. Pre-reaction test split.
4. Leakage curve.
5. Re-ranking of model families.

**B. Principle: "Not less, earlier"**
6. Keep ego speed *up to* $t_r$ (a forward cause: gap acceptance depends on approach speed) and mask it after.
   - Claim: truncated speed > no speed (LIM) > full speed, on the pre-reaction split.
   - Compare against the imitation-learning copycat fixes.

**C. Anticipation and teacher**
7. **Anticipation gain (core):** how far ahead of the human driver's deceleration onset the model raises a sustained alarm, at a matched false-alarm rate per minute. Evaluation-only; applied to every model in E1–E2.
8. **Driver-as-teacher (conditional):** a training-only auxiliary target, time-to-driver-reaction, computed on pre-reaction windows. No speed is used at test time. It goes into the paper only if it beats the no-teacher model on the pre-reaction split, with paired CIs excluding 0. Otherwise it becomes follow-up work.

**D. Transfer and lead time (supporting)**
9. Transfer per speed variant (PIE → IDD-PeD), **exploratory only**. Transfer between human-driven datasets cannot reveal reaction-reading (§6, E4).
10. Actionable lead time grounded in braking physics.

**Rigour layer (not claimed as novel):** confidence intervals from a bootstrap that resamples whole tracks, and 5 seeds per model.

**Framing caveat.** Post-reaction speed is *also* a genuine cause of crossing: slowing down signals yielding (Pekkanen'22, Terwilliger'19). We therefore do not claim post-$t_r$ speed is "fake". We claim it is **invalid at deployment**, because after $t_r$ ego speed is the ego's own future decision (the copycat structure). An AV would instead condition on its *planned* speed; that is follow-up paper 1 (§12).

**What the pre-reaction split does and does not show.** A performance drop at $t_r$ shows that a model depends on information available only after the detected onset. That alone does not prove the model learned the driver's decision. Onset timing also correlates with time-to-crossing, track phase, distance and visibility, scene geometry, and pedestrian behaviour. The "driver-reading" interpretation is licensed only if the drop survives:
- the confound controls in §5;
- the placebo-onset test, which separates reading *generic deceleration* from reading the *driver's judgement of this pedestrian*.

**Training effect vs. test-time effect.** For windows ending before $t_r - \delta$, full and truncated speed are **identical test inputs**. Any benefit of truncation on the pre-reaction split therefore comes from **how the model was trained**, not from a different test-time signal. Every result is stated in these terms.

**Oracle vs. online truncation.**
- **Oracle (offline):** truncate at the retrospectively detected $t_r$ (centred smoothing allowed). This gives the *upper bound* on the benefit of removing post-reaction information.
- **Online (deployable):** a **causal** deceleration detector (one-sided filter, no future frames) freezes the speed stream when it actually fires. Report detection delay, performance before and after triggering, and the gap to the oracle. Without this, the intervention could appear to work only because it knows the future.

**Deployment cases.**
- **AV:** no human reaction exists to leak. The planner knows exactly when *it* commanded deceleration for a given pedestrian, so the freeze point is exact, with zero detection delay. Rule: **freeze the speed input at the planner's own decision onset for that pedestrian**, mirroring training. If the planner brakes for another cause, attribute the brake per pedestrian, or freeze at the earliest onset as the conservative choice.
- **ADAS in a human-driven car:** the onset must be detected from the speed signal. This is the **online condition** above, with its detection delay.

**Distribution shift.** A truncated-trained model has never seen deceleration while the pedestrian is present. A robustness check feeds it unfrozen deceleration, to show why the freeze is needed.

---

## 5. Definitions

**Labels.** Evaluate on PIE's **crossing action** labels, which is the WACV'21 task, not on the intention ratings.

**Driver-reaction (deceleration) onset $t_r$** (PIE OBD speed $v(t)$; no brake-pedal signal is available):
- Smooth $v(t)$ (Savitzky–Golay, or a 0.5 s moving median) and differentiate to get $a(t)$.
- $t_r$ is the first time $a(t) < -a_{\text{th}}$ holds for at least $T_{\min}$, inside $[t_{\text{appear}},\ t_{\text{event}}]$.
  - Defaults: $a_{\text{th}} = 0.7\ \text{m/s}^2$, $T_{\min} = 0.3$ s.
  - Sweep $a_{\text{th}} \in \{0.3, 0.5, 0.7, 1.0\}$ and $T_{\min} \in \{0.2, 0.3, 0.5\}$.
  - Cross-check against the brake-onset method of Liu, Engström & Markkula (arXiv 2507.17943).
- Exclude decelerations caused by a red light or a lead vehicle (PIE annotates both).
- **Pedestrian attribution (new, mandatory).** Two annotators independently view the video around each detected onset (−2 s to +1 s) and classify it as:
  1. **pedestrian-responsive**: no other plausible cause, and the target pedestrian is near or approaching the road;
  2. **non-pedestrian**: cut-in, speed bump, turn or intersection approach, other obstacle, or general slowing;
  3. **ambiguous**.

  Report Cohen's κ.
  - The **high-confidence subset** is onsets both annotators label as pedestrian-responsive. It is used for headline claims.
  - Results on the full detector-defined set are reported alongside.
  - Non-pedestrian onsets join the **placebo** set.
  - If labelling every onset is infeasible, label all test-split onsets and a stratified sample of train onsets. Report detector precision for "pedestrian-responsive".
- **Causal (online) variant.** The same detector with a one-sided (causal) filter, such as an exponential moving average or a causal Savitzky–Golay. Its detection delay is measured against the offline onset.
- **Validation:** **two annotators** independently hand-label deceleration onset on about 100 tracks.
  - Report inter-annotator agreement (median absolute timing difference and ICC), and detector precision, recall and median timing error against the annotators' consensus.
  - Measure the lag between OBD and video.
- **Onset uncertainty:** give every track an interval $[t_r^-, t_r^+]$ spanning the threshold and smoothing sweep, plus the detector's validated timing error. Every result that depends on $t_r$ is reported across this interval, not at a point estimate.
- **Why this matters:** $t_r$ is defined from ego deceleration, and we then test whether ego deceleration carries signal around $t_r$. That is not circular, but onset errors can manufacture or blur the very jump being measured.
- **Strata:**
  - *Reacting:* $t_r$ exists.
  - *Non-reacting:* no onset.
  - *Stationary ego:* already stopped, so $t_r$ is undefined. Report separately; never drop silently.
- Report the share of crossing tracks that have a valid $t_r$.
- **JAAD:** first frame tagged "decelerating" or "stopped" after a "moving" tag. Coarser; reported separately.

**Contamination fraction:**
$$\rho = \Pr\big[t_{\text{obs-end}} > t_r\big]$$
per class, over standard WACV'21 test windows.

**Pre-reaction split.** All tracks are kept. Reacting tracks are cut at $t_{\text{obs-end}} \le t_r - \delta$, with $\delta = 0.2$ s.

**Confound controls (mandatory):**
1. **Time-to-event (TTE) matching.** Cutting at $t_r$ moves crossing windows further from the event. Re-sample negatives to the positives' TTE histogram (0.25 s bins) and report metrics stratified by TTE.
2. **Track-end control (Shekh).**
   - Run every analysis with both standard and phase-matched negatives (negatives re-sampled so their position relative to track end matches the positives').
   - Show that post-$t_r$ speed carries signal **beyond time-to-track-end**: add time-to-track-end as a covariate or stratifier in the leakage-curve analysis.
3. **Other factors that move with onset.** Onset timing also correlates with distance, visibility, scene geometry and pedestrian behaviour. Match or stratify on:
   - pedestrian box height at window end (a proxy for distance);
   - occlusion level (PIE annotation);
   - signalised vs. unsignalised crossing, and crosswalk presence;
   - the pedestrian's own motion state at window end (walking or standing, from PIE action labels).
4. **Matching specification (fixed before looking at results).**
   - Negatives are re-sampled *within* TTE × phase × box-height cells using exact cell matching with replacement capped at 2 per window.
   - Positives are never dropped.
   - Report the matched population's composition (class balance, speed, scene types) against the unmatched one, so any change in the target population is visible.
5. **Placebo onsets (negative control).** Take decelerations caused by red lights or a lead vehicle, which are excluded from $t_r$, and treat them as pseudo-onsets for nearby pedestrians. Compute the same leakage curve around them.
   - A comparable step at placebo onsets means models read **generic ego deceleration**.
   - A step only at pedestrian-caused onsets means models read the **driver's judgement of this pedestrian**.
   
   Both are leaks, but they are different claims, and the paper must say which one it found.

**Chen-style subset (comparison).** The constant-speed subset with the same speed bands. Report its size, crossing rate and TTE distribution next to our split, to quantify the selection bias.

**Leakage curve.** AUC versus
$$\Delta = t_r - t_{\text{obs-end}} \in [-2, +3]\ \text{s},$$
in 0.5 s bins. A model that anticipates degrades smoothly. A model that reads the driver drops sharply at $\Delta = 0$.

**Truncated speed (contribution 6).** The input speed sequence is
$$\tilde v(t) = v\big(\min(t,\ t_r - \delta)\big),$$
i.e. held at its last pre-reaction value. Variants:
- hold-last;
- mask with a learned token;
- input pre-reaction mean speed only.

Non-reacting tracks keep full speed.

**Driver-teacher target (contribution 7).** For each pre-reaction window ending at $t$:
$$\tau = t_r - t \quad (\text{right-censored at the event for non-reacting tracks}).$$
- Auxiliary head: a discrete-time hazard over 0.25 s bins, trained with a survival loss that handles censoring.
- Main head: crossing.
- Loss: $\mathcal{L} = \mathcal{L}_{\text{cross}} + \lambda\,\mathcal{L}_{\text{hazard}}$, with $\lambda \in \{0.1, 0.3, 1\}$.
- Inputs at test time: no speed, no post-reaction frames.

**Anticipation gain (contribution 8).** Run frame-level inference over each full track (streaming):
- **Deployable alarm rule:** an alarm fires at the first time $p(\text{cross}) > \theta$ has held for $k$ consecutive frames, with $k$ pre-specified (default $k = 8$, about 0.27 s; sweep $k \in \{4, 8, 15\}$ as robustness). $t^\ast$ is that firing time. **No future information:** the earlier definition, "sustained until the event", is dropped.
- $\theta$ is set for a fixed false-alarm rate per minute of driving, **calibrated on the validation streams** and then frozen for test.
- Gain over deceleration onset: $G = t_r - t^\ast$.
- Gain over estimated perception:
$$G_{\text{perc}} = (t_r - \text{RT}') - t^\ast.$$
  - $\text{RT}'$ is a perception-to-deceleration band. Green (2000) gives perception-to-brake-pedal times of about 0.7–1.5 s, and the measured deceleration onset lags the pedal by a further ~0.2–0.4 s (brake actuation).
  - Default band: $\text{RT}' \in [0.9, 1.9]$ s. Report curves across the whole band.
- Report:
  - the share of crossing tracks with $G > 0$ and with $G_{\text{perc}} > 0$;
  - the median $G$;
  - results across the onset-uncertainty interval.
- **Caveat stated up front:** deceleration onset ≠ perception time. Drivers may delay braking for comfort. "Beats the driver" means "flags the crossing before the car began slowing", not "saw it first".
- **Coverage:** report $G$ only over crossing tracks with a valid, validated $t_r$, and state that share.

**Speed reliance $R_m$.** The AUC drop under speed and ego-motion ablation at graded strengths (0, 50, 100%).

**Actionable lead time.** Lead time is measured against
$$t_{\text{brake}} = t_c - \frac{d_{\text{stop}}(v_0)}{v_0}, \qquad d_{\text{stop}}(v_0) = v_0\,t_{\text{react}} + \frac{v_0^2}{2a_{\text{comf}}},$$
where:
- $v_0$ is the **pre-reaction** speed;
- $t_{\text{react}} = 1.0$ s and $a_{\text{comf}} = 3\ \text{m/s}^2$.

Report actionable recall at a fixed false-alarm rate per minute. The closest prior metric is Herman et al.'s In-ROI Sensitivity.

---

## 6. Experiments

### E0 — Feasibility (week 0, CPU only)

1. ~~Read Chen'25.~~ Done.
2. Compute $t_r$ and $\rho$ on PIE with the threshold sweep. Report the share of crossing tracks with a valid $t_r$.
3. Compute the Chen-style subset statistics.
4. Measure the track-end confound under standard vs. phase-matched negatives: how well time-to-track-end separates the classes (AUC).

5. Hand-label onsets with two annotators and validate the detector.

**Go / kill gates** (the audit must be able to kill the paper; do not start the GPU suite until all pass):

- **Gate 0, contamination:** $\rho \ge 10\%$ for crossing windows.
- **Gate 1, onset coverage:** a valid, *validated* $t_r$ exists for enough crossing tracks to matter. Default: at least 30% of crossing tracks, with detector median timing error ≤ 0.3 s and annotator agreement ICC ≥ 0.7.
- **Gate 2, incremental signal:** post-$t_r$ speed *or box dynamics* adds predictive information **beyond** time-to-event, track phase (time-to-track-end), box height and basic scene covariates.
  - Test with a nested logistic probe under phase-matched negatives, using **track-clustered inference**: a cluster bootstrap of the log-likelihood improvement (resampling pedestrians), or GEE with an exchangeable working correlation clustered by track, plus a paired track-bootstrap ΔAUC. An ordinary likelihood-ratio test that treats windows as independent is **not** used.
  - **Negative tracks:** post-onset features are computed relative to their **pseudo-onset**, drawn from the positives' onset-relative distribution, exactly as for positives. Whether a track *has* an onset must never enter the features. Check this with a probe on "has onset / pseudo-onset" alone, which must be at chance.
  - If it adds nothing, the thesis collapses into Shekh's track-end finding. Stop or pivot.
- **Gate 3, matched-split viability:** count the independent crossing *tracks* left after matching (not windows; overlapping windows from one pedestrian are not independent). Estimate the detectable effect size from:
  - the actual track counts;
  - class balance;
  - **paired** model predictions on the same tracks (paired track-clustered bootstrap / paired DeLong).
  
  No universal AUC threshold. Proceed if the minimum detectable paired ΔAUC is smaller than the effects the paper needs to claim (judged from the Gate 2 probe).
- **Gate 4, temporal discontinuity:** using cheap models only (speed-only, box-only, box + speed GRU), performance changes around $t_r$ robustly:
  - across the onset-threshold and smoothing sweep;
  - across the onset-uncertainty interval;
  - across at least two model families;
  - **and** differently at pedestrian onsets than at placebo onsets, or the claim is narrowed to "generic deceleration".

### E1 — Diagnosis: re-evaluation on the pre-reaction split

**Priority 1 (core; run first):**

| Family | Model |
|---|---|
| Cue-only | Speed-only GRU; box-only model (Achaji'22 style); box + speed GRU; time-to-track-end only (confound probe) |
| Recurrent / 3D-CNN | PCPA (PyTorch re-implementation) |
| Debiased | LIM (re-implemented from the paper's spec); LIM-decel (adversary predicts deceleration state) |
| Frozen foundation | DINOv3-L temporal model on scale-normalised crops |

**Priority 2 (only if the core results hold):** SingleRNN, PedGraph+, ACIT or PIT (if code exists), and Qwen2.5-VL-7B zero-shot with and without a speed prompt.

- **Splits:** standard; pre-reaction (TTE-matched); Chen-style. Each with standard and phase-matched negatives, on both the high-confidence pedestrian-responsive onsets and all detector onsets.
- **Primary comparison:** **matched-TTE across tracks.** Within any one track, the pre-reaction window is always earlier (larger TTE) than the straddling one, so a pure within-track contrast trades scene confounding for perfect TTE confounding. Because $t_r$ falls at different times relative to the event in different tracks, at the same TTE some tracks' windows are pre-reaction and others straddle. Compare those, matched or adjusted for box height, pedestrian motion, occlusion and scene.
- **Secondary:** the within-track contrast (pre vs. straddle windows from the same reacting track), with TTE as a covariate.
- **Outputs:**
  - AUC, F1 and accuracy, each with a track-clustered 95% CI over 5 seeds;
  - all model-vs-model and split-vs-split differences as **paired** comparisons on the same tracks (paired track bootstrap), Holm-corrected;
  - leakage curves, including at placebo onsets and across the onset-uncertainty interval;
  - rank changes;
  - anticipation gain $G$ for every model (core metric).
- **Checks:**
  - Does LIM show a step at $\Delta=0$?
  - Does LIM-decel remove it?
  - Does the step survive conditioning on time-to-track-end?
- **Protocol:** one protocol for all models. Never compare against numbers reported elsewhere; PCPA's reported AUC on PIE varies from 0.85 to 0.91 across papers.

### E2 — Principle: "Not less, earlier"

**What is actually compared.** On the pre-reaction split every test window ends before $t_r$, so "full" and "truncated" speed are the *same test input*. The claim is therefore about **training**: a model *trained* with truncated speed > one trained with no speed > one trained with full speed, all evaluated on the pre-reaction split. The full-speed model learned to rely on post-reaction deceleration, a cue that is absent at test time.

**Mask leakage (must fix).** Reactions happen mostly in crossing tracks. If the mask pattern, the truncation length, or a zero-fill (which looks like "stopped") differs by class, the mask itself encodes the label. Fixes:
- feed variable-length speed with **no mask indicator**;
- give negatives **pseudo-onsets** drawn from the positives' $t_r$ distribution and truncate them the same way;
- **probe check:** a classifier on the mask pattern or length alone must stay at chance.

**Ego motion beyond the speed input.** Box growth rate and background motion also encode deceleration, so truncating speed alone is not enough. Add a variant that also applies ego-motion compensation to the box track (homography), and report box-only models in the leakage curve.

Same backbone (box + pose + speed GRU, plus one transformer). Vary only how speed is handled:

| Variant | Speed handling |
|---|---|
| Full | Raw speed (standard) |
| None | Speed removed |
| LIM / LIM-decel | Adversarial removal |
| **Truncated, oracle (ours)** | Speed held at the offline $t_r-\delta$. Upper bound |
| **Truncated, online (ours)** | Speed frozen when the **causal** detector fires. Deployable (ADAS case) |
| **Truncated + ego-motion compensation** | Truncated speed, plus a homography-compensated box track |
| **Random truncation (key control)** | Truncate at a random time drawn from the $t_r$ distribution, **matched on truncation-length distribution** (the number of frames held per window), not at the track's own $t_r$. If this matches Truncated, the gain is generic regularisation, not the reaction onset |
| History dropout | ChauffeurNet-style: drop the speed history on 50% of samples |
| Conditioned adversary (adapted) | Wen'20, adapted: the adversary is conditioned on **pre-reaction speed** and targets the post-reaction **deceleration residual**. Conditioning on the label, as in the original, would *keep* the leak |
| Speed-prediction branch | Codevilla'19. **Negative control only:** an unrestricted branch teaches the model to read deceleration from pixels, so it should get *worse* on the pre-reaction split |
| Keyframe weighting | Wen'21: upweight samples a speed-only model gets wrong |

- **The decisive four arms:** Full, Random truncation, **Truncated**, None. Same backbone, training budget and tuning protocol (identical hyperparameter search per arm), and identical preprocessing and window definitions.
- **Evaluate every arm on both** the pre-reaction split **and** the standard split. On the standard split, Full should look best, because it can read the leak. Showing that ranking invert between the splits is part of the result.
- **Prediction:** on the pre-reaction split, Truncated > None and LIM > Full, and Truncated > Random truncation (paired, Holm-corrected).
  - Truncated should also beat the copycat fixes, because it uses *known timing* rather than learned removal.
- **Oracle vs. online:** report the online detector's detection delay, performance before and after triggering, and the gap to the oracle.
- **Training-effect statement:** on the pre-reaction split, full and truncated speed are identical test inputs, so any difference between them is a **training** effect.
- **Deployment check:** feed AV-style unfrozen deceleration into the Truncated model and show it degrades. This justifies the freeze-at-own-onset deployment rule (§4).
- **Kill:** if Truncated ≤ Random truncation, the onset-specific claim fails; report it as generic regularisation. If Truncated ≤ None within CIs, pre-reaction speed adds no signal. Either way, report it as a finding and lean on A and the anticipation gain.

### E3 — Anticipation gain (core) and driver teacher (conditional)

**E3a: anticipation gain (core, evaluation only).**
- Streaming inference over full tracks for every E1/E2 model.
- Use the deployable $k$-frame persistence alarm, with $\theta$ calibrated on **validation** streams and frozen for test.
- Report $G$ and $G_{\text{perc}}$ across the $\text{RT}'$ band and the onset-uncertainty interval, plus actionable lead time. Report on the high-confidence pedestrian-responsive onsets, with all onsets alongside.
- **Wording:** a "human-reaction reference" from the logged driver's deceleration onset plus a literature reaction-time band. It is **not** a measured human baseline.
- **Headline:** "X% of crossings are flagged before the car the human was driving began to slow, at Y false alarms per minute."

**E3b: driver as teacher (conditional extension).**
- Train the crossing head with and without the hazard head, on pre-reaction windows only, with no speed input.
- **Ablations:** $\lambda$; a hazard target vs. a binary "will decelerate within 1 s" target; a teacher that includes non-pedestrian braking vs. a filtered teacher.
- **Inclusion rule:** it goes into the paper only if the teacher beats no-teacher on pre-reaction AUC or $G$, with paired CIs excluding 0. Otherwise it is moved to follow-up work, and the paper stands on A + B + E3a.

### E4 — Transfer and lead time

- **PIE → IDD-PeD** zero-shot (IDD-PeD OBD at 10 Hz, interpolated). **PIE → JAAD** (map speed onto vehicle states).
- **Hypothesis demoted to exploratory.** In Shekh's PIE → IDD-PeD runs, removing ego speed *costs* 0.165 AUC: speed is the stream that transfers *best*. Transfer between two human-driven datasets cannot detect reaction-reading, because both contain the leak. Report transfer per speed variant from E2 (full / truncated / none) as an exploratory result, not as evidence for the leak.
- Optional: a mixed-effects regression of transfer drop $D_m$ on speed reliance $R_m$, descriptive only.
- Report the label-prior term (on F1 and calibration, since AUC is invariant to label shift) and the perception term (ground-truth vs. detected boxes).
- Compute actionable lead time for every model.

---

## 7. Success criteria

| Part | Criterion |
|---|---|
| A | All E0 gates pass. A step at $\Delta=0$ that survives the TTE, track-end, box-height and scene controls, holds across the onset-uncertainty interval and at least two model families, and is characterised against placebo onsets (generic deceleration vs. driver judgement). At least one widely used model loses a meaningful paired ΔAUC with CI excluding 0. Ranks change |
| Anticipation gain | A non-trivial share of validated crossing tracks has $G_{\text{perc}} > 0$ at a realistic false-alarm rate across the $\text{RT}'$ band. The ranking differs from AUC |
| B | *Trained-with* Truncated > None and > Full on the pre-reaction split, with paired CIs excluding 0. Truncated > Random truncation (length-matched). Mask-only probe at chance. Ranking inverts between the standard and pre-reaction splits |
| C (conditional) | The teacher improves AUC or $G$ with paired CIs excluding 0 |
| D | Exploratory only (transfer cannot detect the leak) |

**Venue ladder** (judgements, not acceptance odds):
- **IV / ITSC:** A alone, if the effect is robust and practically meaningful after the controls.
- **T-ITS:** A + anticipation gain, with validated measurement and a generalisable protocol.
- **RA-L / ICRA:** additionally requires B, or C, to deliver a demonstrated improvement tied to deployment (including the freeze-at-own-onset protocol).
- **CoRL:** not a target on the current proposal.

## 8. Compute (Kaggle 2×T4)

| Step | Cost |
|---|---|
| $t_r$, $\rho$, splits, confound probes | CPU, ~1–2 h |
| E1: ~9 models × 5 seeds, PIE | ~18–22 GPU-h |
| VLM zero-shot | ~3–5 GPU-h (4-bit) |
| E2: 8 speed variants × 2 backbones × 5 seeds (small models) | ~8–10 GPU-h |
| E3: teacher variants × 5 seeds | ~5–7 GPU-h |
| E4: transfers + streaming inference | ~6–8 GPU-h |
| **Total** | **~40–50 GPU-h** (about 2 weeks of Kaggle quota) |

Run one seed per GPU in parallel. Pre-extract crops and skeletons locally on the RTX 3050. Use top-down pose on the given boxes; RTMPose or ViTPose via mmpose is easier to install than AlphaPose. Use the same skeletons for every skeleton model, LIM included. E0 and its gates need no GPU beyond the cheap probe models.

## 9. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Track-end confound explains the "leak" | Gate 2 in E0; phase-matched negatives (Shekh's control still leaves AUC 0.79–0.82, so it is incomplete); time-to-track-end as a covariate everywhere |
| Onset errors manufacture or blur the jump | Two-annotator validation; onset-uncertainty intervals; threshold and smoothing sweep; Gate 4 |
| Step reflects generic deceleration, not driver judgement | Placebo-onset control; state which claim holds |
| Onset correlates with distance, visibility, scene or pedestrian behaviour | Box-height, occlusion, scene-type and pedestrian-motion matching or stratification (§5) |
| Matching changes the target population | Pre-registered matching specification; positives never dropped; matched vs. unmatched composition reported |
| Truncated model is not deployable | Freeze-at-own-onset deployment protocol; unfrozen-deceleration robustness check |
| Underpowered comparisons | Paired track-level comparisons; Gate 3 uses actual counts, not a fixed ΔAUC |
| Onsets not caused by the pedestrian | Two-annotator pedestrian attribution; headline on the high-confidence subset; "ego deceleration onset" wording for the full set |
| Pre vs. straddle populations differ | Primary comparison at matched TTE across tracks, plus covariate adjustment; within-track contrast as secondary |
| Truncation relies on future knowledge | Oracle vs. online (causal detector) conditions; detection delay reported |
| Alarm metric uses the future / test-calibrated threshold | $k$-frame persistence rule; θ calibrated on validation |
| Non-independent windows in G2 | Cluster bootstrap / GEE by track |
| Forking paths across onsets, bins, sets | Pre-specified primary endpoint (§1); everything else labelled robustness |
| The truncation mask leaks the label | No mask indicator; pseudo-onsets for negatives; mask-only probe |
| Gain from truncation is generic regularisation | Random-truncation control |
| Shekh manuscript appears and expands to deceleration | Watch the repo and arXiv; move fast on E0–E1; our timing, speed split and teacher are absent from it |
| Deceleration onset ≠ brake onset ≠ perception | Terminology fixed (deceleration onset); $\text{RT}'$ band includes brake-actuation lag; $G$ and $G_{\text{perc}}$ both reported |
| Non-pedestrian braking pollutes $t_r$ and the teacher | Signal and lead-vehicle filter; filtered-teacher ablation |
| Few valid $t_r$ (ego already slow or stopped) | Report coverage; stationary stratum; kill threshold in E0 |
| Noisy OBD / lag | Smoothing, sweep, hand-labelled validation, lag measurement |
| Reviewers: "post-$t_r$ speed is causal too" | Deployment-validity framing (§4); follow-up 1 addresses planned-speed conditioning |
| LIM reproduction gap | Report our reproduction under their protocol next to their Table I |
| Streaming false-alarm metric needs continuous data | Use full PIE tracks as streams; report false alarms per minute over all annotated pedestrian-time |

## 10. Timeline

| Week | Work |
|---|---|
| 0–1 | E0: onset detection, two-annotator validation, contamination, confound probes, placebo onsets, the five gates (CPU plus cheap models). **No GPU suite before all gates pass** |
| 1–2 | Preprocess (crops, skeletons); WACV'21 repo or PyTorch re-implementation; LIM re-implementation |
| 3–4 | E1 diagnosis + E3a anticipation gain |
| 5 | E2 speed split (four decisive arms first) |
| 6 | E3b teacher (only if time allows) |
| 7 | E4 transfer (exploratory) |
| 8–9 | Write-up |

**Venues:** see the ladder in §7.

## 11. Must-read

1. ~~Chen et al. 2025~~ (read). T-ITS 26(8):12224–12237
2. Shekh, `pedestrian-intention-temporal-validity` repo: `docs/CONTRIBUTIONS.md`, `docs/LIMITATIONS.md` (line 24 mentions "ego deceleration")
3. de Haan et al. 2019; Wen et al. 2020 (copycat agents); Wen et al. 2021 (keyframe); Chuang et al. 2022; Bansal et al. 2018 (ChauffeurNet); Codevilla et al. 2019
4. Li et al. IROS 2020 "Who Make Drivers Stop?"; DROID (PAMI 2023); RAID (arXiv 2603.05926)
5. Azarmi et al. 2024; Lorenzo et al. 2021 (CAPformer); Rasouli & Kotseruba 2024 (Diving Deeper)
6. Kotseruba et al. WACV 2021 + benchmark code (`action_predict.py`, `configs_default.yaml`); PIE `pie_data.py::_get_crossing`
7. Gesnouin et al. 2022; Bokkasam et al. 2025 (IDD-PeD)
8. Green 2000 (perception–reaction time); Liu, Engström & Markkula (arXiv 2507.17943, brake onset)
9. Pekkanen et al. 2022; Tian et al. 2022 (gap acceptance and yielding as a cause)
10. Herman et al. 2020 (In-ROI Sensitivity)

---

## 12. Follow-up papers

**Follow-up 1: plan-conditioned crossing prediction.**
- Estimate $\Pr(\text{cross}\mid x, \mathrm{do}(\text{yield/maintain}))$ over a short window from $t_r$.
- Use overlap-restricted doubly robust estimation, plus the sensitivity breakdown point $\Lambda$.
- Validate in a simulator with a hidden confounder.
- Decide via an overlap plot in week 0. PIE intent ratings are **not** a valid proxy for unobserved confounders.

**Follow-up 2: the ego-reaction leak in motion forecasting.**
- Apply the onset-timed protocol to forecasting *other* agents. Open per the novelty search; existing "ego status" papers cover only ego planning.
- Datasets:
  - nuScenes / nuPlan (likely human ego);
  - **WOMD (the ego is a Waymo AV, not a human)**, a contrast in which the old planner's reactions leak;
  - **INTERACTION (drone data, no ego)** as a no-leak control.
- Re-score ego-conditioned models (e.g. Tolstaya et al. 2021).
- Run a full-text search for ego-removal ablations in WOMD / Argoverse 2 papers before committing.
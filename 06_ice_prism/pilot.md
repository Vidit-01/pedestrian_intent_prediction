# ICE-PRISM Pilot: Does Counterfactual Behavioural Response Modelling Add Value?

**Document:** Pilot protocol and go/no-go plan (revised)
**Project:** ICE-PRISM (see `idea.md`; hypotheses here are prefixed `P-`)
**Purpose:** Test the central research hypothesis before building the full architecture
**Status:** Proposed exploratory protocol; thresholds must be frozen before confirmatory data collection

---

## 1. Pilot objective

The pilot should answer one question:

> Does an explicitly learned behavioural response signature (and its response-specific training objective) improve prediction of pedestrian behaviour under unseen vehicle behaviours, and possibly crossing-intention inference, beyond a matched action-conditioned model that receives equivalent scenario information?

It is not meant to show state-of-the-art performance of the full architecture. It decides whether the central idea merits further investment.

Sub-questions:

1. Can pedestrian event transitions be annotated and predicted reliably?
2. Do controlled changes in vehicle behaviour produce measurable changes in event transitions?
3. Can a model predict those changes for held-out participants and vehicle profiles?
4. Does the response signature or response objective add value over a strong action-conditioned baseline?
5. Is a JEPA-style objective useful, or is a conventional predictor sufficient?

A positive result on JAAD/PIE alone cannot answer questions 2 or 3.

**Honest expectation.** The signature is a fixed linear transform of the conditional distributions (`idea.md`, Section 6.4). A null difference between M3 and M2-all-scenarios is the most likely outcome and is informative. The response-specific objective (M4) is the component that can supply new supervision.

---

## 2. Pilot principles

- Test the response hypothesis before scaling the architecture; use the smallest model that can test it.
- Separate observational feasibility from controlled intervention tests.
- Split by participant or sequence, never by adjacent frames.
- Compare against a matched action-conditioned baseline with the same history, scenario set, training data, and evaluation protocol.
- Distinguish prediction under an *assigned* vehicle condition from causal inference about an unmanipulated real-world condition.
- Predefine primary metrics, a **single primary endpoint**, and go/no-go rules before looking at final test results.
- Treat a small simulator study as a feasibility pilot, not definitive evidence.

---

## 3. Pilot hypotheses (prefixed `P-`)

- **P-H1 Event annotation feasibility.** The event states can be annotated with acceptable inter-annotator agreement.
- **P-H2 Intervention sensitivity.** Randomized vehicle profiles produce measurable differences in behavioural transitions or crossing initiation.
- **P-H3 Response prediction.** A model trained on controlled data predicts transition distributions under held-out vehicle profiles.
- **P-H4 Incremental response value (primary).** M3/M4 outperform a matched action-conditioned predictor (M2-all-scenarios) on the primary endpoint (Section 6).
- **P-H5 JEPA necessity (secondary).** A JEPA-style objective improves performance, data efficiency, or generalization over a matched supervised model.

The pilot can justify the central idea even if JEPA is unnecessary; in that case keep the response objective and simplify the architecture.

---

## 4. Experimental programme and gates

Do not proceed to expensive implementation unless earlier gates pass.

### Gate 0: Protocol, data, and ethics audit

**Tasks**

1. Inspect JAAD and PIE annotations and metadata.
2. Confirm availability and reliability of pedestrian tracks, ego-vehicle signals, crossing labels, scene context, frame rate, and any participant identifiers.
3. Determine whether event-state labels (or close proxies such as existing behaviour/intention annotations) exist; if not, create a small annotated subset with an explicit handbook.
4. Define the prediction target precisely (crossing initiation within a horizon, road entry within a horizon, or crossing completion) and the prediction time relative to profile divergence. Do not mix outcomes.
5. Select a simulator/VR setup that assigns repeatable vehicle trajectories, and check for existing public controlled-yielding datasets as an alternative.
6. Specify vehicle profiles from continuous parameters (deceleration rate, stop distance, onset time) and verify physical feasibility. All profiles share an identical pre-divergence phase.
7. **Obtain institutional ethics approval and consent procedures** before recruiting; plan VR motion-sickness screening and withdrawal.
8. Freeze train/validation/test splitting rules.

**Deliverables:** dataset inventory and annotation audit; event handbook; vehicle intervention specification; ethics approval or submission status; evaluation protocol; compute and implementation plan.

**Decision**

- GO if required observational variables can be extracted, ethics approval is realistically obtainable, and a controlled manipulation is feasible.
- NO-GO / redesign if controlled intervention outcomes cannot be obtained. The project can still study conditional scenario prediction on observational data, but must drop strong causal-response claims and is then a lower-novelty formulation.

### Gate 1: Observational feasibility on JAAD/PIE

**Scope.** Structured features first, no full V-JEPA 2: pedestrian position, velocity, acceleration; pose and body orientation if reliable; vehicle relative position and velocity; TTC and gap where reliably computable; scene/crosswalk context. Use a lightweight temporal model; test a frozen visual encoder later as an ablation.

**Event annotation.** Labels: waiting, assessing, preparing, initiating, crossing, aborting (optional in the first pass if rare), plus *unknown/ambiguous*. Annotators label visible state, not private mental intention.

**Reliability.**

- Double-annotate a subset; report Cohen's kappa (two annotators) or Krippendorff's alpha (more annotators).
- Report per-class agreement and confusion matrices.
- Report both frame-level agreement and **segment-level agreement with an onset-timing tolerance**; frame-level kappa is inflated by temporal persistence.
- Check class prevalence before freezing the threshold.

**Baselines**

| ID | Model | Question answered |
|---|---|---|
| B0 | Current-history direct crossing classifier | Performance of a conventional model |
| B1 | Physical + interaction temporal model | Gain from explicit motion and vehicle context |
| B2 | Event-transition predictor | Does predicting future event states help? |
| B3 | Action-conditioned future predictor | Outcomes conditional on the observed/candidate profile |

B3 on observational data is conditional prediction, not a causal model.

**Metrics**

- Crossing: AUROC, AUPRC, Brier score, log loss, ECE (report binning), F1 at a validation-selected threshold.
- Event: macro-F1, per-class precision/recall, transition NLL, onset timing error, confusion matrix.
- Physical: ADE/FDE or coordinate error; calibrated intervals if probabilistic.

**Splitting.** Split by video/sequence; use participant-grouped splits if IDs exist, otherwise state the limitation and group by scene/sequence. Keep all windows from one source sequence in one split. Fit normalizers, thresholds, and calibration on training/validation data only.

**Provisional criteria**

- GO if agreement is acceptable (target about 0.70 or higher on a chance-corrected statistic, per-class results inspected, segment-level included); event transitions beat a persistence/majority baseline; and at least one event distinction adds predictive signal beyond the direct classifier.
- REVISE if assessing/preparing are unreliable: merge or redefine before adding architecture.
- NO-GO for explicit event factorization if labels are not reproducible or do not beat simpler labels; a binary or coarse-state model may still be tested.

The agreement target is a practical pilot threshold and must be frozen before model test results are seen.

### Gate 1b: Synthetic ground-truth check (new)

Simulate pedestrians from a known gap-acceptance or evidence-accumulation model whose response contrasts across vehicle profiles are known by construction, including heterogeneity across simulated participants.

- Can F_θ recover the known contrasts, including for held-out profile parameters?
- Can M3 and M2-all-scenarios be distinguished at all, and at what sample size? Use this to estimate required participants and trials for Gate 3.
- Does M4's response loss help when ground truth exists?

GO if the pipeline recovers known contrasts and the comparison is not degenerate. A pipeline that fails here will not succeed on human data. Success is a sanity check only.

### Gate 2: Controlled vehicle-intervention pilot

**Purpose.** Determine whether vehicle behaviour produces measurable differences in event transitions under control, and create data to evaluate response predictions.

**Setup.** A pedestrian-in-the-loop VR/simulator study with repeated standardized crossing scenarios. Core design: three profile families (maintain speed; gradual deceleration; yield and stop), **each generated from continuous parameters with at least 4 to 6 parameter levels in total** so that held-out levels exist for interpolation and extrapolation tests. Three fixed profiles alone cannot test generalization to an unseen profile. Vary one extra factor (initial TTC or gap) only if control is maintained; avoid large factorial designs before participants respond reliably.

Feasibility sample: roughly 20 to 30 participants with repeated trials per condition. This estimates event rates, variability, and effect sizes; it is not a confirmatory sample-size recommendation. Run a formal power analysis (using Gate 1b simulations) for the confirmatory study.

**Controls**

- Randomize and counterbalance order; exclude practice trials; record trial number for learning/habituation.
- Matched initial pedestrian and vehicle states; **identical pre-divergence phase; prediction time at or before divergence** so history is not post-treatment.
- Physically feasible braking; same instructions in all conditions.
- Log the *assigned* profile, not only the realized trajectory.
- The simulated vehicle is non-adaptive; state this as a limitation.
- Safety procedures, rest intervals, withdrawal.

**Record per trial:** scene/VR observations; pedestrian position and trajectory; pose/orientation if available; event-state sequence; crossing initiation time; crosses/waits/aborts; accepted gap and vehicle state at initiation; assigned profile and parameters; trial order.

**Estimand.** The assigned profile is the intervention. Primary outcome: probability of a predeclared transition (for example assessing → preparing or preparing → initiating) within a predeclared horizon. Estimate contrasts with a mixed-effects or repeated-measures model with participant effects, trial order, and predeclared covariates; report uncertainty intervals. Repeated trials estimate response distributions and average within-participant contrasts; they do not reveal both potential outcomes for one trial.

**Decision**

- GO if profiles are implemented reliably; participants respond sensibly; event labels are observable at usable rates; at least one predeclared contrast shows a measurable difference with an informative interval; missingness and failures are manageable.
- REVISE if profiles are not perceived as distinct or event labels are too ambiguous.
- NO-GO for counterfactual response claims if randomized profiles do not produce measurable differences or cannot be reliably manipulated.

### Gate 3: Test the response-signature contribution

**Models.** All neural models share the same history, scenario inputs, data partitions, and as similar a backbone and total capacity as possible.

| ID | Model | Role |
|---|---|---|
| M0 | Direct factual intention classifier | Conventional reference |
| M1 | Event-transition predictor, no vehicle conditioning | Event prediction alone |
| M2-factual | Action-conditioned; only the factual/assigned profile's prediction passed to the head | Basic comparator |
| M2-all | Action-conditioned; **all** conditional distributions passed to a comparably sized head | **Strongest comparator** |
| M3 | M2 plus explicit response signature R | Signature as feature |
| M4 | M3 with paired/intervention response supervision | Value of the response objective |
| M5 | Gap-acceptance / evidence-accumulation / IRL baseline | Does a mechanistic or policy model explain the same behaviour? |

If M5 is too costly, mark it deferred; do not claim superiority over it. A gap-acceptance model is cheap and should be preferred over a full IRL model.

**Fairness controls**

- M2-all must see the same intervention-conditioned distributions used to compute R, with matched parameter count and tuning budget.
- R is a linear function of the M2-all inputs; M3 vs M2-all therefore tests inductive bias and optimization, not information. Interpret accordingly.
- Add a **shuffled-contrast control** (contrasts computed against a random reference) to show that gains, if any, depend on the structured reference.
- Add a **factual-consistency check**: the factual-profile prediction from F_θ should match the factual outcome, confirming that any added value is not simply recovered from P^{(a_fact)}.

**Primary endpoint (single, pre-registered).** Held-out-profile event-transition NLL on held-out participants, M4 vs M2-all. All other metrics are secondary; correct for multiple comparisons or label them exploratory.

**Evaluation**

1. Held-out-profile event NLL and calibration (primary).
2. Held-out response error: predicted contrasts vs randomized-condition contrasts estimated from held-out experimental data (at stratum/participant-aggregate level, not per trial).
3. Crossing outcome under the assigned profile (T1) and under the factual profile on JAAD/PIE (T2): AUPRC, AUROC, Brier score, log loss, calibration.
4. Participant generalization: evaluate on excluded participants.
5. Profile generalization: hold out parameter levels (interpolation) and, separately, an extreme level (extrapolation).

**Statistical practice**

- Participant-level bootstrap or hierarchical models, not frame-level.
- Identical grouped folds across models; report mean and intervals over seeds and folds.
- Hyperparameters chosen within training/validation data; no repeated test-set inspection.
- Report effect sizes and intervals; with roughly 20 to 30 participants, the Gate 3 comparison in the pilot is **exploratory**. Pre-specify an equivalence/non-inferiority margin so a null is interpretable. The confirmatory comparison needs the larger, powered study.

**Provisional criteria.** GO to a larger study if all hold:

1. M3 or M4 improves the primary endpoint over M2-all, with an interval that excludes zero or the pre-specified margin.
2. The improvement is consistent across participant-grouped folds and is not driven by one participant or scenario.
3. Crossing-outcome calibration or performance improves, or there is a clear generalization benefit on held-out profiles.
4. Ablation (shuffled contrast, removal of the response loss) attributes the benefit to the signature or response objective.
5. The result is not explained by capacity or extra scenario information.

An initial engineering threshold of about a 5% relative reduction in held-out event NLL may be used, but it is arbitrary; derive the final value from variance estimates, the power analysis, and application needs.

- REVISE if event prediction improves but intention does not: reframe as behavioural forecasting.
- NO-GO for the central claim if M3/M4 do not beat M2-all or fail on held-out interventions.

---

## 5. Separate test: does JEPA help?

Do not conflate with the response hypothesis. After Gate 3, compare the best supervised action-conditioned predictor, the same architecture with a JEPA-style future-latent objective, and optionally a frozen V-JEPA 2 representation with a lightweight head. Keep size, history, profiles, and data matched.

Evaluate held-out-profile NLL, held-out participants, data efficiency at several training fractions, calibration, and robustness to corruption or missing features.

- If JEPA helps, retain it.
- If not, keep the response method with a simpler predictor.
- If a frozen V-JEPA 2 helps only through visual feature quality, call it a representation choice.

Caveat: JEPA on low-dimensional kinematic features has limited room to help and carries collapse risk; a fair test of P-H5 likely needs a video or pose input.

---

## 6. Compact pilot model

1. Input encoder: MLP/temporal encoder over tracks, pose, TTC, gap, scene features.
2. Physical head: future pedestrian position/velocity.
3. Event head: future event-state distributions.
4. Vehicle-profile encoder: encodes the candidate trajectory from its parameters.
5. Shared **step-wise** transition predictor (interaction state updated from predicted pedestrian state at each step).
6. Response-signature builder: contrasts against the reference profile.
7. Intention head: crossing within the predeclared horizon from factual state and signature.

For profile a:

\[
\hat P^{(a)}_{t+1:t+K}=F_\theta(Z_t,a,C_t),\quad
R_t=\operatorname{concat}_{a\ne a_0,k}\big(\hat P^{(a)}_{t+k}-\hat P^{(a_0)}_{t+k}\big),\quad
\hat y_t=G_\psi(Z_t,R_t).
\]

The matched baseline uses the same F_θ outputs, passed by ordinary concatenation to an equal-capacity head.

---

## 7. Leakage and confound checks

**Data leakage**

- No adjacent windows from one video across splits.
- No participant in both train and test when claiming unseen-participant generalization.
- No future observations in current TTC, event labels, or features.
- Normalization and calibration fit on training/validation data only.

**Intervention leakage**

- Log the randomized assigned profile; distinguish assigned treatment from realized trajectory and any adaptive controller feedback.
- Do not label a trial by an observed vehicle response that the pedestrian influenced.
- **Prediction time is at or before profile divergence**; features computed after divergence are post-treatment.
- Profiles are physically plausible and sufficiently distinct.

**Outcome leakage**

- Define the prediction cutoff before event onset.
- Event annotations used as inputs come only from the past.
- No future crossing label in the signature.

**Confounding and heterogeneity**

- Randomize order; record trial number; use participant effects or grouped evaluation.
- Report whether signatures generalize to new participants or only personalize known ones.
- Do not call model-generated counterfactuals causal without controlled assignment or defensible identification.

---

## 8. What counts as a successful pilot

Not a high crossing AUROC. The chain of evidence is:

1. Event states are reproducibly observable.
2. Randomized profiles change the distribution of transitions.
3. A model predicts those changes on held-out participants and profile parameters.
4. The signature or response objective adds value over M2-all.
5. The benefit extends to crossing outcomes or clear generalization, not only an auxiliary metric.
6. The result is robust to participant-level evaluation and uncertainty analysis.

If only 1 to 3 pass, the work may support a behavioural response forecasting paper, not the full intention-inference claim.

---

## 9. Go / revise / stop decision table

| Finding | Decision | Consequence |
|---|---|---|
| Event labels unreliable | Revise | Merge/redefine classes; do not build the factorized model. |
| Synthetic check fails | Fix pipeline | Do not collect human data yet. |
| Vehicle manipulations do not change behaviour | Stop or redesign | The response signal may not be useful in this setting. |
| Conditional predictor works, signature and response loss add nothing | Stop central claim | Keep action-conditioned prediction only if independently valuable. |
| Signature improves events but not intention | Revise claim | Reframe as event forecasting. |
| Improvement only on random frame splits | Stop and fix evaluation | Likely leakage; rerun grouped tests. |
| Improves held-out profiles and participants | Go | Run a powered confirmatory study. |
| JEPA adds nothing | Simplify | Keep response modelling; drop JEPA or use as feature encoder. |
| Simulator result fails on real data | Revise | Study domain transfer; narrow claims. |

---

## 10. Minimum paper-worthy evidence

- Event annotation scheme with reliability evidence (segment-level included).
- Randomized, parameterized vehicle-profile interventions with held-out levels.
- Participant-grouped generalization.
- Strong action-conditioned baseline with equivalent scenario information and matched capacity.
- Ablations: response objective, shuffled contrast.
- Gap-acceptance or IRL comparison where feasible.
- Calibrated predictive distributions; separate JEPA ablation.
- Transparent limitations on simulator-to-real transfer, non-adaptive vehicles, and individual-policy identification.

A small pilot establishes feasibility and effect sizes; it cannot support broad claims about real pedestrians.

---

## 11. Immediate action checklist

- [ ] Audit JAAD and PIE annotations and metadata; check for existing behaviour/intention labels.
- [ ] Confirm whether participant IDs exist.
- [ ] Define target, horizon, and prediction time relative to profile divergence.
- [ ] Draft the event handbook; double-annotate a sample; compute frame- and segment-level agreement.
- [ ] Implement B0, B1, B2, B3.
- [ ] Build the synthetic ground-truth simulator and run Gate 1b; derive power estimates.
- [ ] Start ethics approval; decide whether VR/pedestrian-in-the-loop data are feasible.
- [ ] Specify parameterized randomized profiles (4 to 6 levels) with a shared pre-divergence phase.
- [ ] Freeze participant/sequence splits, primary endpoint, and equivalence margin.
- [ ] Run the controlled feasibility study.
- [ ] Compare M2-all vs M3 vs M4 with shuffled-contrast and response-loss ablations.
- [ ] Decide on JEPA only after the response-signature test.

---

## 12. Final pilot recommendation

Do not start with the full ICE-PRISM architecture. Start by testing whether the response signature, and especially the response objective, has measurable value:

\[
\boxed{\text{Action-conditioned predictor with all scenario outputs}\quad\text{vs.}\quad\text{the same predictor plus explicit response signature / response loss}}
\]

Use synthetic ground truth to verify the pipeline, controlled randomized conditions to validate response distributions, and JAAD/PIE for observational pretraining and external evaluation, not as proof of unobserved counterfactual outcomes. If the signature or response loss wins on held-out profiles and participants, proceed to the full factorized JEPA architecture. If not, simplify or drop the central claim instead of adding branches and losses.
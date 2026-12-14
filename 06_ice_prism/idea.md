# ICE-PRISM: Intervention-Conditioned Event-Transition JEPA for Pedestrian Crossing-Intention Prediction

**Document:** Research idea specification (revised)
**Status:** Concept proposal; novelty and feasibility not yet established
**Primary task:** Pedestrian crossing-intention prediction (not general trajectory prediction)
**Companion document:** `pilot.md` (hypotheses there are prefixed `P-`; hypotheses here are prefixed `I-`)

---

## 1. Executive summary

ICE-PRISM is a proposed predictive model for pedestrian crossing-intention inference. The hypothesis is that a pedestrian's likely crossing decision is not fully described by current motion, appearance, or the single vehicle trajectory observed in a clip. Additional predictive structure may lie in how the pedestrian's future behavioural-state transitions are expected to change under alternative vehicle behaviours.

The model represents a scene through three task-specific latent factors:

1. **Physical dynamics (Z_p):** position, velocity, acceleration, pose, gait, movement relative to curb and road.
2. **Behavioural event state (Z_b):** stages such as waiting, assessing, preparing, initiating, crossing, aborting.
3. **Interaction state (Z_i):** pedestrian-vehicle relationship (distance, TTC, vehicle speed, deceleration, yielding, gap).

An action-conditioned latent predictive model predicts future physical and behavioural states under a specified future vehicle trajectory. Evaluating the same observed history under several vehicle trajectories gives a set of conditional behavioural transition distributions. Their differences form a **response signature**, which an intention estimator receives together with the factual pedestrian state.

The contribution is not a three-branch network, V-JEPA, or generated hypothetical futures; each has substantial precedent. The narrower hypothesis to test is:

> A structured representation of how predicted pedestrian behavioural transitions vary across alternative vehicle behaviours improves vehicle-response prediction and generalization to unseen vehicle-response conditions, and possibly crossing-intention inference, beyond a conventional action-conditioned predictor with equivalent scenario information.

This is a hypothesis, not a novelty claim. The signature is a deterministic function of the conditional predictions (Section 6.4), so any benefit must come from inductive bias, sample efficiency, calibration, or the response-specific training objective, not from new information.

---

## 2. Problem formulation

### 2.1 Conventional formulation

\[
P(Y_t=1\mid H_t,C_t),
\]

with H_t the observed pedestrian history up to t, C_t the scene and traffic context, and Y_t a crossing-intention or future-crossing target. A model of this form learns mainly from the vehicle behaviour that happened to occur in the recorded clip.

### 2.2 ICE-PRISM formulation

Let A_v be a specified future vehicle behaviour. ICE-PRISM predicts

\[
P_\theta(S_{t+1:t+K},X^p_{t+1:t+K}\mid H_t,C_t,A_v=a),
\]

where S is the behavioural event state, X^p the physical state, K the horizon, and a one vehicle-response condition.

**Notation policy.** Write `do(A_v=a)` only when the vehicle behaviour was actually randomized in a controlled experiment, or when a defensible identification strategy exists. For observational data (JAAD/PIE), write `P(S | H, C, A_v=a)` and call the output a *conditional scenario prediction*, not a causal effect.

**Pre-treatment history requirement.** H_t must be observed *before* the assigned vehicle profiles diverge. If the pedestrian history already contains behaviour caused by the treatment (for example a pedestrian reacting to early braking), conditioning on H_t conditions on a post-treatment variable, and the learned contrasts are biased. All candidate profiles must therefore share an identical pre-divergence phase, and the prediction time t must not be later than the divergence point.

For a candidate set 𝒜 = {a_0, a_1, …, a_M} the model estimates

\[
P^{(a)}_{t+k}(s)=P_\theta(S_{t+k}=s\mid H_t,C_t,A_v=a),
\]

and the response signature relative to a predeclared reference a_0 is

\[
R(H_t,C_t)=\operatorname{concat}_{a\in\mathcal A\setminus\{a_0\},\,k}\left[P^{(a)}_{t+k}-P^{(a_0)}_{t+k}\right].
\]

### 2.3 Three quantities that must stay distinct

- **Observed behavioural state:** what the pedestrian is visibly doing now.
- **Crossing intention / near-term crossing propensity:** likelihood of initiating or completing a crossing within a defined horizon.
- **Behavioural response profile:** how the predicted transition distribution changes when the vehicle's future behaviour changes.

The response profile is not intention, personality, or a stable individual policy. A stable individual-specific policy claim would need repeated observations of the same person under multiple controlled conditions.

### 2.4 Target definition and what the signature can add (new)

Under the factual vehicle behaviour a_fact, the intention label Y_t is already a function of that condition. A model that predicts P^{(a_fact)} well already has everything needed to predict Y_t. The contrasts against other profiles therefore add predictive value for the *factual* label only through inductive bias or regularization. This must be stated, not discovered late.

The signature is better matched to these targets:

- **T1 (primary): vehicle-response prediction.** Predict event transitions and crossing outcomes under *assigned or held-out* vehicle profiles. This is where a model of response structure should matter, and it is what a planner needs.
- **T2 (secondary): factual crossing outcome** under the realized vehicle behaviour (JAAD/PIE style). Report it, but do not expect large gains; a null here does not falsify T1.
- **T3 (exploratory): vehicle-independent propensity**, only if repeated controlled trials per participant support a participant-level latent. Otherwise omit.

Every reported label must be named by what it is (crossing initiation within a horizon, road entry within a horizon, crossing completion). Crossing intention, initiation, and completion are not interchangeable. A future crossing/non-crossing label is an *operational intention label*, not access to a mental state.

---

## 3. Core motivating example

A pedestrian waits at a curb while a vehicle approaches. The history shows a stationary pedestrian, head oriented toward the road, and a vehicle with a given speed and TTC. ICE-PRISM holds this history fixed and evaluates feasible future vehicle profiles:

1. **Maintain speed.**
2. **Gradual deceleration.**
3. **Yield and stop** before the crossing point.
4. **Alternative parameterizations** of deceleration or arrival time.

For each, the model predicts event-state distributions. For example, the probability of assessing → preparing may rise under deceleration while the probability of remaining in waiting stays high under maintain-speed. The contrasts feed the intention head.

All numbers in examples are illustrative unless they come from an experiment. A generated scenario is not evidence that a real pedestrian would behave that way.

---

## 4. Proposed architecture

### 4.1 Inputs

- RGB frames or pretrained video features;
- pedestrian boxes and/or pose keypoints; pedestrian track and kinematics;
- vehicle detections/tracks; relative pedestrian-vehicle geometry;
- scene context (road boundary, curb, crosswalk, lanes, signal state);
- the candidate future vehicle profile.

The first pilot should not require every source: begin with tracked kinematics, vehicle trajectories, and event labels, then add a video encoder.

### 4.2 Encoders

A video encoder supplies visual context. V-JEPA 2 is a candidate frozen extractor, not a required novelty component. Lightweight encoders process structured pedestrian and vehicle features:

\[
H_t=E_{ctx}(X_{t-L:t},C_{t-L:t}).
\]

### 4.3 Physical dynamics branch (Z_p)

Encodes what the pedestrian is physically doing: position, velocity, acceleration, pose, orientation, distance/direction to curb and road, future kinematics.

\[
Z_t^p=E_p(H_t,X^{motion}_{t-L:t},X^{pose}_{t-L:t}).
\]

It is trained to predict future kinematics and/or future physical latents and should not be forced to encode why the pedestrian moves.

### 4.4 Behavioural event branch (Z_b)

| Event | Operational interpretation |
|---|---|
| Waiting | No clear crossing-directed preparation or initiation is observable. |
| Assessing | Observable attention/orientation toward traffic; needs an explicit annotation rule. |
| Preparing | Observable pre-crossing movement (approaching the curb, orienting the body to the crossing path). |
| Initiating | Crossing-directed movement begins (stepping off the curb, entering the road). |
| Crossing | Traversing the roadway. |
| Aborting | A crossing attempt is interrupted or reversed before completion. |

The vocabulary is a proposal, not an accepted taxonomy. *Assessing* is subjective and may merge with *waiting* if agreement is poor; *aborting* may be too rare for the pilot and can start as optional. Each label needs observable evidence and an *unknown/ambiguous* option.

The branch estimates a current-state posterior and future transition distributions:

\[
q_\phi(S_t\mid H_t),\qquad P_\theta(S_{t+1:t+K}\mid Z_t,A_v,C_t).
\]

Allow skipped stages, reversals, and variable durations. Do not impose a rigid chain.

### 4.5 Interaction branch (Z_i)

Relative position and distance, closing speed, TTC (documented calculation), time and spatial gap, vehicle speed/acceleration, predicted stopping point, yielding behaviour, lane/crosswalk/signal context, other nearby vehicles.

\[
Z_t^i=E_i(Z_t^p,X^{vehicle}_{t-L:t},C_t).
\]

Relative geometry and vehicle trajectory features should be explicit rather than concatenated into a generic scene vector.

### 4.6 Factorization is not statistical independence

Z_p, Z_b, Z_i are related in reality (acceleration can be a response to a yielding vehicle). Use separate encoders, heads, and objectives to encourage specialization, and verify it with probes, ablations, and controlled interventions. Do not claim disentanglement because three branches exist.

---

## 5. Action-conditioned predictive world model

### 5.1 Vehicle condition representation

Represent the condition as a physically feasible trajectory or control profile, not a categorical token:

\[
A_v=(v^v_{t+1:t+K},a^v_{t+1:t+K},p^v_{t+1:t+K}).
\]

For the first controlled pilot use a few interpretable profiles (maintain, gradual deceleration, yield-and-stop), **generated from continuous parameters** (deceleration rate, stop distance, onset time) so that held-out parameter values exist (see `pilot.md`, Gate 2). Match profiles on initial vehicle position and speed, share an identical pre-divergence phase (Section 2.2), and enforce plausible acceleration, braking, and stopping limits. Vehicle absence is a separate scene/presence intervention and should not be mixed into the deceleration continuum.

The simulated vehicle is non-adaptive (it does not react to the pedestrian). Real encounters are bidirectional; state this as a limitation of any controlled result.

### 5.2 Shared transition operator

The same operator is evaluated for each profile. It must be rolled out step by step so that the future interaction state depends on the predicted pedestrian state at each step; a one-shot decomposition in which the future interaction state ignores pedestrian movement is not adequate:

\[
\begin{aligned}
\hat Z^i_{t+k}&=F_i(\hat Z^p_{t+k-1},\hat Z^i_{t+k-1},A_{v,t+k},C_t),\\
\hat Z^p_{t+k}&=F_p(\hat Z^p_{t+k-1},\hat Z^b_{t+k-1},\hat Z^i_{t+k}),\\
\hat Z^b_{t+k}&=F_b(\hat Z^b_{t+k-1},\hat Z^p_{t+k},\hat Z^i_{t+k}),\\
\hat P^b_{t+k}&=\operatorname{softmax}\big(D_b(\hat Z^b_{t+k})\big),
\end{aligned}
\]

with the initial state (Z_t^p, Z_t^b, Z_t^i). This may be a recurrent model or a temporal transformer; the choice is engineering, not novelty. The decoder D_b links the latent event state to the probability used for contrasts.

### 5.3 JEPA-style prediction

A target encoder (EMA of the online encoder) processes the actual future window:

\[
Z^{target}_{t+k}=E_{\bar\theta}(X_{t+k}).
\]

\[
\mathcal L_{JEPA}=\sum_{k=1}^{K}\left[d_p(\hat Z^p_{t+k},\operatorname{sg}(Z^{p,target}_{t+k}))+\eta_b\, d_b(\hat Z^b_{t+k},\operatorname{sg}(Z^{b,target}_{t+k}))\right].
\]

Notes:

- sg is stop-gradient. Distance functions, normalization, and anti-collapse design follow the chosen encoder's conventions. Collapse is a real risk with low-dimensional structured inputs; JEPA is most plausible with a video encoder.
- Where Z^b is already supervised by event labels (L_event), the JEPA term on Z^b may be redundant; test it separately.
- **Supervision limitation:** observational video supplies future targets only for the vehicle behaviour that happened. Counterfactual behavioural prediction needs controlled intervention data, a justified simulator, or an explicit identification strategy. A generated future latent is not ground truth.

---

## 6. Counterfactual scenario evaluation and response signature

### 6.1 Scenario set

Evaluate the same model and observed context under each profile in 𝒜. In a controlled simulator, the assigned profile is a randomized intervention. In JAAD/PIE alone it is only a model-generated conditional scenario.

### 6.2 Primary response signature: probability contrasts

\[
\Delta P^{(a,a_0)}_{t+k}=P^{(a)}_{t+k}-P^{(a_0)}_{t+k},\qquad
R(H_t,C_t)=\operatorname{concat}_{a\ne a_0,k}\Delta P^{(a,a_0)}_{t+k}.
\]

This is primary because each component lives in behavioural probability space and can be inspected and calibrated. Raw Euclidean distances between JEPA latents are not the main object: latent coordinates can be rotated or rescaled without changing the predictive function.

### 6.3 Secondary descriptors

Jensen-Shannon response magnitude; transition-specific contrasts (waiting → preparing, preparing → initiating); initiation sensitivity to a continuous affordance (gap, TTC); decision threshold (minimum gap at which predicted crossing probability passes a predeclared level); response uncertainty. Treat these as diagnostics until incremental value is shown. Do not add all of them to the first model.

### 6.4 Information-theoretic qualification (tightened)

R is a deterministic function of (H_t, C_t) through F_θ, and in the primary form it is a **fixed linear map of the conditional distributions** (differences against a_0). An unrestricted downstream estimator given the full set {P^{(a)}} can represent R exactly; for a network with a linear first layer, M3 and the "all scenarios" baseline are equivalent function classes. Consequently:

- R cannot contain information absent from the action-conditioned model;
- any difference between the two heads reflects optimization, sample efficiency, regularization, or calibration, and may well be zero;
- the claim with real content is about the **response-specific training objective** (paired response loss, Section 8.5), which supplies supervision the ordinary action-conditioned loss does not;
- the signature-as-feature comparison should be pre-registered with a non-inferiority/equivalence margin so that a null result is reportable rather than ambiguous.

---

## 7. Intention estimator

\[
\hat y_t=G_\psi(Z_t^p,Z_t^b,Z_t^i,R(H_t,C_t)).
\]

Possible outputs: probability of crossing initiation or road entry within a defined horizon; time-to-initiation distribution; selected transition probabilities; uncertainty. The target must follow Section 2.4. The deployed model can evaluate hypothetical profiles internally without the vehicle performing them, but validity depends on training coverage and intervention support.

---

## 8. Training objectives

\[
\mathcal L=\lambda_J\mathcal L_{JEPA}+\lambda_P\mathcal L_{phys}+\lambda_E\mathcal L_{event}+\lambda_I\mathcal L_{intervention}+\lambda_R\mathcal L_{response}+\lambda_Y\mathcal L_{intent}.
\]

Start with a small subset; add a term only when it has a distinct, measurable role.

**8.1 Physical.** \(\mathcal L_{phys}=\sum_k \operatorname{Huber}(\hat X^p_{t+k},X^p_{t+k})\), with consistent coordinates and awareness of image-to-ground-plane uncertainty.

**8.2 Event transition.** \(\mathcal L_{event}=-\sum_k\log P_\theta(S_{t+k}=s_{t+k}\mid H_t,A_v,C_t)\). A sequence objective, not only a current-state classifier. With sparse event labels, document the semi/weak-supervision strategy and report the share of directly labelled examples.

**8.3 Factual JEPA.** Trained on the vehicle trajectory that actually occurred; it does not supervise hypothetical profiles.

**8.4 Intervention outcome.** In controlled trials the simulator randomly assigns profile a; the observed outcome supervises \(\mathcal L_{intervention}=-\log P_\theta(S^{(a)}\mid H,C,a)\). Use participant-aware or hierarchical models. Log the *assigned* profile; do not infer it from the realized trajectory.

**8.5 Paired response.** \(\mathcal L_{response}=d(\widehat{\Delta P},\widehat{\Delta P}^{obs})\). A pedestrian cannot experience two vehicle futures in one trial, so \(\widehat{\Delta P}^{obs}\) must be estimated from randomized groups or repeated measures (participant-level aggregation, mixed-effects estimates), **at the granularity the data support** (profile pairs within covariate strata or participant), not per trial. Propagate uncertainty where feasible.

**8.6 Intention.** Binary horizon target: BCE. Time-to-event or multi-state targets: discrete-time hazard, survival, or sequence likelihood. Report Brier score and log loss, not AUROC alone.

**8.7 Avoid premature regularization.** No independence penalties, orthogonality constraints, or adversarial disentanglement at the outset.

---

## 9. Data strategy

### 9.1 Observational datasets

JAAD and PIE are useful for pretraining/adapting representations, factual crossing prediction, trajectory prediction, interaction features, developing the event annotation protocol, and benchmarking against conventional pedestrian-intention systems. They cannot identify the same pedestrian's response under a vehicle behaviour that did not occur. Before use, audit actual annotations, frame rate, identity availability, ego-vehicle signals, event coverage, scene diversity, and official splits. Check what behaviour/intention annotations exist before building a new event vocabulary. Do not assume required variables are present.

### 9.2 Controlled pedestrian-in-the-loop experiment

A simulator or VR study is the preferred route to counterfactual validation. Manipulate vehicle trajectories from a shared pre-divergence phase with consistent initial scene and pedestrian conditions.

- Profiles from continuous parameters, at least 4 to 6 parameter levels in total so that interpolation and extrapolation hold-outs are possible.
- Randomize and counterbalance order; include excluded practice trials; record trial number to model learning, fatigue, carry-over.
- Same participant sees multiple randomized profiles: this supports within-participant response *distributions* across trials, not observation of an individual's counterfactual.
- Record motion, event transitions, initiation time, gap acceptance, completion, aborting, and the assigned profile.
- **Ethics and safety:** obtain institutional ethics approval and informed consent before recruiting; screen for VR motion sickness; define withdrawal procedures; no exposure to real traffic.

If controlled data cannot be collected, first check for existing public controlled-yielding datasets or published trial-level data before dropping causal-response claims.

### 9.3 Synthetic ground-truth study (new)

Before human data, simulate pedestrians from a known gap-acceptance or evidence-accumulation model with *known* response contrasts. This tests whether the pipeline can recover them, and whether M3 and M2-all-scenarios can differ at all under controlled conditions. It also provides a power check for the later human study. Synthetic success is a sanity check, not evidence about people.

### 9.4 Simulator-to-real transfer

VR behaviour may differ from roadside behaviour. A simulator result supports a controlled behavioural-response claim, not a real-world causal claim. Test transfer to JAAD/PIE separately and report the domain shift.

---

## 10. Relationship to prior work and novelty positioning

These are competing precedents; ICE-PRISM must claim a narrow contribution.

| Research direction / paper | Established overlap | What ICE-PRISM would still need to show |
|---|---|---|
| Neogi et al., *Context Model for Pedestrian Intention Prediction Using Factored Latent-Dynamic CRFs* | Latent temporal dynamics and vehicle/context information for intention prediction | Intervention-conditioned event distributions and response contrasts feeding an intention estimator |
| Zhou et al., *Dependent HMM for pedestrian intention prediction: Multivariate Interaction Force* | Interaction-force modelling, discrete probabilistic intention transitions | Controlled alternative vehicle profiles; learned response-signature objective |
| Markkula et al., *Explaining human interactions on the road by large-scale integration of computational psychological theory* | Mechanistic driver/pedestrian interaction, evidence accumulation | Learned predictive representation and response-signature inference |
| Tian et al., *Interacting With Yielding Vehicles: A Perceptually Plausible Model for Pedestrian Road Crossing Decisions* | Crossing decisions under different yielding conditions | Latent event-transition model whose response profile supports sensor-based intention inference |
| Amann et al., *Optimal Behavior Planning for Implicit Communication Using a Probabilistic Vehicle-Pedestrian Interaction Model* | Pedestrian responses under alternative vehicle trajectories | Response contrasts as an intermediate representation for crossing propensity |
| Han & Xu, *Causal Intervention and Counterfactual Reasoning for Multimodal Pedestrian Trajectory Prediction* | Counterfactual pedestrian trajectory prediction | Counterfactual event-transition distributions and response-based intention inference |
| Action-conditioned JEPA / latent world models | Predictive latent dynamics conditioned on actions | Pedestrian-specific event transitions with validated response-based inference |

These are starting points for a literature audit. I have not independently verified titles, versions, or mechanisms; confirm each against the primary source before citing.

**Defensible contribution statement (if experiments support it):**

> We study whether intervention-conditioned pedestrian behavioural transition distributions, summarized as response signatures and trained with a response-specific objective, improve vehicle-response prediction and generalization to held-out vehicle profiles relative to a matched action-conditioned predictor. We evaluate with controlled vehicle-behaviour interventions.

Avoid claiming: the first causal pedestrian model; the first interaction-aware intention model; the first latent event model; the first action-conditioned world model; that JEPA solves counterfactual identification; that simulator counterfactuals prove real-world causal behaviour.

---

## 11. Main hypotheses (prefixed `I-`)

- **I-H1 Event-transition prediction.** Explicit future event-transition modelling improves behavioural-state prediction over a direct crossing classifier.
- **I-H2 Action conditioning.** Conditioning on vehicle profiles improves prediction across different vehicle behaviours relative to a factual-only predictor.
- **I-H3 Response-signature value (central).** An explicit response signature, and in particular the response-specific objective, improves held-out vehicle-response prediction and calibration over a matched action-conditioned predictor with equivalent scenario information. Improvement on the *factual* intention label (T2) is a secondary question (Section 2.4).
- **I-H4 Intervention generalization.** Training with randomized vehicle interventions improves prediction on held-out vehicle profiles.
- **I-H5 JEPA value.** A JEPA-style latent objective improves data efficiency, robustness, or generalization over a matched supervised predictor.

I-H3 is central. I-H5 is a separate architectural hypothesis; a strong I-H3 result says nothing about JEPA.

---

## 12. Failure modes and limitations

1. **No incremental signature benefit.** Likely a priori given Section 6.4; plan for the null.
2. **Target tautology.** Factual intention is already determined by the factual conditional prediction (Section 2.4).
3. **Post-treatment conditioning.** History after profile divergence biases the contrasts.
4. **Weak event annotation reliability.** Assessing and preparing may not be visually distinguishable.
5. **Insufficient intervention coverage.** Extrapolation to profiles absent from training; too few parameter levels to test it.
6. **Confounding in observational data.** Apparent responses may reflect scene, driver, or participant selection.
7. **Individual heterogeneity.** Population averages can hide participant-level variation.
8. **Latent non-identifiability.** Raw latent changes lack stable meaning.
9. **Simulator domain gap and non-adaptive vehicle.**
10. **Label ambiguity.** Future crossing is not a direct measure of mental intention.
11. **Over-complexity.** Three branches, JEPA, event transitions, and counterfactual objectives may not beat a simple model.
12. **Policy/IRL equivalence.** The signature may be approximated by a reward or gap-acceptance model.
13. **Pilot sample too small** to detect small differences between matched heads (see `pilot.md`).

---

## 13. What would make the paper convincing

1. Event states are reliably annotated and predict future transitions.
2. The model predicts responses under randomized vehicle conditions, not only the factual one.
3. Response estimates are calibrated and generalize to held-out vehicle profiles *and* participants.
4. The signature or response objective improves a response or intention outcome over a matched action-conditioned predictor with equal scenario information.
5. The improvement survives participant-level splits and uncertainty analysis.
6. Ablations attribute the benefit to the response objective rather than capacity.
7. Comparison against credible interaction-HMM, gap-acceptance/evidence-accumulation or IRL, and action-conditioned baselines.

If the response objective does not improve the matched baseline, reframe around the strongest supported component or stop.

---

## 14. Current recommendation

Treat ICE-PRISM as a hypothesis requiring a gated pilot. The first implementation should be small:

- structured pedestrian and vehicle kinematics;
- a modest event vocabulary;
- a shared, step-wise action-conditioned transition predictor;
- probability-space response contrasts;
- a crossing-intention head with an explicit target;
- a synthetic ground-truth check, then controlled intervention data.

Add a frozen pretrained visual encoder only after the response hypothesis shows promise with structured features. The decision to build the full V-JEPA 2 architecture depends on the pilot results in `pilot.md`.

---

## 15. Initial reference leads (reading and verification queue)

- Neogi, S. et al. (2019/2021). Context Model for Pedestrian Intention Prediction Using Factored Latent-Dynamic Conditional Random Fields. arXiv:1907.11881
- Zhou, Z. et al. (online 2024; journal volume 2026). Dependent Hidden Markov Model for pedestrian intention prediction: considering Multivariate Interaction Force. DOI: 10.1080/23249935.2024.2373921
- Markkula, G. et al. (2023). Explaining human interactions on the road by large-scale integration of computational psychological theory. DOI: 10.1093/pnasnexus/pgad163
- Tian, K. et al. (2025). Interacting With Yielding Vehicles: A Perceptually Plausible Model for Pedestrian Road Crossing Decisions. DOI: 10.1109/TITS.2025.3562899
- Amann, M. et al. (2025). Optimal Behavior Planning for Implicit Communication Using a Probabilistic Vehicle-Pedestrian Interaction Model. DOI: 10.1109/IV64158.2025.11097656
- Han, X. & Xu, H. (2025). Causal Intervention and Counterfactual Reasoning for Multimodal Pedestrian Trajectory Prediction. DOI: 10.3390/jimaging11110379
- Crosato, L. et al. (2022). Interaction-Aware Decision-Making for Automated Vehicles Using Social Value Orientation. DOI: 10.1109/TIV.2022.3189836
- Camara, F. et al. (2020/2021). Pedestrian Models for Autonomous Driving Part II: High-Level Models of Human Behavior. arXiv:2003.11959

Before citing any item, confirm the final title, authors, venue, year, DOI, and the exact mechanism in the primary source and supplement.
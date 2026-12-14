# LIA-JEPA: Pedestrian Intent as a Latent Response Type of an Ego-Action-Conditioned World Model

*Working title: "Intent Is What the Driver Can't Explain: A Latent-Intent, Action-Conditioned JEPA for Pedestrian Crossing Prediction"*

---

## 0. Changes after the novelty check (v2, Nov 2026)

The focused check found no JEPA or latent world model for pedestrian intent. It did find close precedents for two of v1's pieces:

| Precedent | What it already does | Effect on LIA-JEPA |
|---|---|---|
| *Where Will They Go?* (arXiv 2606.18824, Jun 2026) | A CVAE trajectory predictor on PIE/JAAD with separate **crossing and non-crossing modes**, plus a mode-consistent query decoder | "Discrete future modes tied to crossing" is **no longer a contribution**. v1's modes were *outcome* modes, so they overlapped directly |
| Ego-conditioned generative prediction for MPPI (arXiv 2608.21400) | Predicts other agents' futures given a candidate ego trajectory, with **no** latent interaction variable | "Plan-conditioned queries" alone is **no longer a contribution** |
| Decouple Ego-View Motions (IEEE TIP, vol. 33) | Separates ego motion from pedestrian motion | Background stabilisation is kept as preprocessing only and is **not claimed** |
| Auto-JEPA, WA-JEPA, AD-E2E-JEPA, World4Drive | JEPA / latent world models for the *ego car's* own intent | No overlap. Cited as the closest JEPA work |
| **UnPIE** (Scaccia et al., *Pattern Anal. Appl.* 2025), found by the Consensus sweep | Unsupervised crossing embeddings on PIE: instance discrimination + local aggregation over ST-GCN/LSTM features, then a weighted kNN crossing classifier. 0.78 AUC on the fixed split; **0.66–0.67 mean AUC under 5-fold CV**, with some folds at 0.50 | "Crossing information emerges without intent labels" is **not new by itself**. H6 must be stated as *emergence from a predictive objective*, and must beat an UnPIE-style kNN on the same frozen features |
| Future-prediction-aided PID: PedCMT (boxes), MTMGN (poses), ODM (diffusion over occluded motion), ST CrossingPose / Zhang'22 (future frames), Yao'21 (future actions) | Predict some future quantity and feed it to the crossing classifier, all supervised | "Imagination helps" (H1) is established in box, pose and pixel space. LIA-JEPA's claim narrows to **self-supervised latent-space** futures, tested against box-space futures (A17) |
| Alrasheed et al. 2026 (arXiv 2605.15618) | Evaluates latent video prediction (V-JEPA family) for world modelling; finds favourable evidence on SSv2, EGTEA, manipulation | Supporting evidence for the latent-prediction premise. Not driving or PID |
| Riaz et al., T-ITS 2025 | Reduces crossing labels via synthetic-to-real self-labelling | Competitor for the label-efficiency claim (B4) |

**Consensus verdict (Nov 2026):** "no verified direct precedent" for a self-supervised latent world model / JEPA predicting pedestrian crossing intention from ego-camera video. **Claims therefore read "no direct precedent identified", not "first".** The sweep covered only the main query. The follow-up queries on ego separation, response types and counterfactual yield effects are still unrun, and Consensus under-indexes arXiv; neither close precedent above (2606.18824, 2608.21400) was returned by it.

**Architecture changes in v2:**
1. **z becomes a response type, not an outcome mode.** Each mode is a *policy*: how this pedestrian will respond to the ego vehicle's behaviour ("crosses regardless", "crosses only if yielded to", "waits", ...). The crossing outcome comes from **z and the plan together**. Outcome modes (cross / don't cross) are now a special case and a baseline.
2. **Joint type–plan conditioning.** v1 added the mode token and ego FiLM separately. v2 computes FiLM parameters from **[mode embedding ; plan embedding]**, so each type can respond to the same plan differently. Without this, types can't differ in plan sensitivity.
3. **Plan dropout** (p = 0.25, learned null plan). The predictor also learns the plan-marginal future. This replaces v1's heuristic "constant-speed" marginal inference mode, and it gives a direct measure of how much the plan explains.
4. **New outputs:** per-pedestrian **yield sensitivity** $Y = p(\text{cross}\mid\text{yield}) - p(\text{cross}\mid\text{maintain})$, and per-type **response curves** over deceleration levels.
5. **New hypothesis H9:** types differ in plan sensitivity. This test separates "response types" from outcome modes. If it fails, the paper falls back toward *Where Will They Go?* territory and has to say so.

The posterior is trained by cross-entropy on the winner-take-all assignment, not by aligning a CVAE prior with its posterior. That sidesteps the multimodality suppression *Where Will They Go?* reports for CVAEs. It's noted as a design point and ablated (A14), not claimed.

---

## 1. One-paragraph summary

Current pedestrian-intention (PID) models are discriminative classifiers. They map a short observed clip, plus ego speed, to a binary crossing label.

LIA-JEPA replaces this with a **latent world model of the pedestrian**:
- A frozen video-JEPA encoder embeds pedestrian-centred clips.
- An **action-conditioned predictor** forecasts the pedestrian's *future latent states* under a given **ego-vehicle plan**.
- A small **discrete latent response type** $z$ describes how this pedestrian will respond to whatever the ego vehicle does. Each type produces a different future under each plan.

**Intent is defined as the posterior over response types, inferred from the past alone.** Crossing probability is read off the futures that the inferred type produces under a given plan. The difference between the yield and maintain plans is the pedestrian's **yield sensitivity**.

Three design choices do the work:
1. **The ego vehicle enters only as an action input to the predictor, never to the intent encoder.** During training, the predictor can attribute ego-induced changes in the pedestrian's future to the ego plan. The intent latent is pushed to encode what the driver's behaviour *cannot* explain. This is a structural answer to the ego-speed "causal confusion" and driver-reaction leakage problems.
2. **Self-supervised latent prediction on every pedestrian track**, labelled or not, so the model learns pedestrian dynamics from far more data than the ~1.8k labelled PIE pedestrians.
3. **Counterfactual queries come for free.** At test time, swapping the ego plan ("yield" vs. "maintain") gives plan-conditioned crossing predictions. That is the quantity a planner needs. Plan-conditioned prediction itself exists for driving agents (2608.21400), but not with a latent pedestrian type that makes the *response* to the plan heterogeneous across pedestrians (v2, §0).

---

## 2. Motivation: what the literature review established

These are the problems we found across the ~120-paper map and our own analyses. Each is mapped to a design response.

| Problem in PID today | Evidence | LIA-JEPA response |
|---|---|---|
| **Ego speed is a shortcut / causal confusion.** Models read the driver's reaction instead of the pedestrian | Speed-only AUC 0.83 on PIE (Azarmi'24); Chen'25 (T-ITS) "causal confusion", fixed by deleting speed; our onset analysis found 16.5% of crossing test windows contain the driver's deceleration onset | Ego information is **removed from the encoder** and **re-introduced as an explicit action input to the predictor**. This mirrors Chen'25's diagnosis, but where Chen deletes speed, LIA-JEPA keeps its causal role ("not less, but in the right place") |
| **Planners need "if I yield, will they cross?"**, not a marginal over the logging driver's policy | Plan-conditioned prediction is open for ego-camera PID (our P2 audit) | The predictor is **action-conditioned**, so counterfactual plans can be queried at inference |
| **Tiny labelled data, collapse across datasets** | PIE ~1.8k pedestrians; every method drops across datasets (Gesnouin'22); IDD-PeD much harder | **Self-supervised** latent prediction on all pedestrian tracks across PIE, JAAD, TITAN, IDD-PeD and PSI; labels are only needed for a light readout |
| **Binary intent is too coarse;** behaviour is multimodal (cross, wait, hesitate, turn away) | PSI annotator distributions; TP-DID; "Coupling intent and action" (Yao'21) | **K discrete response types**, learned without labels. Intent is a distribution over types, which supports uncertainty and hesitation by design. Unlike outcome modes (*Where Will They Go?*), a type also says how the outcome depends on what the car does |
| **Skeletons are fragile** for small or occluded pedestrians; hand-built fusion stacks saturate PIE | Map clusters 5 and 8; box-only transformers reach ~0.91 | **Pretrained video-JEPA features** on pedestrian-centred clips replace hand-built pose, flow and depth streams |
| **No world model has been used for PID since pixel-space future prediction in 2019–2020** | Gujjar & Vaughan (ICRA'19); Chaabane et al. (WACV'20); our world-model search (Oct 2026) | Predict the future **in latent space**, which is the JEPA argument: cheaper and free of pixel-reconstruction burden |
| **Streaming and anticipation** are rarely evaluated | Our anticipation-gain metric; TeSTra-style streaming | The posterior over modes updates every segment at constant cost. **Prediction error ("surprise")** flags intent changes |

**What exists in the JEPA / world-model space** (all as of Oct 2026, per our searches):
- **V-JEPA / V-JEPA 2 / 2.1 (Meta):** self-supervised video encoders. V-JEPA 2-AC adds an action-conditioned predictor for a *robot's own* actions.
- **Auto-JEPA, Drive-JEPA, AD-E2E-JEPA:** JEPA for the *ego vehicle's* intent and planning on NAVSIM. None predicts another agent's intent.
- **Human-JEPA:** V-JEPA 2.1 retrained to be human-centric, evaluated on pose, action and re-ID. Not driving.
- **WA-JEPA (2608.20974), World4Drive:** joint ego trajectory + future scene latents. They don't model pedestrians.
- **Where Will They Go? (2606.18824):** crossing/non-crossing modes for pedestrian *trajectories* (CVAE, supervised, box space). See §0.
- **No PID paper uses V-JEPA-family features, latent future prediction, or an action-conditioned predictor for pedestrians** (focused check, Nov 2026).

*These are negative search results, not proofs of absence. The Consensus / Semantic Scholar sweep in `experiment_design.md` §0 is still to be run.*

---

## 3. Core idea: intent as an explaining-away latent

Write the pedestrian's future latent trajectory as
$$
\mathbf{s}_{t+1:t+H} \;=\; f\big(\underbrace{\mathbf{s}_{\le t},\ \mathbf{c}_{\le t}}_{\text{observed past}},\ \underbrace{\mathbf{a}_{t:t+H}}_{\text{ego plan}},\ \underbrace{z}_{\text{intent}}\big) + \varepsilon .
$$
- $\mathbf{s}$: pedestrian latent state;
- $\mathbf{c}$: scene context;
- $\mathbf{a}$: the ego-vehicle action (speed profile) over the horizon;
- $z$: a discrete latent mode.

**Why ego action must be an input to the predictor and not the encoder.** In logged data, the human driver reacts to the pedestrian: driver reaction is caused by intent. A discriminative classifier that sees ego speed learns to read that reaction (Chen'25's anti-causal path). In LIA-JEPA:
- The **intent posterior** $q(z \mid \mathbf{s}_{\le t}, \mathbf{c}_{\le t})$ sees **no ego signal at all**: no speed, and stabilised crops so ego motion is not visible in the background.
- The **predictor** receives the ego plan $\mathbf{a}$. Future variation that the ego plan explains (pedestrian waits because the car didn't slow; pedestrian crosses because it did) can be absorbed by $\mathbf{a}$.
- The cheapest way for the model to explain the remaining variation is through $z$. So $z$ is pushed toward **the pedestrian's own disposition, net of what the driver did**.

This is a hypothesis about what training will produce, not a guarantee. It is tested directly (§5, H3/H4).

**Crossing intent** is then
$$
p(\text{cross}\mid \text{past}, \mathbf{a}) = \sum_{k=1}^{K} q(z{=}k \mid \text{past})\ \cdot\ \kappa\big(\hat{\mathbf{s}}^{(k)}_{t+1:t+H}(\mathbf{a})\big),
$$
where $\kappa$ is a light, label-trained "crossing" readout on predicted future latents. **Plan-conditioned intent** comes from evaluating the expression under a counterfactual plan $\mathbf{a}'$.

**Response types (v2).** Each type $k$ defines a response curve over plans,
$$
\rho_k(\mathbf{a}) = \sigma\big(\kappa(\hat{\mathbf{s}}^{(k)}_{t+1:t+H}(\mathbf{a}))\big),
$$
and a pedestrian's yield sensitivity is
$$
Y = \sum_k \pi_k\,\big[\rho_k(\mathbf{a}_{\text{yield}}) - \rho_k(\mathbf{a}_{\text{maintain}})\big].
$$
If types were mere outcome modes, every $\rho_k$ would be flat in $\mathbf{a}$ (or shifted by the same amount), and $Y$ would carry no information beyond $p(\text{cross})$. **H9 tests that the curves differ in shape across types.** A type that crosses only when yielded to (steep $\rho_k$) is behaviourally different from one that crosses regardless (flat, high $\rho_k$), even when the two have the same marginal crossing probability. A planner needs exactly that distinction, and no outcome-mode model represents it.

The **plan-marginal** prediction uses the learned null plan $\varnothing$ (from plan dropout): $p(\text{cross}\mid\text{past}) = \sum_k \pi_k\,\rho_k(\varnothing)$.

---

## 4. Architecture (exact specification)

```
                 past window (T_p = 16 frames, ~0.53 s)          future horizon (H segments)
 ┌────────────────────────────────────────────────┐      ┌─────────────────────────────┐
 │ ped crop clip  (stabilised, scale-normalised)  │      │ future ped crop clips       │
 │ context clip   (4× box, stabilised)            │      │ (training only)             │
 │ box track      (ego-motion-compensated)        │      └──────────────┬──────────────┘
 └───────────┬────────────────────────────────────┘                     │
             ▼                                                          ▼
   [Frozen V-JEPA 2.1-L encoder]  ──── shared weights ────  [Frozen V-JEPA 2.1-L]
             │                                                          │
   Adapter A_θ (trainable, 2-layer MLP + LN)           Target adapter Ā (EMA of A_θ, stop-grad)
             │                                                          │
   s_{≤t} (ped tokens), c_{≤t} (context tokens), b_{≤t}                 s̄_{t+1..t+H}  (targets)
             │                                                          │
             ├──────────────► Intent posterior Q_φ ──► π = q(z | past)  (K-way softmax)
             │                    (no ego input)                       │
             ▼                                                          │
   Predictor P_ψ (transformer) ◄── FiLM( MLP([e_z ; φ(a)]) )            │
             ▲          joint type–plan conditioning                    │
             └── ego plan a_{t:t+H} (GPS speed + accel) or null ∅ (p=.25)│
             │                                                          │
             ▼                                                          │
   ŝ^{(k)}_{t+1..t+H}  for k = 1..K  ──── WTA latent loss ──────────────┘
             │
             ├──► Crossing readout κ (linear on ŝ^{(k)}) ──► p(cross | past, a)
             ├──► Response curves ρ_k(a), yield sensitivity Y
             └──► Surprise e_t = min_k ‖ŝ^{(k)}_{t} − s̄_t‖  (online, for intent-change detection)
```

### 4.1 Inputs
| Input | Construction | Why |
|---|---|---|
| **Pedestrian clip** | 16 frames, pedestrian-centred, fixed per-track scale, **background-stabilised** by a per-frame homography (ORB+RANSAC on background, pedestrian masked), 224² | Removes ego-motion zoom and parallax, so ego information doesn't leak into $s$ |
| **Context clip** | Same frames, 4× box margin, stabilised, 224² | Curb, crosswalk, vehicles, signal |
| **Box track** | $(c_x, c_y, w, h)$ in the stabilised frame, plus deltas | Cheap motion cue, free of ego motion |
| **Ego plan** $\mathbf{a}$ | GPS speed (≈12.5 Hz) and its derivative, resampled to segment rate over the horizon. **Predictor only** | The action channel. PIE's OBD speed is ~1.6 Hz (measured), so it isn't used |

### 4.2 Encoder
- **Backbone:** V-JEPA 2.1 ViT-L (dense features), **frozen**. V-JEPA 2-L is the fallback. Run in fp16 on a T4, with an fp16 vs. fp32 cosine check (≥ 0.999).
- **Tokenisation:** pool each 16-frame clip's patch tokens to **8 tokens** (2×4 spatial grid over the clip's temporal mean), separately for pedestrian and context clips. That gives $s_t \in \mathbb{R}^{8\times1024}$ and $c_t \in \mathbb{R}^{8\times1024}$.
- **Adapter** $A_\theta$: per-token LayerNorm → Linear(1024, 384) → GELU → Linear(384, 384). Trainable, ~0.6M parameters.
- **Target adapter** $\bar A$: an exponential moving average of $A_\theta$ ($\tau$ = 0.996 → 1.0, cosine schedule), with stop-gradient. This is the standard JEPA target branch, and it prevents collapse together with the frozen backbone.

### 4.3 Temporal segmentation
Tracks are cut into overlapping segments: 16 frames, stride 8 (0.27 s).
- **Past context:** the last $T_p$ = 4 segments (~1.3 s of history; 1 segment for the WACV-style 16-frame setting).
- **Horizon:** $H$ = 6 segments (~1.6 s).

### 4.4 Intent posterior $Q_\phi$
- **Input:** past pedestrian, context and box tokens. **No ego input.**
- **Model:** a 3-layer transformer (d = 384, 6 heads) with a CLS token, giving K logits $\to \pi = \text{softmax}$.
- **K = 4 modes by default** (sweep 2/4/8). Modes are **unsupervised**; their meaning is inspected afterwards.

### 4.5 Predictor $P_\psi$
- **Input tokens:** past tokens, plus $H$ learnable future query tokens.
- **Model:** a 6-layer transformer (d = 384, 6 heads), causal over the future queries.
- **Joint type–plan conditioning (v2):** **FiLM** on every layer, $(\gamma,\beta) = \text{MLP}_\ell([e_k\,;\,\phi(\mathbf{a})])$:
  - $e_k$: a learned type embedding (64-d);
  - $\phi$: a 1D-conv + MLP plan encoder over $\mathbf{a}_{t:t+H}$ (64-d);
  - $\text{MLP}_\ell$: 128→256→2·384 per layer.
  
  The concatenation lets each type respond to the same plan differently. Ego information can only modulate the predicted future, never the posterior.
- **Plan dropout (v2):** with probability 0.25 per sample, $\phi(\mathbf{a})$ is replaced by a learned null vector $\phi_\varnothing$. The predictor therefore also models the plan-marginal future, which is used for benchmark inference.
- **Output:** $\hat s^{(k)}_{t+1..t+H} \in \mathbb{R}^{H\times 8\times384}$ for each of the K modes (run as a batched K-fold forward pass).
- Size: ~12M parameters.

### 4.6 Training losses

**Stage 1 — self-supervised (no intent labels):**
$$
\mathcal{L}_{\text{pred}} = \min_k \sum_{h=1}^{H} w_h\, \big\| \hat s^{(k)}_{t+h} - \operatorname{sg}(\bar s_{t+h}) \big\|_1 \qquad \text{(winner-take-all over modes; } w_h \text{ decays mildly with } h\text{)}
$$
$$
\mathcal{L}_{\text{post}} = \operatorname{CE}\big(\pi,\ k^\star\big),\quad k^\star = \arg\min_k(\cdot)\ \text{(stop-grad)} \qquad \text{(the posterior learns, from the past only, which future will happen)}
$$
$$
\mathcal{L}_{\text{div}} = \lambda_{\text{div}}\ \operatorname{KL}\big(\bar\pi_{\text{batch}}\ \|\ \text{Uniform}_K\big) \qquad \text{(prevents mode collapse)}
$$
$$
\mathcal{L}_{\text{inv}} = \lambda_{\text{inv}}\ \operatorname{CE}\big(D(\operatorname{sg-rev}(h_Q)),\ \text{ego-decel bin}\big) \qquad \text{(optional: adversarial removal of residual ego info from the posterior's features, via gradient reversal)}
$$
Total: $\mathcal{L}_1 = \mathcal{L}_{\text{pred}} + \mathcal{L}_{\text{post}} + \mathcal{L}_{\text{div}} (+ \mathcal{L}_{\text{inv}})$. Also use WTA "relaxed" annealing (an ε-soft minimum early in training) to avoid dead modes.

$\mathcal{L}_{\text{pred}}$ is computed with the logged plan, or with $\varnothing$ on plan-dropout samples. The winner $k^\star$ is always chosen under the logged plan, so type assignment reflects how the pedestrian actually responded to what the driver actually did.

**Plan explanatory gain** (a diagnostic, not a loss): $G_a = \mathcal{L}_{\text{pred}}(\varnothing) - \mathcal{L}_{\text{pred}}(\mathbf{a}_{\text{logged}})$ on validation. If $G_a \approx 0$, the action channel is unused and the explaining-away argument is empty.

**Stage 2 — light supervision (crossing labels):**
$$
\mathcal{L}_{\text{cross}} = \operatorname{BCE}\Big(\textstyle\sum_k \pi_k\, \sigma\big(\kappa(\hat s^{(k)}(\mathbf{a}_{\text{logged}}))\big),\ y\Big)
$$
The logged plan is used in Stage 2 **training only**, because the label reflects what happened under that plan. κ is shared across plans, so it learns "does this future latent show crossing", not "did this driver yield".
- $\kappa$ is linear on the mean-pooled predicted tokens.
- **Default:** train only $\kappa$; everything else is frozen.
- **Variant S2-ft:** also fine-tune $Q_\phi$ at a low learning rate.

### 4.7 Inference modes
| Mode | Ego plan fed to predictor | Use |
|---|---|---|
| **Marginal** | Learned null plan $\varnothing$ (v2). Constant-speed extrapolation is kept as a sensitivity check | Standard benchmark comparison, with no access to the logged future |
| **Response profile** | Deceleration grid {0, 1, 2, 3} m/s² from the current speed | Response curves $\rho_k$, yield sensitivity $Y$ |
| **Logged (oracle)** | Actual logged future speed | Upper bound / analysis only. **Never** used for benchmark numbers, because it leaks the driver's future reaction |
| **Counterfactual** | "Yield" (decelerate to stop at $a_{\text{comf}}$) vs. "maintain" | Plan-conditioned intent |
| **Streaming** | Marginal, updated every segment | Anticipation gain and surprise |

**Leakage rule:** benchmark predictions never use the logged future ego plan. The posterior $\pi$ never sees ego data. The predictor only receives a plan that is legitimate at deployment (the AV's own planned action).

### 4.8 Compute footprint (T4-friendly)
- The backbone is frozen. Per-segment V-JEPA tokens are **cached once**: PIE ≈ 90k segments × 2 clips × 8 tokens × 1024 dims in fp16 ≈ 3 GB.
- The trainable parts total ~14M parameters (adapter, posterior, predictor, readout). Stage 1 takes roughly 1–3 GPU-hours on cached tokens.

---

## 5. Hypotheses

| ID | Hypothesis | Falsified if |
|---|---|---|
| **H1 Imagination helps** | Crossing prediction from predicted future latents (plus the posterior) beats present-only features with a matched-capacity head | No gain over the matched present-only head |
| **H2 Label efficiency** | Thanks to self-supervised pretraining on all tracks, LIA-JEPA's advantage grows as labels shrink (1–25%) | No advantage at low label fractions |
| **H3 Leakage resistance** | LIA-JEPA loses less performance than speed-fed baselines on leakage-controlled (pre-reaction, phase-matched) evaluation | Drop comparable to speed-fed models |
| **H4 Explaining away** | Removing ego conditioning from the predictor makes the posterior absorb ego-related variance: higher ego-decodability from $\pi$ and worse counterfactual consistency | No difference between conditioned and unconditioned variants |
| **H5 Counterfactual validity** | Plan-conditioned predictions move in the behaviourally expected direction (yield → higher crossing), monotone in deceleration; validated in simulation where ground truth exists | Wrong or inconsistent direction |
| **H6 Emergent intent** | The unsupervised modes align with crossing and with walking/standing (high AUC from $\pi$ with **no labels** in Stage 1), **beyond what clustering frozen features already gives** (UnPIE-style kNN on present V-JEPA features at the same label budget) | $\pi$ is near chance, or no better than kNN on present features |
| **H7 Generalisation** | Smaller cross-dataset drop (PIE → JAAD / IDD-PeD) than supervised baselines | Same or larger drop |
| **H8 Surprise = intent change** | Online prediction error spikes before walking↔standing transitions and crossing onsets | No temporal alignment |
| **H9 Response heterogeneity (v2)** | Active types have different plan sensitivity: the spread of per-type $\rho_k(\text{yield}) - \rho_k(\text{maintain})$ exceeds a plan-shuffled null, and $Y$ predicts something $p(\text{cross})$ does not (e.g. the observed crossing contrast in overlap regions, or simulated ground truth) | All types shift equally with the plan (outcome modes in disguise) |

---

## 6. Novelty (claims and boundaries)

**Claimed (v2, after the focused check; a Consensus / Semantic Scholar sweep is still pending):**
1. A JEPA / latent world model for ego-camera pedestrian intent, learned self-supervised, with no direct precedent identified (focused check + Consensus sweep); also the first PID use of V-JEPA-family representations found.
2. **Structural separation of ego information:** absent from the intent pathway, present only as the predictor's action input. This is an architectural answer to causal confusion and driver-reaction leakage, which prior work handles by deleting speed (Chen'25) or ignoring it. **This is the lead claim.**
3. **Intent as a latent response type:** a discrete latent whose types differ in *how* the pedestrian responds to the ego plan, yielding per-pedestrian **yield sensitivity** and response curves. This is conditional on H9 holding.

**Not claimed:**
- the JEPA objective (V-JEPA);
- action-conditioned predictors (V-JEPA 2-AC, for the robot's own actions);
- winner-take-all multi-hypothesis prediction (established in trajectory forecasting);
- **crossing / non-crossing outcome modes** (*Where Will They Go?*, 2606.18824);
- **plan-conditioned prediction of other agents** as such (2608.21400; Tolstaya'21; M2I);
- ego-motion stabilisation or decoupling (*Decouple Ego-View Motions*, TIP'24);
- unsupervised crossing representations as such (UnPIE, 2025);
- using predicted futures to aid crossing classification as such (PedCMT, MTMGN, ODM, Yao'21).

**Closest work to position against:**
- *Where Will They Go?* (mode-aware CVAE, PIE/JAAD) — the **primary** comparison, both as a baseline and in the discussion;
- 2608.21400 (ego-conditioned prediction without latent types);
- V-JEPA 2-AC; Auto-JEPA, WA-JEPA, Drive-JEPA and AD-E2E-JEPA (ego intent); Human-JEPA;
- Chaabane'20 and Gujjar'19 (pixel futures);
- SGNet, BiTraP and MTR (multimodal box/BEV futures); Tolstaya'21;
- Chen'25 (causal confusion); TP-DID and PSI (intent distributions).

**Honest caveat on "explaining away".** Logged ego actions are still confounded by intent, because the driver reacted to cues the encoder can also see. Explaining away is not identified in general. Counterfactual claims are therefore validated in simulation with known ground truth, and on real data only through consistency checks (monotonicity, behavioural priors, overlap regions). See `experiment_design.md` §E6.

---

## 7. What would make this a strong paper

- LIA-JEPA matches state of the art on the standard benchmark **without ego speed in the encoder**, beats it under leakage control and across datasets, and wins clearly at low label fractions.
- Unsupervised modes recover crossing and hesitation.
- Counterfactual predictions are behaviourally consistent and verified in simulation.

**Venues:** CoRL / ICRA / RA-L if H1–H5 hold, or CVPR/ICCV workshops on world models in driving. A T-ITS journal version could add the full benchmark suite.

## 8. Main risks
| Risk | Mitigation |
|---|---|
| Small PIE pedestrians make V-JEPA features weak | Scale-normalised crops; box-height stratified results; DINOv3 / VideoMAE alternatives in ablation |
| WTA mode collapse or dead modes | Relaxed WTA, diversity KL, K sweep, mode-usage logging |
| Predictor learns copy-last (futures ≈ present) | Copy-last and constant-velocity-latent baselines are mandatory; the pilot gates on beating them |
| Explaining away fails (posterior still encodes ego reaction) | Ego-decodability probes on $\pi$; optional adversarial $\mathcal{L}_{\text{inv}}$; reported honestly |
| GPS timing coarse or misaligned | Validate GPS vs. video lag (the method from the leakage project); fall back to visual ego-motion |
| Counterfactual claims overreach | Simulation ground truth, overlap-restricted real-data checks, careful wording |
| Track-end / label confounds inflate benchmark numbers | Standard, phase-matched and pre-reaction evaluations all reported |
| fp16 overflow on a T4 with bf16-trained V-JEPA | Cosine check; keep the LayerNorms in fp32 |
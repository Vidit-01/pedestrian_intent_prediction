# RF-JEPA: Reactivity-Factorised JEPA World Models

*Working title: "Who Responds to Me? Per-Agent Response Policies for Reconstruction-Free World Models"*

---

## 1. One-paragraph summary

Latent world models such as JEPA-style action-conditioned predictors currently sort visual change into two bins:
- **controllable**: caused by my action;
- **uncontrollable**: everything else, assumed independent of my action.

Real environments contain a third kind of change: **other agents who choose their own actions, but whose choices depend on mine.**
- A pedestrian yields more often if the car slows down.
- A driver brakes when I merge.
- A person steps aside when a robot approaches.

Every reconstruction-free world model we found either merges these agents into the controllable bin, or forces them into an action-independent bin that cannot predict them. Dueling World Models (Aug 2026) explicitly reports this failure.

**RF-JEPA** handles that third kind of change:
1. Each agent gets its own **latent action**, inferred by inverse dynamics on that agent's own latent change.
2. Each agent gets an **ego-action-conditioned response policy** $\pi_i(u \mid h, a)$ over those latent actions.
3. A per-agent **reactivity score** $r_i = $ the dependence of agent $i$'s latent action distribution on my action, computed from the learned policy without labels.

Planning rolls out my candidate actions together with sampled responses from each agent's policy.

---

## 2. Motivation

### 2.1 Where this came from
The LIA-JEPA pilot (pedestrian intent on PIE) taught three things that shape this design:

| Pilot finding | Design consequence |
|---|---|
| Frozen V-JEPA features already linearly encode crossing (AUROC 0.942); the world model added nothing at full labels | A world model must add **causal structure** (what responds to what), not better features |
| Discrete intent modes learned by winner-take-all over future latents collapsed or were uninformative (best mode 0.50) | Latent variables must come from a **bottleneck on change** (inverse dynamics), not from mode selection over appearance-dominated targets |
| PIE AUC is saturated and shortcut-prone (track-end confound) | Claims must be **interventional** and validated where ground truth exists (simulation), with real video as transfer |

### 2.2 The general problem
For entity $i$ with latent state $e^i_t$, write its change as caused by three sources:

$$
e^i_{t+1} = F\big(e^i_t,\ \underbrace{a_t}_{\text{direct effect of my action}},\ \underbrace{u^i_t}_{\text{entity's own latent action}},\ \text{context}\big),
\qquad u^i_t \sim \pi_i(\cdot \mid h_t,\ a_{t:t+k}).
$$

| Class | Definition | Example |
|---|---|---|
| **Controllable** | Change caused directly by $a_t$ | Robot arm, ego camera motion, a pushed object |
| **Reactive** | $u^i_t$ depends on $a$: $I(u^i_t;\ a \mid h_t) > 0$ | Pedestrian yielding, follower, avoider, IDM car |
| **Exogenous** | $I(u^i_t;\ a \mid h_t) = 0$ | Random walker, video background, parked-then-leaving car on a fixed schedule |

**Policy-level vs. state-level reactivity.** Iso-Dream++ models reactivity as a gated dependency of a shared noncontrollable *state* on the controllable state. RF-JEPA models it at the level of each agent's **choice distribution**: a reactive agent is a stochastic decision-maker whose action distribution shifts with mine.

The distinction matters in two cases:
- **Stochastic responses.** A pedestrian yields with probability 0.3 at speed 10 m/s and 0.8 at 5 m/s.
- **Several agents with different reactivity in one scene.** Here a single shared noncontrollable state cannot attribute the reaction to the right agent.

### 2.3 Why existing models fail on reactive agents
| Model family | What happens to a reactive agent |
|---|---|
| Action-conditioned JEPA, no factorisation (V-JEPA 2-AC, LeWM) | Its action-dependent part is absorbed into the action channel, entangling "what I do" with "how others respond". The plan cost can't distinguish the two |
| Controllable/uncontrollable split with an adversary (CF-JEPA) | The adversary *removes* action information from the uncontrollable subspace, which is exactly the reaction. The agent is either mispredicted or pushed into the controllable subspace (inverse dynamics can read $a$ from it), so planning treats it as directly controlled |
| Common-mode rejection (Dueling World Models) | The authors report it: action-correlated distractors "are not cancelled". Probes go to chance; control collapses (0.55–0.57) |
| Implicit-action distractor models (AD3) | One aggregated implicit action, inferred with agent-action effects removed. Reactive distractors are not evaluated |
| Three-branch with sparse dependency (Iso-Dream++) | Handles one shared noncontrollable state reacting to the controllable state through an event gate. No per-agent latent actions, no response policy, pixel reconstruction (RSSM) |
| Per-entity latent actions (FLAM) | Per-slot latent actions with no conditioning on a known ego action, so reactivity can't be represented |
| Scene-level latent actions in the wild (Garrido'26) | One latent action vector per step for the whole scene; no per-agent split |

---

## 3. Architecture (exact specification)

```
 frames x_{t-T..t}                       ego actions a_{t-T..t+k} (known)
       │                                          │
 [Encoder E]  sim: ViT-Tiny/8, SIGReg        ┌────┴─────────────┐
              real: frozen V-JEPA 2.1-L      │ ψ(a): MLP / 1D-conv│
       │                                     └────┬─────────────┘
 patch tokens                                     │
       │                                          │
 [Entity pooling] masks/boxes → e^i_t (i=1..N)   │
                 + global token g_t               │
       │                                          │
       ├──► Inverse model I (shared over i) ◄─────┤   (ego action given as input:
       │      (e^i_{t-1}, e^i_t, e^i_{t+1}, ψ(a_t)) │    the code needn't carry the direct effect)
       │            │                             │
       │      u^i_t ∈ FSQ codebook (|C| = 64)     │
       │            │                             │
       ▼            ▼                             ▼
 [Forward model F] transformer over {g_t, e^1_t..e^N_t};
    entity i token FiLM'd by [u^i_t ; ψ(a_t)], global token by ψ(a_t)
       │
       ▼
 ê_{t+1}, ĝ_{t+1}  ──── latent loss vs. sg(target encoder) ────

 [Response policy Π] per entity (shared weights):
    π_i(u | h^i_t, ψ(a_{t:t+k})) = (1 − γ_i) · π_exo(u | h^i_t) + γ_i · π_react(u | h^i_t, ψ(a))
    γ_i = σ(MLP(h^i_t))   (per-entity reactivity gate)
    h^i_t = transformer over entity i's last T tokens + its 3 nearest neighbours

 Outputs: rollouts under candidate ego plans (sampled u^i ~ π_i),
          reactivity score r_i, per-agent response curves
```

### 3.1 Components
| Component | Spec | Notes |
|---|---|---|
| **Encoder** (sim) | ViT-Tiny, patch 8, 64×64 input, d = 192, trained with the latent prediction loss + SIGReg (LeWM recipe) | No reconstruction |
| **Encoder** (real) | Frozen V-JEPA 2.1-L, 8 pooled tokens per entity box | Reuses the PID pipeline |
| **Entity tokens** | Mask- or box-pooled patch tokens → Linear → $e^i_t \in \mathbb{R}^{192}$; global token = mean of the non-entity patches | Pilot uses ground-truth masks; slot attention is an ablation (A6) |
| **Ego encoder** $\psi$ | MLP over $a_t$ (1-step) / 1D-conv over $a_{t:t+k}$ (plan) → 64-d | |
| **Inverse model** $I$ | 3-layer MLP on $[e^i_{t-1}, e^i_t, e^i_{t+1}, \psi(a_t)]$ → FSQ (3 dims × 4 levels = 64 codes) | **No adversary against $a$**: reaction must survive (contrast with CF-JEPA). Capacity + FSQ is the information bottleneck |
| **Forward model** $F$ | 4-layer transformer, d = 192, over N+1 tokens; entity FiLM from $[u^i_t;\psi(a_t)]$, global FiLM from $\psi(a_t)$; multi-step rollout, H = 8 | Direct ego effects flow through $\psi(a)$; agent choices flow through $u^i$ |
| **Response policy** $\Pi$ | Shared across entities: history encoder (2-layer transformer over T = 8 steps of entity $i$ + 3 nearest neighbours); two heads $\pi_{\text{exo}}(u\mid h)$, $\pi_{\text{react}}(u\mid h,\psi(a_{t:t+k}))$ (64-way softmax); gate $\gamma_i$ | Policy-level reactivity |
| **Target** | EMA encoder ($\tau$ 0.996 → 1) or SIGReg (sim) | |
| **Size** | ~5–8M params (sim) | T4-friendly |

### 3.2 Losses
$$
\mathcal{L}_{\text{fwd}} = \sum_{h=1}^{H} \Big( \sum_i \|\hat e^i_{t+h} - \operatorname{sg}(\bar e^i_{t+h})\|_2^2 + \|\hat g_{t+h} - \operatorname{sg}(\bar g_{t+h})\|_2^2 \Big)
$$
Teacher-forced for $h = 1$, open-loop with inferred $u^i$ for $h > 1$.

$$
\mathcal{L}_{\text{pol}} = \sum_i \operatorname{CE}\big(\pi_i(\cdot \mid h^i_t, a_{t:t+k}),\ \operatorname{sg}(u^i_t)\big),
\qquad
\mathcal{L}_{\text{gate}} = \lambda_g \sum_i |\gamma_i|,
\qquad
\mathcal{L}_{\text{SIG}} = \text{SIGReg}(E(x)).
$$

**Total:** $\mathcal{L} = \mathcal{L}_{\text{fwd}} + \beta\,\mathcal{L}_{\text{pol}} + \mathcal{L}_{\text{gate}} + \lambda_s\mathcal{L}_{\text{SIG}}$.

The policy is trained on stop-gradient codes so that it cannot reshape the codes to be predictable. The codes are defined by dynamics alone.

### 3.3 Reactivity score (unsupervised)
$$
r_i = \mathbb{E}_{t}\ \mathbb{E}_{a, a' \sim \mathcal{A}_{\text{probe}}}\ \operatorname{JS}\big(\pi_i(\cdot \mid h^i_t, a),\ \pi_i(\cdot \mid h^i_t, a')\big)
$$
- $\mathcal{A}_{\text{probe}}$ is a fixed set of ego plans (e.g. approach / hold / retreat).
- $r_i$ estimates the conditional dependence $I(u^i; a \mid h)$.
- The gate $\gamma_i$ is an auxiliary, cheaper readout.
- Both are reported. $r_i$ is primary, because the gate can be miscalibrated.

### 3.4 Planning
- **Search:** CEM over ego action sequences.
- **Rollout:** for each candidate plan, $M = 8$ rollouts with $u^i \sim \pi_i(\cdot \mid h, a)$.
- **Cost:** goal distance in latent space (a linear probe for position in the sim) + collision risk (a probe on entity tokens), averaged over the $M$ samples.

Two ablated planners serve as comparisons:
- **Frozen-world:** agents' $u^i$ held at their last inferred value.
- **Exogenous-only:** $\pi_{\text{exo}}$ only.

### 3.5 Identifiability note
Reactivity is identifiable only if the logged ego actions vary independently of the agents' state. This parallels the transition margin $\rho_{\text{tr}} > 0$ in *On the Identifiability of Controlled World Models* (2607.22430), here extended to reactive agents.
- **Simulation:** we control this with an exploration-noise parameter $\sigma$ and **measure reactivity recovery as a function of $\sigma$** (H5).
- **Logged driving data:** confounded (the driver responds to pedestrians). Claims there are "consistent with", never "identified".

---

## 4. Hypotheses
| ID | Hypothesis | Falsified if |
|---|---|---|
| **H1 Reactive agents break current latent world models** | Counterfactual prediction error on reactive entities is much higher than on exogenous ones for LeWM, CF-JEPA, Dueling WM, AD3 | No reactive-specific degradation |
| **H2 RF-JEPA fixes it** | RF-JEPA has lower counterfactual error on reactive entities than all baselines, **including CF-JEPA+a** (CF-JEPA with $a$ given to its uncontrollable predictor and no adversary) and Iso-Dream++ | Not better than CF-JEPA+a or Iso-Dream++ |
| **H3 Per-agent factorisation is necessary in mixed scenes** | With reactive and exogenous agents in one scene, RF-JEPA beats its own shared-latent ablation (one pooled agent token, i.e. Iso-Dream++-style) | No gap in mixed scenes |
| **H4 Reactivity is recoverable without labels** | $r_i$ separates reactive from exogenous entities (AUROC ≥ 0.85) and tracks graded reactivity strength (Spearman) | Near chance |
| **H5 Identifiability tracks exploration** | Reactivity recovery degrades as ego-action exploration noise $\sigma \to 0$, consistent with the identifiability margin | Recovery independent of $\sigma$ (suggests leakage, not identification) |
| **H6 Stochastic responses** | For probabilistic responders (yielders), predicted $P(\text{yield}\mid a)$ is calibrated; deterministic-dependency models (Iso-Dream++) under-represent the spread | No calibration advantage |
| **H7 Planning benefit** | In tasks that require exploiting or anticipating reactions, RF-JEPA planning beats frozen-world, exogenous-only and baseline planners | No planning gain |
| **H8 Real-video transfer** | On driving video with box tracks, $r_i$ ranks pedestrians and vehicles plausibly (crossing pedestrians near the ego > distant or sidewalk ones), consistent with logged ego-yield episodes | No structure |

---

## 5. Novelty

### 5.1 Claims
1. **Policy-level reactivity in a reconstruction-free world model:** per-agent latent actions with **ego-action-conditioned response policies**, inside a JEPA.
2. **An unsupervised per-agent reactivity score** $r_i$ (conditional dependence of the agent's latent action distribution on the ego action), and its identifiability behaviour as a function of ego exploration.
3. **A diagnostic result:** current reconstruction-free world models (LeWM, CF-JEPA, Dueling WM, AD3) fail specifically on reactive agents, and **the factorisation choices that make them robust to exogenous distractors are what break them on reactive ones** (CF-JEPA's adversary, Dueling WM's centring).
4. **A mixed-reactivity benchmark** (ReactGrid + Reactive-DMC + highway-env reactive/exogenous split) with ground-truth per-entity reactivity and counterfactual rollouts.

### 5.2 Not claimed
- The controllable / noncontrollable / static three-branch idea (Iso-Dream, NeurIPS'22).
- Controllable → noncontrollable dependency per se (Iso-Dream++, TPAMI'23).
- Per-entity latent actions (FLAM, 2026), latent action models (LAPO, Genie, Garrido'26).
- Controllability factorisation in JEPAs (CF-JEPA, Oct 2026); distractor-robust world models (Dueling WM, AD3, TIA, Denoised MDP).
- Causal influence detection of the agent's action on entities in RL (Seitzer et al. 2021). Our score is learned inside a latent world model from pixels and comes with a full response policy, not a per-state influence test.

### 5.3 Exact deltas vs. the closest work
| Work | What it has | What RF-JEPA adds |
|---|---|---|
| **Iso-Dream++** | Controllable → noncontrollable *state* dependency via an event gate; one shared noncontrollable branch; RSSM + pixel reconstruction | Per-agent latent actions; **stochastic response policies** conditioned on the ego action; per-agent reactivity; reconstruction-free |
| **CF-JEPA** | JEPA controllable/uncontrollable split with an adversary | Removes the assumption that uncontrollable is action-independent; a third class with its own policy |
| **Dueling WM** | Common-mode rejection; documents the reactive failure | Addresses the documented failure directly |
| **FLAM** | Per-slot latent actions, action-free | Ego-action conditioning of each slot's policy; reactivity |
| **Garrido'26** | Scene-level latent actions on V-JEPA 2 features | Per-agent decomposition with known ego action |
| **COMBAT, MAPLE** | Implicit reactive opponents (pixel diffusion; VLA tokens) | Explicit, inspectable per-agent response policies in latent space |

**Novelty status:** focused arXiv check (Nov 2026) + one Consensus sweep. No direct precedent was identified for claims 1–3.

**Remaining checks:**
- the interactive-prediction literature in BEV motion forecasting (conditional behaviour prediction, Tolstaya'21; M2I) for claim 2's *score*, though not for its learning from pixels inside a world model;
- causal influence detection follow-ups (2022–2026).

---

## 6. What would make this a strong paper
- **A clean headline figure:** existing JEPA world models' counterfactual error explodes on reactive agents while staying fine on exogenous ones; RF-JEPA stays flat.
- **The mixed-scene result (H3):** per-agent factorisation beats a shared noncontrollable latent. This is what separates the paper from Iso-Dream++.
- **The $\sigma$-sweep (H5):** turns "it works" into "it works when and because reactivity is identifiable".
- **A real-video transfer figure (H8)** connecting back to pedestrian behaviour.

**Venue targets:** ICLR / ICML / NeurIPS main track if H1–H5 and H7 hold with large effects; otherwise world-model workshops (ICLR/NeurIPS WM workshops) or RLC/CoRL.

## 7. Risks
| Risk | Mitigation |
|---|---|
| **CF-JEPA+a** (trivial fix) matches RF-JEPA | It's the primary kill criterion; tested in the pilot |
| Iso-Dream++ matches it on mixed scenes | Iso-Dream++ is a mandatory baseline; H3 is designed around its single shared branch |
| Latent action codes carry the ego's direct effect (leakage) instead of the agent's choice | The ego action is given to both $I$ and $F$; static-camera sim first; leakage probe (predict $a$ from $u$ on exogenous entities should be at chance) |
| Code collapse (all agents one code) | FSQ, code-usage logging, perplexity floor |
| Entity extraction on real video is fragile | Box tracks from existing datasets; slot attention only as an ablation |
| Confounded logged data on real video | Real-video claims are consistency-only |
| The field is moving fast (CF-JEPA, Dueling WM were Aug–Oct 2026) | Re-run the novelty search at pilot end and before submission |
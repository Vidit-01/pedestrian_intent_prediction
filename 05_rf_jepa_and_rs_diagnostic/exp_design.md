# Experiment Design: RF-JEPA

This document covers every environment, baseline, benchmark, experiment and ablation needed for the claims in `idea.md`. `pilot.md` gates all of it.

---

## 0. Novelty re-check (before and after the pilot)
- **Done (Nov 2026):** focused arXiv search plus one Consensus sweep. Closest works found: Iso-Dream / Iso-Dream++, CF-JEPA, Dueling WM, AD3, FLAM, OTF, Garrido'26, COMBAT, MAPLE.
- **To do:**
  - conditional behaviour prediction in BEV forecasting (Tolstaya'21, M2I) and how it is positioned against a world model learned from pixels;
  - causal influence detection follow-ups (Seitzer'21 → 2026);
  - "interactive world model" / "reactive agents" in model-based RL, 2024–2026;
  - forward citations of Iso-Dream++ and Dueling WM.
- **Output:** `novelty_check.md`. If a per-agent, ego-conditioned response-policy world model appears, narrow the paper to claims 3–4 (diagnostic + benchmark) plus whatever remains of claims 1–2.

---

## 1. Environments and data

| Environment | Role | Entities | Ground truth | Notes |
|---|---|---|---|---|
| **ReactGrid** (ours) | Primary; pilot | Agent + 4–8 entities of 5 types (below) | Per-entity type and reactivity strength; exact counterfactual rollouts (reset to the same state, apply a different action) | 64×64 top-down render, continuous 2D motion; NumPy, fast |
| **Reactive-DMC** (ours, built on the Distracting Control Suite) | Visual-control realism | Robot (controllable) + coloured distractor shapes, each either exogenous or reactive (motion = function of joint velocities / end-effector position + noise) | Distractor types; counterfactual rollouts via MuJoCo state restore | Mirrors Dueling WM's action-correlated stress test, made per-entity and mixed |
| **highway-env** (merge, intersection) | Driving semantics | Ego + IDM/MOBIL vehicles (reactive) + scripted-trajectory vehicles (exogenous) + optional pedestrians with probabilistic yield | Vehicle types; counterfactuals via env state copy | Top-down render 64×64 or 128×128 |
| **CARLA pedestrians** (optional) | Ego-camera realism | Ego + pedestrians with a gap-acceptance policy (reactive) and scripted walkers (exogenous) | Exact | Only if compute allows; reuses the LIA-JEPA sim plan |
| **nuPlan or PIE** (box tracks) | Real-video transfer (H8) | Ego + tracked agents | None (consistency only) | Frozen V-JEPA 2.1 encoder |

### 1.1 ReactGrid entity types
| Type | Behaviour | Reactivity |
|---|---|---|
| **Exo-walker** | Random walk with momentum | 0 |
| **Exo-patrol** | Fixed periodic route | 0 |
| **Follower** | Moves toward the agent, with speed ∝ the agent's speed | High |
| **Avoider** | Flees when the agent approaches within a radius | High, local |
| **Yielder** | Crosses a "road" band; P(cross now) = logistic(gap − approach speed of the agent) | Stochastic, graded |

**Reactivity strength knob $\kappa \in [0, 1]$:** each reactive entity mixes its reactive rule with an exogenous walk.

**Scene compositions:**
- all-exogenous;
- all-reactive;
- **mixed** (the key condition);
- *look-alike* mixed: reactive and exogenous entities share the same colour and shape, so identity can't be read from appearance.

**Logging policy:** a goal-seeking scripted agent plus Gaussian exploration noise $\sigma \in \{0, 0.1, 0.3, 1.0\}$ (identifiability sweep). Data: 2,000 episodes × 200 steps per configuration.

---

## 2. Models

### 2.1 RF-JEPA variants
| Variant | Change |
|---|---|
| **RF-JEPA (full)** | `idea.md` §3 |
| RF-shared | One pooled noncontrollable token instead of per-entity tokens (Iso-Dream++-style, in our codebase) |
| RF-noPolicy | Latent actions + forward model, no response policy (sample $u$ from a marginal) |
| RF-exoOnly | Response policy without ego conditioning ($\gamma \equiv 0$) |
| RF-adv | Adds a CF-JEPA-style adversary removing $a$ from $u^i$ |
| RF-noEgoInv | Inverse model without $\psi(a)$ input |
| RF-slots | Slot attention instead of ground-truth masks |

### 2.2 Baselines
| Baseline | Why |
|---|---|
| **LeWM** (LeJEPA world model) | Plain reconstruction-free action-conditioned JEPA |
| V-JEPA 2-AC-style predictor (small) | Action-conditioned latent predictor |
| **CF-JEPA** (2610.00727) | Controllable/uncontrollable JEPA, the closest JEPA work |
| **CF-JEPA+a** | CF-JEPA with the action given to its uncontrollable predictor and the adversary removed. **The primary kill baseline** |
| **Dueling WM** (2608.06706) | Distractor rejection; documents the reactive failure |
| **AD3** (2403.09976) | Implicit distractor actions |
| **Iso-Dream++** (2303.14889) | Controllable → noncontrollable dependency; **mandatory**, using the official code |
| FLAM (2602.16229) + ego action concatenated | Per-entity latent actions, with naive ego conditioning |
| DreamerV3 | Strong general reference |
| **DINO-WM** | Frozen-DINO latent world model; standard on PushT / B0 |
| Oracle | RF-JEPA trained with ground-truth entity types (fixed γ) | Upper bound for the reactivity machinery |

All models get the same encoder budget, data, number of seeds (5 for main results, 3 for ablations) and tuning budget (a matched number of hyperparameter trials on validation).

---

## 3. Benchmarks and metrics

### 3.0 The case for "better world model" (claims → evidence)
A reviewer will ask two things. First, is RF-JEPA a *better world model*, or only better on a benchmark we built? Second, does the extra structure cost anything where reactivity doesn't matter? The plan answers on three fronts:

| Front | Claim | Evidence | Benchmark |
|---|---|---|---|
| **1. Standard world-model benchmarks** (others' turf) | **No regression**: RF-JEPA matches the best JEPA world model where reactivity is absent | Non-inferiority (margin: 5 points of planning success) vs. LeWM, CF-JEPA, DINO-WM on *their* tasks and protocols | **B0** |
| **2. Established distractor benchmarks** | Keeps or improves exogenous-distractor robustness | Same as CF-JEPA / Dueling WM / AD3 / Iso-Dream++ setups | **B0-D**, B5 |
| **3. Reactive and mixed settings** (the new capability) | Clearly better: counterfactuals, reactivity, calibration, planning | B1–B4, B6 | B1–B4, B6 |

Plus **world-model quality diagnostics** that don't depend on any task (B0-Q), and **cost** (parameters, train time, planning latency).

**"Better" is claimed only if** fronts 1 and 2 are non-inferior **and** front 3 wins on the primary endpoints. A front-3 win with a front-1 regression is reported as a trade-off, not as "better".

### B0: Standard JEPA world-model benchmarks (no reactive agents)
Use the **exact datasets, horizons, planners and success criteria** released with LeWM (arXiv 2603.19312) and reused by CF-JEPA:

| Task | Source | Metric |
|---|---|---|
| **PushT** | LeWM / DINO-WM datasets | Planning success rate (CEM / MPC, same budget) |
| **DMC Reacher** | LeWM | Success rate |
| **TwoRoom** (navigation) | LeWM | Success rate |
| **OGBench Cube** | LeWM / OGBench | Success rate |

- **Entity handling:** these tasks have one controllable agent + objects. RF-JEPA runs with entity tokens from slot attention (or object masks where the simulator exposes them). The object is pushed, so it should be classified as **controllable / direct-effect**, which is itself a check: its $r_i$ should be low and its change explained by $\psi(a)$.
- **Reported:**
  - success rate (mean ± CI over 5 seeds × the standard number of evaluation episodes);
  - planning time per step;
  - parameter count.
- **Rule:** never compare against numbers reported in the papers. All baselines are re-run in our harness from official code, and the published numbers are listed only as a sanity check (reproduction gap reported).

### B0-D: Established distractor benchmarks
| Benchmark | Used by | What it tests |
|---|---|---|
| **Distracting Control Suite** (natural video backgrounds; cheetah-run, walker-run, reacher-easy) | AD3, Iso-Dream++, OTF, TIA/Denoised MDP line | Exogenous visual distractors |
| **LeWM tasks + moving-rectangle distractors** (up to 128) | CF-JEPA | Exogenous object distractors at scale |
| **FourRooms with rolling distractors** (incl. the action-correlated variant) | Dueling WM | Directly includes *their documented reactive failure case*. We should win on the action-correlated variant and tie on the rest |
| **CARLA** (Iso-Dream++ setting), optional | Iso-Dream++ | Reactive vehicles in its own home benchmark |

### B0-Q: Task-independent world-model quality
- **State probing:** linear probes from latents (and from predicted latents at h = 1, 4, 8) to ground-truth physical state (positions, velocities), the standard JEPA world-model diagnostic.
- **Long-horizon rollout drift:** probe error vs. horizon up to 32 steps, open loop.
- **Violation-of-expectation surprise:** latent prediction error on physically implausible vs. plausible continuations (teleport, an entity ignoring the agent). For a reactive entity, the "ignores the agent" violation should only surprise models that represent reactivity. This is a direct, task-free test of front 3.
- **VIScore** (arXiv 2608.11174), a planning-relevance diagnostic for latent world models, if its code is released.
- **Action sensitivity:** per-entity Jacobian norm of predicted latents w.r.t. the ego action, compared with ground-truth sensitivity. A model that is better at the world should match the sensitivity structure: controllable high, reactive medium and delayed, exogenous zero.

### B1: Counterfactual prediction
- **Setup:** from held-out states, roll out H = 8 steps under (i) the logged action and (ii) $K$ = 8 **intervened** action sequences, including off-policy ones (approach, retreat, stop).
- **Metric:** entity position error via a frozen linear position probe fitted on the true latents; reported **per entity class** (controllable / reactive / exogenous).
- For stochastic entities, compare distributions instead: energy distance between predicted and true outcome samples across 16 sampled rollouts.

### B2: Reactivity recovery
- AUROC of $r_i$ (and $\gamma_i$) for reactive vs. exogenous entities.
- Spearman correlation with the true reactivity strength $\kappa$.
- **Baseline scores for comparison:**
  - Iso-Dream++ dependency-gate activation attributed to entities by spatial overlap;
  - CF-JEPA+a: the action-gradient norm of each entity's predicted token;
  - Seitzer'21-style causal influence detection (CAI) on ground-truth entity states, an *upper-bound reference* that uses privileged state.

### B3: Response distribution (yielders)
- Predicted $P(\text{cross}\mid a)$ vs. true, across approach speeds and gaps.
- Metrics: ECE, Brier score, KL.

### B4: Planning
- **ReactGrid tasks:**
  - **Herd:** get followers into a zone, which requires using their reaction;
  - **Pass:** cross a yielder band without collision while minimising time;
  - **Weave:** reach a goal past avoiders + exo-walkers.
- **highway-env:** merge, intersection.
- **Metrics:** success, collisions, time to goal; CEM with a matched compute budget.

### B5: Distractor robustness
- Control with exogenous distractors only (sanity check that RF-JEPA doesn't lose CF-JEPA's robustness), and with increasing numbers of reactive distractors.

### B6: Real-video consistency (nuPlan / PIE)
- Distribution of $r_i$ by agent class and context: pedestrians at a crossing vs. on the sidewalk; vehicles ahead vs. parked.
- In propensity-overlap strata: correlation of $r_i$ with the observed change in agent behaviour across logged ego-yield vs. non-yield episodes.

---

## 4. Experiments

| ID | Question | Design |
|---|---|---|
| **E0** (no regression) | Is RF-JEPA at least as good a world model where reactivity is absent? | B0 + B0-D + B0-Q, RF-JEPA vs. LeWM, CF-JEPA, DINO-WM, Dueling WM, AD3, Iso-Dream++, DreamerV3, on the original protocols. **Run first:** a regression here changes the framing of the whole paper |
| **E1** (H1) | Do current models fail on reactive agents? | B1 per entity class for LeWM, 2-AC, CF-JEPA, Dueling WM, AD3, FLAM+a, DreamerV3, in all-exo / all-reactive / mixed. **Headline figure:** error ratio reactive ÷ exogenous |
| **E2** (H2) | Does RF-JEPA fix it? | B1 + B3, RF-JEPA vs. all baselines incl. CF-JEPA+a and Iso-Dream++ |
| **E3** (H3) | Is per-agent factorisation needed? | Mixed and look-alike-mixed scenes; RF-JEPA vs. RF-shared vs. Iso-Dream++. Vary the number of entities (2/4/8) and the reactive fraction (0.25/0.5/0.75) |
| **E4** (H4) | Is reactivity recoverable? | B2 across environments; graded κ |
| **E5** (H5) | Does recovery track identifiability? | σ sweep {0, 0.1, 0.3, 1.0}; plot B2 AUROC and B1 reactive error vs. σ. Add a **confounded logging policy** (the agent's action depends on the entity's state) at fixed σ |
| **E6** (H6) | Are stochastic responses calibrated? | B3 for RF-JEPA, Iso-Dream++, CF-JEPA+a, RF-noPolicy |
| **E7** (H7) | Does planning improve? | B4; RF-JEPA vs. RF-exoOnly vs. frozen-world planner vs. baselines |
| **E8** | Robustness kept? | B5 |
| **E9** (H8) | Real-video transfer | B6 on nuPlan or PIE box tracks, frozen V-JEPA 2.1 |
| **E10** | Diagnosis of baseline failure modes | For CF-JEPA: where do reactive entities live (controllable vs. uncontrollable subspace; probe $R^2$)? For Dueling WM: action-channel probe on reactive vs. exogenous entities |

---

## 5. Ablations
| ID | Ablation | Question |
|---|---|---|
| A1 | RF-shared | Per-agent vs. shared noncontrollable (= E3) |
| A2 | RF-noPolicy | Is the response policy needed beyond latent actions? |
| A3 | RF-exoOnly | Is ego conditioning of the policy needed? |
| A4 | RF-adv | Does a CF-style adversary destroy reactivity (expected yes)? |
| A5 | RF-noEgoInv | Does giving $a$ to the inverse model reduce leakage? |
| A6 | RF-slots vs. GT masks | Entity extraction sensitivity |
| A7 | Codebook size {8, 64, 512}; FSQ vs. continuous + noise | Bottleneck |
| A8 | Policy horizon k ∈ {1, 4, 8} | Does the agent respond to the plan or only the current action? |
| A9 | $r_i$ (JS) vs. gate $\gamma_i$ | Which reactivity readout is reliable? |
| A10 | Target: EMA vs. SIGReg | Collapse prevention |
| A11 | Encoder: from scratch vs. frozen V-JEPA 2.1 / DINOv3 (highway-env, DMC) | Pretrained features |

---

## 6. Statistics and pre-registration
- **Seeds:** 5 (main), 3 (ablations). **Unit of resampling:** episode. **CIs:** episode-clustered bootstrap (2,000), paired comparisons, Holm correction within tables.
- **Primary endpoints:**
  1. E1: the reactive ÷ exogenous error ratio for CF-JEPA and LeWM (> 1.5);
  2. E2: RF-JEPA vs. **CF-JEPA+a** reactive counterfactual error on ReactGrid-mixed;
  3. E3: RF-JEPA vs. RF-shared and Iso-Dream++ on look-alike-mixed scenes;
  4. E4: reactivity AUROC on ReactGrid-mixed;
  5. **E0: non-inferiority** of RF-JEPA vs. the best baseline on B0 mean planning success (margin 5 points), and on B0-D;
  6. **E0: B0-Q violation-of-expectation** — RF-JEPA's surprise gap (implausible − plausible) for reactive entities > the best baseline's.
- `config.json` frozen before test evaluation; deviations in `deviations.md`.

---

## 7. Compute (T4 / Kaggle 2×T4)
| Block | GPU-h |
|---|---|
| ReactGrid data (CPU) | — |
| RF-JEPA + 9 baselines × 5 seeds, ReactGrid (64×64, ~5M params, ~1 h each) | ~40–50 |
| Ablations (11 × 3 seeds, ReactGrid) | ~25–35 |
| Reactive-DMC (main models only, 3 seeds) | ~20–30 |
| highway-env (main models only, 3 seeds) | ~15–20 |
| Planning evaluations | ~5–10 |
| Real-video transfer (cached V-JEPA features from the PID project) | ~3–5 |
| **B0 standard benchmarks** (PushT, Reacher, TwoRoom, Cube; RF-JEPA + LeWM, CF-JEPA, DINO-WM; 5 seeds) | ~30–45 |
| **B0-D** (Distracting CS ×3 tasks, FourRooms, CF-JEPA distractors; main models, 3 seeds) | ~25–35 |
| B0-Q diagnostics (on trained checkpoints) | ~2–4 |
| **Total** | **~170–235 GPU-h** (≈ 6–8 weeks on Kaggle quota) |

**If quota is short,** cut in this order:
1. DreamerV3 everywhere;
2. AD3 on B0-D;
3. highway-env to 3 seeds;
4. B0 to PushT + TwoRoom only.

Never cut CF-JEPA+a, Iso-Dream++ or LeWM.

Cost cutters, if needed: drop DreamerV3 and AD3 from DMC; run highway-env at 3 seeds only.

---

## 8. Timeline (after a positive pilot)
| Week | Work |
|---|---|
| 1 | Novelty re-check; baseline code (LeWM, CF-JEPA, Iso-Dream++, Dueling WM, AD3); reproduce LeWM on PushT as a harness sanity check |
| 2 | **E0 on B0** (no-regression check); Reactive-DMC + highway-env wrappers |
| 3–4 | E1, E2, E3 on ReactGrid; E5 σ sweep |
| 5 | E4, E6, E7 (planning); **B0-D** |
| 6 | Reactive-DMC and highway-env replication; E8, E10; B0-Q diagnostics |
| 7 | Ablations; E9 real-video transfer |
| 8–9 | Writing; benchmark release (ReactGrid + Reactive-DMC) |

---

## 9. Outputs
```
novelty_check.md
envs/          reactgrid/, reactive_dmc/, highway_wrappers/
data/          episodes per config (σ, composition, κ)
models/        rf_jepa_*.pt, baselines/
results/       e0_standard_b0.csv, e0_distractors_b0d.csv, e0_quality_b0q.csv, cost.csv,
               e1_failure.csv, e2_counterfactual.csv, e3_mixed.csv, e4_reactivity.csv,
               e5_sigma.csv, e6_calibration.csv, e7_planning.csv, e8_robustness.csv,
               e9_realvideo.csv, e10_diagnosis.csv, ablations.csv
plots/         error-ratio headline, σ curves, response curves, rollout strips
config.json, deviations.md
```
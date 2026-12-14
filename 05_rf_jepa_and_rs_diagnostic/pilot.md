# Minimum Pilot: Is RF-JEPA Worth Pursuing?

**Budget:** about 7–8 days and ~10–14 T4 GPU-hours. ReactGrid (our 2D environment) + one standard benchmark (PushT). Ground-truth entity masks, small models trained from scratch.

**The pilot answers six questions; each maps to a gate:**

| Gate | Question | Why it decides the project |
|---|---|---|
| **G1 The problem exists** | Do current JEPA world models (LeWM, CF-JEPA) fail *specifically* on reactive entities? | If they don't, there is nothing to fix |
| **G2 RF-JEPA fixes it, beyond the trivial fix** | Does RF-JEPA beat **CF-JEPA+a** (action given to the uncontrollable branch, adversary removed) on reactive counterfactuals? | If the one-line fix matches it, the contribution is trivial. **Primary kill criterion** |
| **G3 Per-agent factorisation matters** | In look-alike mixed scenes, does RF-JEPA beat its shared-latent ablation (RF-shared, the Iso-Dream++-style proxy)? | Separates the paper from Iso-Dream++ |
| **G4 Reactivity is recoverable** | Does the unsupervised score $r_i$ separate reactive from exogenous entities? | Claim 2 |
| **G5 It's identification, not leakage** | Does reactivity recovery drop when ego exploration noise σ → 0? | Shows the score measures what we say it does |
| **G6 No regression on a standard benchmark** | On PushT (LeWM protocol), is RF-JEPA within 5 points of LeWM's planning success? | "Better world model" requires no loss on others' turf |

Left out of the pilot: Reactive-DMC, highway-env, the full B0 suite, Iso-Dream++ official code, Dueling WM, AD3, real video, planning tasks other than PushT.

---

## 1. Fixed pilot choices
| Item | Choice |
|---|---|
| Environment | ReactGrid, 64×64 top-down, agent + 6 entities |
| Entity types | Exo-walker, Follower, Avoider, Yielder (Exo-patrol dropped) |
| Compositions | **all-exo**, **all-reactive**, **mixed**, **look-alike mixed** (identical colour/shape for all entities) |
| Logging policy | Scripted goal-seeker + Gaussian exploration noise; σ = 0.3 (main), sweep {0, 0.1, 0.3, 1.0} for G5 |
| Data | 1,000 episodes × 200 steps per composition (σ = 0.3); 500 episodes per extra σ value (mixed only). Splits 80/10/10 by episode |
| Entity tokens | Ground-truth masks (no slots in the pilot) |
| Encoder | ViT-Tiny/8, from scratch, SIGReg (LeWM recipe), shared by all models |
| Horizon | H = 8 |
| Seeds | 3 per model |
| Counterfactual test set | 300 held-out states per composition × 8 intervened action sequences (approach, retreat, stop, circle, 4 random), with exact ground truth via env reset |

**`pilot_config.json`** fixes every threshold below before any model is trained.

---

## 2. Models
| ID | Model | Notes |
|---|---|---|
| **LeWM** | Action-conditioned JEPA, no factorisation | Official code adapted to 64×64 |
| **CF-JEPA** | Controllable/uncontrollable split + adversary | Official code if released; otherwise re-implement from the paper (~1 day) |
| **CF-JEPA+a** | CF-JEPA, action given to the uncontrollable predictor, adversary removed | Kill baseline |
| **RF-JEPA** | Full model (`idea.md` §3) | |
| **RF-shared** | One pooled noncontrollable token instead of per-entity tokens | Iso-Dream++-style proxy |
| **RF-exoOnly** | Response policy without ego conditioning | Is ego conditioning needed? |
| **Oracle** | RF-JEPA with true entity types (γ fixed) | Upper bound |

Size ~5M params each. ~0.3–0.5 GPU-h per model per seed on ReactGrid.

---

## 3. Steps

### Day 0–1: Environment and data
1. Implement ReactGrid (NumPy + simple rasteriser). Unit tests:
   - **Reactivity:** followers and avoiders respond to the agent, and exo-walkers don't. Measured by the empirical $I(\text{entity move};\ a \mid \text{state})$ from 10k random-action rollouts.
   - **Yielders:** P(cross) follows the specified logistic.
   - **Counterfactual reset:** reproduces trajectories exactly.
2. Generate data for all compositions and σ values (CPU, ~2 h).
3. **Sanity check (P0):** a ground-truth-state MLP world model with entity types gives low counterfactual error for all entity classes. This confirms the task is learnable and the metric works.

### Day 2–3: Train
- LeWM, CF-JEPA, CF-JEPA+a, RF-JEPA, RF-shared, RF-exoOnly, Oracle × 3 seeds on **mixed** (σ = 0.3).
- LeWM, CF-JEPA and RF-JEPA also on **all-exo** and **all-reactive** (for G1 and the no-cost check).
- RF-JEPA × σ ∈ {0, 0.1, 1.0} on mixed (for G5).
- Train **position probes** (linear, from true latents to entity positions) once per model on train data, then freeze them.
- About 6–8 GPU-h.

### Day 4: G1, G2, G3

**Metric:** counterfactual position error at h = 8, per entity class, under intervened actions. Yielders use the energy distance over 16 sampled rollouts.

**G1 (problem exists):**
- Error ratio = reactive error ÷ exogenous error, for LeWM and CF-JEPA on mixed.
- **Pass:** the ratio ≥ 1.5 for **both**, with the CI excluding 1.
- **Also report:** the same ratio for the Oracle. It should be ≈ 1, which shows reactive entities aren't intrinsically harder to predict.

**G2 (beats the trivial fix):**
- **Pass:** RF-JEPA's reactive counterfactual error ≤ 0.8 × CF-JEPA+a's (≥ 20% relative reduction, paired CI excluding 0), **and** no worse on exogenous entities (within +5%).

**G3 (per-agent matters):**
- On **look-alike mixed**.
- **Pass:** RF-JEPA's reactive error ≤ 0.85 × RF-shared's (CI excluding 0).
- **Report:** the same comparison on regular mixed. A smaller gap there is expected, because appearance helps a shared latent.

### Day 5: G4, G5

**G4 (reactivity recovery):**
- AUROC of $r_i$ (reactive vs. exogenous entities), pooled over test episodes; also for $\gamma_i$.
- **Comparison score:** CF-JEPA+a's per-entity action-gradient norm, $\|\partial \hat e^i_{t+h} / \partial a_t\|$, averaged over h.
- **Pass:** AUROC ≥ 0.85 (CI lower bound > 0.8) **and** > the gradient-norm baseline (paired CI excluding 0).
- **Report:** Spearman with true reactivity strength, using an extra κ-graded test set of 100 episodes.

**G5 (identification, not leakage):**
- AUROC of $r_i$ vs. σ ∈ {0, 0.1, 0.3, 1.0}.
- **Pass:** AUROC at σ = 0 is at least 0.1 lower than at σ = 0.3 (CI excluding 0), **and** monotone non-decreasing within CI.
- **Leakage probe (reported):** a linear probe from $u^i$ of **exogenous** entities to $a_t$ should be at chance.

### Day 6–7: G6 (standard benchmark)
- **PushT** with LeWM's released dataset, planner (CEM) and success criterion.
- Train LeWM and RF-JEPA, 3 seeds each:
  - RF-JEPA uses two entity tokens (agent, T-block) from simulator masks, plus the global token;
  - the T-block should come out as controllable / direct-effect.
- First reproduce LeWM within ±5 points of its published PushT success. If that fails, fix the harness before comparing.
- **Pass:** RF-JEPA's success ≥ LeWM − 5 points (non-inferiority; report the CI).
- **Also report:** planning time per step and parameters.
- **Check:** the T-block's $r_i$ is low and its change is explained by $\psi(a)$, as it should be for a directly pushed object.
- ~3–5 GPU-h.

### Day 8: Memo → `decision_pilot.md`

---

## 4. Decision rules
| Outcome | Decision |
|---|---|
| **G1 fails** (current models handle reactive entities fine) | **Stop.** The problem doesn't exist in this form. Check once that ReactGrid's reactive behaviours are strong enough (P0 + the Oracle ratio). If they are, the idea is dead |
| G1 passes, **G2 fails** | **Stop as an architecture paper.** The trivial fix suffices. A short diagnostic note is optional ("action-independent uncontrollable branches fail on reactive agents; feed them the action") |
| G1 + G2 pass, **G3 fails** | Proceed only if Iso-Dream++ (official) also fails on reactive entities in the full study. Otherwise the per-agent claim is gone and the paper reduces to "Iso-Dream++ in a JEPA". Re-plan before spending more |
| G1–G3 pass, **G4 fails** | Proceed; drop claim 2 (reactivity score). The paper leads with counterfactual prediction in mixed scenes |
| G4 passes, **G5 fails** | The score may reflect leakage. Investigate (leakage probe; RF-noEgoInv) before claiming it; demote to an analysis |
| **G6 fails** (> 5-point regression on PushT) | Proceed, but the paper is framed as a **trade-off**, never "better world model". Investigate the cause first (entity tokens on PushT, the policy head interfering?) |
| **G1–G6 pass** | **Full go:** `experiment_design.md`, starting with E0 (full B0 suite) |

---

## 5. Budget
| Day | Work | Compute |
|---|---|---|
| 0–1 | ReactGrid, tests, data, P0 | CPU |
| 2–3 | 7 models × 3 seeds (mixed) + 3 × 3 (exo/reactive) + 3 σ × 3 | ~6–8 GPU-h |
| 4–5 | G1–G5 evaluation | <1 GPU-h |
| 6–7 | PushT: LeWM reproduction + RF-JEPA, 3 seeds | ~3–5 GPU-h |
| 8 | Memo | — |
| **Total** | | **~10–14 GPU-h, ~8 days** |

---

## 6. Outputs
```
pilot/
  pilot_config.json            (thresholds, seeds; hash)
  envs/reactgrid/ + tests/     (reactivity MI test, yielder logistic test, reset test)
  data/                        per composition and σ
  p0_sanity.csv
  models/                      *_seed{0,1,2}.pt
  g1_error_ratio.csv
  g2_vs_cfjepa_a.csv
  g3_lookalike.csv
  g4_reactivity_auroc.csv, g4_spearman.csv
  g5_sigma_sweep.csv, g5_leakage_probe.csv
  g6_pusht.csv                 (LeWM reproduction gap, success, planning time)
  decision_pilot.md
  deviations.md
```

## 7. Known pilot limitations (state them in the memo)
- **Ground-truth masks:** real-world entity extraction is not tested.
- **RF-shared is our proxy for Iso-Dream++.** The official Iso-Dream++ comparison is in the full study. A G3 pass is necessary, not sufficient.
- **One standard benchmark (PushT).** No regression on PushT doesn't guarantee none on Reacher, TwoRoom or Cube.
- **ReactGrid is ours.** Reviewers will want results on others' benchmarks (B0, B0-D) and a second reactive environment (highway-env) before believing the effect.
- 3 seeds; treat borderline passes as "investigate".
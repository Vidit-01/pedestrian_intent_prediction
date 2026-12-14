# ICE-PRISM next steps v2: testing whether response information is identifiable and useful

**For:** an autonomous research agent, with a human approver.
**Status:** proposed, not started. Nothing here has been run. Every threshold below is a proposal until the approver accepts it and the config is hashed (§2).

**Question to answer:** can counterfactual vehicle-response information identify pedestrian behavioural differences that factual crossing prediction cannot, and does a structured response signature add anything beyond an ordinary conditional predictor?

**Do not:** start Gate 2 or a human study, implement JEPA or a three-factor representation, or edit anything in the frozen pilot.

## Stop and ask the approver before

1. Freezing the Phase 2 config (thresholds become binding at that point).
2. Changing any frozen config, threshold, endpoint or model list after the freeze.
3. Starting Phase 3 or anything involving human data.
4. Using GPU quota. The pilot's Gate 1b ran on CPU, so CPU is the default.
5. Deleting or overwriting anything under `ICE/pilot_kaggle/` or `ICE/pilot_results/`.

Negative results are acceptable and are written up the same way as positive ones.

---

## 1. What the pilot code already establishes

Read these before designing anything. They change how the pilot's null should be read.

**F1. M3 and M2-all are equivalent by construction.** M3's head input is an invertible linear transform of M2-all's ([ice_models.py:65-66](pilot_kaggle/src/ice_models.py#L65-L66)), and `idea.md` §6.4 says so in advance. "Is M3 mathematically redundant?" is therefore answered. Any difference can only come from optimisation or inductive bias.

**F2. The signature cannot directly affect the pilot's primary endpoint.** The primary endpoint is event NLL, computed from `roll()` ([ice_gate1b.py:63-64](pilot_kaggle/src/ice_gate1b.py#L63-L64)). The signature is only fed to the crossing head ([ice_models.py:30](pilot_kaggle/src/ice_models.py#L30), [:66](pilot_kaggle/src/ice_models.py#L66)). M3 can change event NLL only indirectly, through the head's gradient into the shared backbone. So M3's null on event NLL is close to guaranteed and is weak evidence. M4 is a fair test on that endpoint, because its loss acts on the roller directly.

**F3. Models have no route to a held-out person's response trait.** `gamma` (yield sensitivity) drives drift only through `yld` ([ice_sim.py:54-55](pilot_kaggle/src/ice_sim.py#L54-L55)). During the pre-divergence history, acceleration is zero and speed is at least 9 m/s ([ice_sim.py:96](pilot_kaggle/src/ice_sim.py#L96)), so `yld = 0` and `gamma` has no effect on anything observed. Models see one trial's history and no other trials from that participant. Individual yield sensitivity is therefore unidentifiable in the pilot for any model. The simulator was already heterogeneous (`theta`, `beta`, `gamma`); what was missing is a way to observe it.

**F4. M4's loss has low information content.** It matches stratum-mean contrasts from the same randomised trials that the factual event loss already fits. It is population-level, covers at most 9 reachable strata (6 had enough data in a check run), and is small relative to the other losses (about 0.007 at the end of a 600-step check run).

**F5. The "yield" family is not qualitatively distinct within the 2 s horizon.** The stop cue `(v < 1)` cannot fire: the largest speed drop in 8 steps is 8 m/s and `v0 >= 9`. Over this horizon the profiles act as a one-dimensional deceleration ladder, which suits a GLM and makes "extrapolation" mild.

**F6. An oracle built from `mc_truth` contains the answer.** `mc_truth` conditions on the trial's true evidence state and traits. Feeding it for the evaluated level hands the model the target distribution. Improvement would then be automatic and would say nothing about learnability. The oracle needs the ladder in §3.3.

### Consequences for the plan

| Plan item | Change |
|---|---|
| Investigation A: "is M3 redundant?" | Answered analytically (F1). Replace with a route audit and the oracle ladder |
| M3-oracle, single condition | Replace with a ladder separating population, trait, trial-state and ceiling information (F6) |
| "Oracle improves, learned doesn't → estimation problem" | Only valid at the population rung. A trait oracle improves simply because traits are otherwise unobserved (F3) |
| Phase 2 models without participant context | Cannot recover individual responses on held-out participants. A context set is required (F3) |
| Phase 2 model names M0-M5 | Renamed V/O/G here because they collide with pilot names |
| Three outcomes A/B/C | Added outcomes for "context helps but signature doesn't" and "GLM suffices" (§7) |

---

## 2. Phase 0: freeze

1. Write `ICE/v2/FREEZE_MANIFEST.sha256` with hashes of every file in `ICE/pilot_kaggle/`, `ICE/pilot_results/`, `ICE/idea.md` and `ICE/pilot.md`. Re-verify at the end of every phase.
2. All new work goes in `ICE/v2/`. New code imports the pilot modules or copies them under new names. It never edits them.
3. Keep `ice_sim.py` unchanged. The new simulator is `ICE/v2/src/ice_sim_v2.py`.
4. Write `ICE/v2/config/phase2_config.json` and its SHA-256 only after approval. Dry runs before the freeze use a separate seed range and may report only runtime and simulator validation, never model metrics.

---

## 3. Phase 1: diagnose the pilot's null (existing simulator)

### 3.1 Route audit (no training)

Record F1-F5 with a short script: the invertibility of the M2-all → M3 input map; the computation graph from signature to event NLL; numerical confirmation that `yld = 0` throughout history; and the maximum speed drop across profiles and `v0`.

### 3.2 Objective sensitivity for M4

Gradient diagnostic first, no sweep. On a trained M2-all, compute the cosine similarity between the gradients of the event loss and the response loss with respect to roller parameters, and the ratio of their norms, over 20 batches.

Then one pre-specified sensitivity grid, N = 60, 6 replicates:

| Factor | Levels |
|---|---|
| λ | 0.1, 1, 10 |
| Contrast form | stratum-level (pilot), trial-level contrast against `mc_truth` (oracle supervision, as a capacity check only) |

Reading: if trial-level oracle supervision does not improve the endpoint, the objective is not the limiting factor.

### 3.3 Oracle ladder

Give the oracle vector a route to the endpoint: concatenate `o` to `z0` before `roll()` and the head. Evaluate on held-out profiles (levels 2 and 5) and held-out participants, N = 60, 6 replicates. Oracle contrasts are computed on the training levels only, so they never contain the evaluated level.

| Rung | Input `o` | Tests |
|---|---|---|
| M2a | none | Reference (pilot model) |
| M3r | Learned signature from a first-pass roll, detached, fed to a second-pass roll | Whether a learned signature helps once it has a route (F2). Still a function of the same inputs |
| O0 | O3's vector, permuted across participants | Negative control |
| O1 | Population contrasts: true simulator contrasts averaged over prior-drawn participants matching the trial's `s0`, `v0`, `d_t0` | Population response information |
| O2 | Trait contrasts: participant's true contrasts averaged over 32 fresh trials | Individual trait information, no trial state |
| O3 | Trial contrasts: `mc_truth` at training levels, with true evidence state and traits | Trait plus hidden state |
| O4 | Not an input. NLL of `mc_truth` at the evaluated level, 2,000 draws, smoothed | Bayes ceiling |

"Gain" means relative NLL reduction vs M2a of at least 5% with a participant-bootstrap CI excluding 0.

| Observation | Reading |
|---|---|
| M2a within 2% of O4 | No room for improvement in this simulator. Conclude nothing about the hypothesis |
| O1 gains | M2a under-learns population responses: an estimation problem |
| O1 no gain, O2 gains | Population responses are already learned; the unexploited information is individual. Expected from F3. **It shows traits help, not that signatures do** |
| O2 and O3 no gain, room to O4 | Response information is not useful for this target |
| O0 gains | Leak in the pipeline. Stop and fix |

---

## 4. Simulator v2

All parameter values are starting points, to be calibrated against simulator ground truth only, before any model is trained.

Changes from v1:
- Horizon `K = 16` (4 s), so the stop cue can fire and `yield` differs in kind from `gradual`. `L = 8` is unchanged.
- Six profile levels as in v1, the same train/held-out assignment.

| Parameter | Meaning | Distribution |
|---|---|---|
| `theta` | Accepted gap threshold (conservative vs aggressive) | As v1: N(4.0, 0.8) |
| `beta` | Sensitivity to gap | As v1: LogNormal(log 0.8, 0.3) |
| `gamma` | Sensitivity to deceleration | World-dependent, below |
| `tau` | Reaction delay, steps | {0, 1, 2, 3}; `yld` reads acceleration at `k - tau` |
| `b` | Willingness to cross regardless of vehicle: constant drift | N(0, 0.15) |
| `rho` | Evidence leak (low persistence, hesitation) | LogNormal(log 0.1, 0.5) |

| World | Population | Purpose |
|---|---|---|
| **W1, matched types** | Type A: high `gamma`. Type B: low `gamma`. Identical `theta`, `beta` priors, `tau = b = rho = 0` | Identifiability. Because `yld = 0` in history and at level 0, the two types have **exactly the same law** for history and level-0 outcomes |
| **W2, continuous** | `theta, beta, gamma` continuous, `tau = b = rho = 0` | Near the GLM's model class |
| **W3, misspecified** | All parameters active, and `gamma` applies only when `tta > theta_i` | Outside the GLM's class |

Validation (must pass before any model trains):

| Check | Requirement |
|---|---|
| W1 response gap at level 4 | Mean S differs between types by at least 0.40 |
| W1 level-0 crossing | Types differ by at most 0.02, MC error included |
| W1 history match | A classifier on history cannot separate types: AUROC at most 0.55 |
| Spread (W2, W3) | SD of S_i across participants at least 0.15 at level 4 |
| Base rates | P(cross) between 0.10 and 0.90 at every level |
| CRN | Identical draws give identical rollouts |

Illustrative targets from the plan (A: 0.80 under yield / 0.20 under pass; B: 0.30 / 0.25) are not required. In W1 the pass-condition rates are equal by construction.

---

## 5. Definitions

- `C`: crossing within the horizon. State 3 is absorbing into 4, so `P(C | a) = P(S_K in {3, 4} | a)`, available from the roller's final step.
- `Q_i`: participant i's query trials. `C_i`: their context set.
- **Individual response sensitivity:** `S_i(l) = mean over t in Q_i of [P(C | do(l), state_t, traits_i) - P(C | do(0), state_t, traits_i)]`, computed by `mc_truth`.
- `S_hat_i(l)`: the same quantity from model predictions, each query trial rolled under all profile levels.
- **Response MAE:** `mean over i, l of |S_hat_i(l) - S_i(l)|`.
- **Response correlation:** Spearman between `S_hat_i(l)` and `S_i(l)` across held-out participants, per level.
- **Primary levels:** held-out levels 2 and 5. Secondary: level 4.

---

## 6. Phase 2: decisive experiment

### 6.1 Supervision regimes

The context set is what makes recovery possible or impossible.

| Regime | Context for a held-out participant | Expected on W1 |
|---|---|---|
| R0 | None | Not identifiable. Response correlation about 0 **must** hold |
| R1 | k trials, all at level 0 | Not identifiable: same law. Correlation about 0 **must** hold |
| R2 | k trials balanced over training levels, at least one yield trial (level 4) | Identifiable, improving with k |

R0 and R1 are negative controls. A correlation above 0.10 with a CI excluding 0 on W1 means leakage, and the run is invalid until it is explained.

Observational settings where the vehicle's behaviour depends on the pedestrian (confounded logging) are out of scope here. Results do not transfer to PIE or JAAD.

### 6.2 Models

All share the pilot backbone and budget unless stated. The context encoder is a permutation-invariant set encoder over (history summary, profile, outcome) per trial.

| Name | Plan's name | Description |
|---|---|---|
| V0 | M0 | Factual classifier, history only |
| V1 | M1 | Action-conditioned predictor, no context (pilot M2f) |
| V2 | not in plan | V1 + free participant embedding from the context set. The fair comparator for V3 |
| V3 | M2 | V1 + context encoder through a **structured signature bottleneck**: the context maps to estimated contrasts per training level, which condition the roller. Proposed contribution |
| V3s | not in plan | V3 with context from a different participant. Negative control |
| V4 | not in plan | V3 + within-participant paired response loss. Secondary |
| O2 | M3 | Trait oracle, upper bound on recoverable information |
| G1 | M4 | Hierarchical gap-acceptance GLM: hazard features as pilot M5, random intercept and deceleration slope per participant, MAP-estimated from context |
| G2 | not in plan | Shrunken empirical contrast from the context set; shrinkage chosen on validation participants |
| K1 | M5 | Profile-conditioned Markov event model. Tests whether event transitions are needed |

V3 is not equivalent to V2: the bottleneck restricts the function class, so any gain is inductive bias or sample efficiency. Results for V3 vs V2 should be read that way, and the expected location of a gain is small N and small k.

### 6.3 Design

| Factor | Levels |
|---|---|
| World | W1, W2, W3 |
| Training participants N | 30, 60, 120 |
| Context size k | 0 (R0); 1, 2, 4, 8 (R2); 4 (R1) |
| Held-out participants | 40 |
| Train trials | 12 per training level per participant |
| Query trials | 8 per level per held-out participant, disjoint from context |
| Replicates | 6 per cell, **10 in the primary cell** |

**Primary cell: W3, N = 60, R2, k = 4.** W1 is the identifiability test. W2 shows whether a simple mechanistic model suffices when the model class is right.

CIs: 2,000 participant-level bootstrap resamples within replicate, plus replicate-level mean and SD. Holm correction across H3 secondary cells.

### 6.4 Proposed hypotheses and thresholds

| ID | Claim | Criterion (proposed; binding after approval) |
|---|---|---|
| P1 | Simulator valid | All §4 checks pass |
| P2 | Negative controls clean | R0 and R1 on W1, and V3s: correlation below 0.10 or CI includes 0 |
| H1 | Individual responses are recoverable | W1 and primary cell: V2 or V3 response correlation at least 0.60 at held-out levels, and response MAE at least 25% lower than a population-mean predictor, CI excluding 0 |
| H2 | Interventional context adds information | V2 at R2 reduces held-out-profile NLL vs V1 by at least 5%, CI excluding 0, same sign in at least 80% of replicates |
| H3 | Structured signature adds value | V3 vs V2: response MAE at least 10% lower **or** held-out NLL at least 5% lower, CI excluding 0. Within ±2% counts as equivalence, as in the pilot |
| H4 | Better than mechanistic baselines | V3 or V2 beats the better of G1 and G2 by at least 5% on held-out NLL or 10% on response MAE, on W3. W2 reported, not required |

Also report at every cell: crossing AUROC, AUPRC, Brier, ECE, and K1 vs V-model event NLL.

---

## 7. Decision table

| Outcome | Condition | Action |
|---|---|---|
| **Invalid** | P1 or P2 fails | Fix and rerun under a recorded deviation. No conclusions |
| **A: signature justified** | H1, H2, H3, H4 pass | Ask the approver about Phase 3. Candidate structure: physical dynamics `z_p`, behavioural state `z_b`, interaction-conditioned response `z_i`. JEPA only if latent prediction later beats direct supervised prediction |
| **A-minus: context, not signature** | H1, H2, H4 pass; H3 fails or is equivalent | Individual interventional context is useful, the structured signature is not. Report as a participant-conditioned predictor. Drop the signature claim |
| **B: learnability gap** | O2 clears H1 and H2, V2 and V3 do not | Hypothesis plausible, objective or data insufficient. Report required k and N. Add no architecture |
| **C: no value** | O2 fails H2 with room remaining to O4 | Abandon the response signature in this form. Keep action-conditioned prediction results |
| **D: mechanistic is enough** | H1 and H2 pass, H4 fails | A hierarchical GLM suffices in these worlds. No case for a complex architecture |

Passing any of these is a statement about the simulator. It does not establish the claim for real pedestrians.

---

## 8. PIE and JAAD: three missing checks

CPU only, using existing Gate 1 code and frozen splits. These do not touch the synthetic work.

1. **Split integrity.** Assert that no video and no pedestrian ID appears in more than one split. Overlapping windows inside a split are expected, and the bootstrap is already clustered by video.
2. **Baselines.** Constant-velocity ADE and FDE; at least one stronger temporal classifier for crossing.
3. **Calibration.** Fit temperature scaling on validation only, then report ECE and Brier on test, for the class-weighted PIE models and for JAAD.

Do not use PIE or JAAD to claim individual-level causal response recovery. They contain no controlled interventions or participant identifiers.

| Existing result | Use from now on |
|---|---|
| PIE crossing | Observational baseline |
| JAAD crossing | Cross-dataset robustness |
| Event-transition prediction | Evidence against the current event formulation, given proxy labels |
| Trajectory prediction | Benchmark against constant velocity |
| Synthetic M2 | Action-conditioning feasibility |
| Synthetic M3 | Weak negative evidence on event NLL (F2) |
| Synthetic M4 | Negative evidence for this form of the objective |

---

## 9. Order of work and deliverables

| Priority | Work | Gate to continue |
|---|---|---|
| 1 | Phase 0 freeze | Manifest written |
| 2 | §3.1 route audit | F1-F5 confirmed or corrected |
| 3 | §3.3 oracle ladder, §3.2 diagnostics | Report to approver |
| 4 | §4 simulator v2 and validation | P1 |
| 5 | §6 config, then **approval and freeze** | Approver |
| 6 | §6 runs | P2, then the decision table |
| 7 | §8 PIE and JAAD checks | Independent of the above |
| 8 | Event-state reassessment, JEPA | Conditional on outcome A and approval |
| 9 | Human intervention study | Only if justified, with ethics approval |

The plan's estimate of 3-5 days for the first four investigations is unvalidated. Measure runtime in the dry run and report it before the freeze.

Write to `ICE/v2/`: `PHASE1_DIAGNOSTICS.md`, `SIMULATOR_V2.md`, `RESULTS.md`, `DECISION.md`, `DEVIATIONS.md`, `config/`, `results/` (per-replicate tables), and code. Report every outcome in §6.4 with seed-level values and CIs, separate confirmatory from exploratory analyses, and do not make novelty or publication-readiness claims from simulator results.

# RF-JEPA pilot: results so far

*Status on 9 Nov 2026, 11:35 IST. The main pilot and the G1 re-test on the published-form baselines (§8) are complete.*

Source files are in this folder. The decision logic is in [`decision_pilot.md`](decision_pilot.md), and every departure from the plan is in [`deviations.md`](deviations.md).

---

## 1. Summary

**Decision under `pilot.md` §4: STOP**, because G1 failed.

| Gate | Question | Result | Key number | Required |
|---|---|---|---|---|
| **G1** | Do current models fail specifically on reactive entities? | **FAIL** | LeWM ratio 1.08, CF-JEPA ratio 1.41 | ≥ 1.5 for both, CI above 1 |
| **G2** | Does RF-JEPA beat the trivial fix (CF-JEPA+a)? | PASS | Reactive error 0.77× CF-JEPA+a | ≤ 0.80×, CI excluding 0; exo within +5% |
| **G3** | Does per-agent factorisation matter? | PASS | Reactive error 0.53× RF-shared (look-alike) | ≤ 0.85×, CI excluding 0 |
| **G4** | Is reactivity recoverable without labels? | **FAIL** | r_i AUROC 0.64, CI [0.61, 0.67] | ≥ 0.85, CI lower bound > 0.8, beats gradient baseline |
| **G5** | Does reactivity recovery track exploration? | **FAIL** | AUROC at σ = 0 is 0.17 *higher* than at σ = 0.3 | ≥ 0.10 lower at σ = 0, monotone |
| **G6** | No regression on PushT? | **FAIL** | Official LeWM reproduced at 88% vs 96% reference | Reproduction within ±5 points, then RF-JEPA ≥ LeWM − 5 |

Three caveats matter for reading this table:

1. **G1 was not tested on LeWM and CF-JEPA as published.** It used token-level adaptations of them (§5.1). A follow-up tried the published form, but those models never learned entity positions, so it stays unanswered (§8).
2. **The G2 and G3 passes are weaker than they look** (§5.2 and §5.3).
3. **G6's comparison is not valid under the plan**, because the reproduction check missed its tolerance (§5.6).

---

## 2. What was run

| Item | Value |
|---|---|
| Environment | ReactGrid, 64×64, agent + 6 entities (exo-walker, follower, avoider, yielder), κ = 0.8 for reactive entities |
| Data | 1,000 episodes × 200 steps per composition (σ = 0.3); 500 episodes for each extra σ |
| Split | 80/10/10 by episode |
| Counterfactual test | 300 held-out states × 8 intervened action sequences per composition, horizon 8, with exact ground truth |
| ReactGrid training runs | 60 of 60 completed, on 2× T4 in 9.35 h |
| Training length | 2,400 steps (batch 64) per token model; 6,000 steps per global-latent reference; lr 3e-4, weight decay 1e-3 |
| Seeds | 3 per model |
| Statistics | Episode-clustered bootstrap, 2,000 resamples |
| PushT | Official LeWM dataset, planner and success criterion; 4.10 h on 2× T4 |
| Config hash (ReactGrid, written before training) | `4181f203e305210dc65fecb343227a1536a8d8575512fea46e3751e7722fda3f` |

**Training time and size per model**

| Model | Mean training time | Parameters |
|---|---|---|
| RF-JEPA, Oracle, RF-exoOnly | 19.6–19.8 min | 8.59M |
| RF-shared | 19.5–19.6 min | 8.81M |
| CF-JEPA+a | 18.9 min | 6.92M |
| CF-JEPA | 18.4–18.5 min | 6.85M |
| LeWM (token) | 16.6–16.9 min | 7.82M |
| LeWM (global) | 12.6 min | 8.07M |
| CF-JEPA (global) | 12.6 min | 7.13M |

---

## 3. ReactGrid unit tests

All passed before any data was used for training.

| Test | Result |
|---|---|
| Counterfactual reset reproduces trajectories | Exact |
| Reactivity, I(move; action \| state), shuffle-corrected | Follower 0.296, avoider 0.554, exo-walker −0.005 (≈ 0) |
| Yielder P(cross) against the specified logistic | Max gap 0.4 points, correlation 0.9998 |

---

## 4. P0 sanity check

A ground-truth-state MLP with entity types, compared with a model that assumes every entity stays where it is. Error at h = 8, in pixels (yielders use energy distance).

| Model | Exo | Reactive | Follower | Avoider | Yielder |
|---|---|---|---|---|---|
| P0 GT-state MLP | 2.21 | 2.09 | 0.88 | 2.40 | 3.35 |
| Stay-put reference | 2.94 | 6.05 | 8.23 | 3.06 | 6.40 |

The task is learnable and the metric works. Reactive entities move far more than exo-walkers do (6.05 vs 2.94 for stay-put), yet they are not intrinsically harder to predict when entity types are known (2.09 vs 2.21).

---

## 5. Gate results in detail

### 5.1 G1: does the problem exist?

Counterfactual error on `mixed`, h = 8. Ratio = reactive error ÷ exo error.

| Model | Reactive | Exo | Follower | Avoider | Yielder | Ratio | 95% CI |
|---|---|---|---|---|---|---|---|
| **LeWM (token)** | 2.99 | 2.77 | 1.45 | 2.92 | 5.01 | **1.08** | 0.98–1.18 |
| **CF-JEPA (token)** | 4.33 | 3.07 | 3.38 | 3.27 | 6.54 | **1.41** | 1.31–1.52 |
| Oracle | 2.84 | 2.83 | 2.84 | 2.87 | 2.89 | 1.00 | 0.95–1.06 |
| RF-JEPA | 2.69 | 2.71 | 2.55 | 2.80 | 2.78 | 0.99 | 0.94–1.05 |
| RF-exoOnly | 2.71 | 2.62 | 2.75 | 2.80 | 2.68 | 1.03 | 0.98–1.09 |
| CF-JEPA+a | 3.48 | 2.99 | 1.65 | 3.09 | 6.29 | 1.16 | 1.03–1.30 |
| RF-shared | 5.65 | 3.89 | 6.19 | 3.82 | 6.93 | 1.45 | 1.38–1.54 |
| LeWM (global, reference) | 65.76 | 52.18 | 49.92 | 54.05 | 98.19 | 1.26 | 1.21–1.31 |
| CF-JEPA (global, reference) | 51.69 | 40.86 | 39.83 | 43.53 | 74.56 | 1.27 | 1.21–1.33 |

Other compositions (3 seeds):

| Model | all-exo: exo error | all-reactive: reactive error (follower / avoider / yielder) |
|---|---|---|
| LeWM (token) | 2.59 | 3.40 (1.53 / 3.08 / 5.62) |
| CF-JEPA (token) | 2.69 | 4.46 (3.36 / 3.49 / 6.47) |
| RF-JEPA | 2.70 | 2.50 (1.79 / 2.93 / 2.85) |

**Reading it**
- LeWM's ratio is not significantly above 1. CF-JEPA's is above 1 but falls short of 1.5.
- Token-level LeWM predicts followers very well (1.45 px) because every token receives the action. This is a direct result of giving the baselines entity tokens so that G2 would be a fair test.
- The published-form global references are unusable. Their true-latent linear probes sit at about 19 px (chance), so they never encoded position, and they were also evaluated with a small action-alignment bug, fixed since. Their 40–98 px errors say nothing about reactive entities.
- pilot.md's G1 follow-up check came out clean: reactive behaviours are strong, and the Oracle ratio is about 1. Read literally, that makes the idea dead.

### 5.2 G2: RF-JEPA vs CF-JEPA+a (`mixed`)

| Class | RF-JEPA | CF-JEPA+a | Ratio | CF-JEPA+a − RF-JEPA | 95% CI |
|---|---|---|---|---|---|
| **Reactive (combined)** | 2.69 | 3.48 | **0.77** | +0.79 | +0.51 to +1.09 |
| Exo | 2.71 | 2.99 | 0.91 | +0.28 | +0.21 to +0.34 |
| Follower | 2.55 | 1.65 | **1.54** | −0.89 | −0.98 to −0.80 |
| Avoider | 2.80 | 3.09 | 0.91 | +0.29 | +0.23 to +0.35 |
| Yielder | 2.78 | 6.29 | **0.44** | +3.51 | +2.83 to +4.24 |

**Reading it**
- The pass is real, but it comes entirely from yielders.
- Yielders use the energy distance over sampled rollouts, which penalises any deterministic model on a stochastic entity. So this mainly shows the value of *sampling* responses, rather than per-agent factorisation as such.
- RF-JEPA is significantly **worse** on followers (1.54×), where the deterministic baseline wins.
- Exogenous entities are not degraded, which is the second condition.

### 5.3 G3: RF-JEPA vs RF-shared (reactive error)

| Composition | RF-JEPA | RF-shared | Ratio | Difference | 95% CI |
|---|---|---|---|---|---|
| **Look-alike mixed** (gate) | 3.01 | 5.69 | **0.53** | 2.68 | 2.50 to 2.87 |
| Regular mixed | 2.69 | 5.65 | 0.48 | 2.96 | 2.73 to 3.20 |

**Reading it**
- The pilot expected a *smaller* gap on regular scenes, because appearance should help a shared latent. Here the gap is at least as large.
- That points to a capacity handicap in the proxy (six entities squeezed into one 192-d token) rather than a genuine identity effect, so RF-shared is probably a weak stand-in for Iso-Dream++.

### 5.4 G4: reactivity recovery (`mixed` test entities)

| Score | AUROC | 95% CI | Per seed |
|---|---|---|---|
| **r_i (JS divergence)** | **0.638** | 0.609–0.667 | 0.34, 0.77, 0.80 |
| γ_i (gate) | 0.601 | 0.569–0.633 | 0.45, 0.67, 0.68 |
| CF-JEPA+a gradient norm | 0.616 | — | 0.61, 0.59, 0.65 |

RF-JEPA vs gradient norm: +0.02, CI [−0.02, +0.06], not significant.

Spearman against true reactivity strength: r_i 0.12 (per seed −0.22, 0.28, 0.31); γ_i 0.09 (per seed −0.05, 0.20, 0.13).

**Reading it**
- This misses the 0.85 target, and the score is very unstable across seeds: one seed is well below chance.
- The two better seeds reach about 0.8, which suggests the score can work some of the time, but the pilot does not show it does so reliably.

### 5.5 G5: exploration sweep

| Training σ | r_i AUROC | 95% CI |
|---|---|---|
| 0.0 | 0.808 | 0.785–0.831 |
| 0.1 | 0.743 | 0.713–0.772 |
| 0.3 | 0.638 | 0.607–0.666 |
| 1.0 | 0.738 | 0.701–0.772 |

| Comparison | Difference | 95% CI |
|---|---|---|
| σ 0.1 − σ 0 | −0.065 | −0.089 to −0.038 |
| σ 0.3 − σ 0.1 | −0.105 | −0.134 to −0.079 |
| σ 1.0 − σ 0.3 | +0.100 | +0.072 to +0.127 |

σ 0.3 − σ 0 is −0.171, CI [−0.196, −0.148]. The hypothesis predicted at least +0.10.

**Leakage probe:** exogenous entities' latent actions predict the ego action at chance (R² −0.004, −0.003, −0.005). That part behaves as hoped.

**Reading it**
- Recovery is best with no exploration noise, the opposite of what identifiability predicts.
- The sweep is confounded. σ = 0.3 used 1,000 episodes and includes the bad seed from G4, while the other σ values used 500 episodes. So the shape of this curve should not be over-interpreted, but it does not support the identifiability story.

### 5.6 G6: PushT (LeWM protocol, 50 episodes)

| Model | Success | Per seed | Planning time per plan | Parameters |
|---|---|---|---|---|
| LeWM, official weights (224 px) | **88.0%** | one evaluation | 1.05 s | 18.0M |
| LeWM, trained here (112 px) | 36.0% | 34, 46, 28 | 0.97 s | 18.0M |
| RF-JEPA, trained here (112 px) | 36.0% | 18, 44, 46 | 1.03 s | 8.7M |

RF-JEPA − LeWM: 0.0 points, CI [−10.7, +10.0].

**T-block check**

| Seed | r_i agent | r_i T-block | Block error with code | Block error without code |
|---|---|---|---|---|
| 0 | 0.024 | 0.0003 | 0.021 | 0.207 |
| 1 | 0.019 | 0.0014 | 0.019 | 0.201 |
| 2 | 0.033 | 0.0063 | 0.016 | 0.105 |

**Reading it**
- The gate fails on the reproduction check: 88% vs a 96% reference, an 8-point gap against a 5-point tolerance. pilot.md says to fix the harness before comparing, so the RF-JEPA vs LeWM comparison is not valid under the plan.
- That reproduction miss is uncertain in two ways. One 50-episode draw has a standard error of about 4.6 points. And the 96% is the value CF-JEPA's paper quotes from the LeWM source; a search snippet described LeWM's own paper showing about 90 in a different comparison, which I have not checked against the paper.
- Both trained models are far below the official weights (−52 points), which is expected at this budget. Absolute numbers are not comparable with the paper, and non-inferiority at 5 points is unresolved given the CI.
- The T-block's r_i is low, as predicted. But removing its latent action raises its prediction error 6–10×, so its change is not explained by ψ(a) alone, which only partly meets the pilot's check.

---

## 6. Learning-check history

Run before the full pilot, one seed, 200 episodes, 1,500 steps. Kept here for context; these are not pilot results.

| Check | Value | Full pilot |
|---|---|---|
| LeWM ratio | 1.29 | 1.08 |
| RF-JEPA ÷ CF-JEPA+a, reactive | 0.89 | 0.77 |
| r_i AUROC | 0.70 | 0.64 |
| RF-JEPA follower error | 4.80 | 2.55 |
| CF-JEPA+a follower error | 1.81 | 1.65 |

The design was frozen after this check. Nothing was changed after seeing the full-pilot gates, apart from the bug fix in the follow-up below.

---

## 7. Implementation problems found and fixed

- **Simulator:** avoiders initially ignored the agent's action (MI 0); exo noise was too large for G1's denominator; replay was inexact due to float precision. All fixed before training.
- **Representation:** token models lost position information (error about 20 px). Each entity token now receives its mask location through a learned linear map, for every token model.
- **G6:** the official LeWM checkpoint did not load under Kaggle's newer `transformers`, which silently gave a random encoder. The version is now pinned and loading is strict.
- **Global references:** their action history was off by one step. Fixed for the follow-up.

---

## 8. G1 re-test on published-form baselines (finished)

**Result: G1 remains unanswered for the published forms of LeWM and CF-JEPA.** ([Kaggle kernel](https://www.kaggle.com/code/siddheshnadkarni/sukuna-g1-global), 1.06 h.)

- Global-latent LeWM and CF-JEPA were retrained for 30,000 steps (5× longer) on the same data.
- **Validity rule, fixed before the run:** a linear probe on true test latents must reach ≤ 6 px. The result was **18.8 px for both models** (chance level; the same as at 6,000 steps).
- Under the rule, seeds 1-2 were skipped and no G1 verdict is drawn for these models. The ratio numbers in `gate_g1_global.json` come from an invalid run and should not be used.
- The published-recipe models never learned to encode where entities are in this setup: a single 192-d global latent, 64×64 pixels, 7 small entities, and at most this training budget. Whether they would do so with far more training or at higher resolution is untested.

The STOP decision stands. Its G1 failure is established only for the token-level adaptations of LeWM and CF-JEPA.

---

## 9. Bottom line

- **The pre-registered result is STOP.**
- **What worked:** RF-JEPA predicts stochastic yielders much better than the deterministic baselines, degrades nothing on exogenous entities, and uses latent actions that show no ego leakage for exogenous entities.
- **What did not:** the unsupervised reactivity score is unreliable and did not track exploration, and RF-JEPA is worse than a simple action-conditioned baseline on deterministic followers.
- **What is unresolved:** whether published-form LeWM and CF-JEPA fail on reactive entities (the follow-up was invalid because they never encoded positions), and PushT non-inferiority.

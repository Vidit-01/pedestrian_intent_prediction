# Experiment plan: frozen confirmatory protocol

**Frozen before any model in this phase was trained.** The thresholds and verdict rule are in [`config/frozen_config.json`](config/frozen_config.json); its SHA-256 is recorded in [`config/frozen_config.sha256`](config/frozen_config.sha256). Definitions are in [`METRICS.md`](METRICS.md). Departures go in [`DEVIATIONS.md`](DEVIATIONS.md).

One disclosure: simulator parameters (yielder logistic, noise scale) and the validation thresholds below were set after inspecting **simulator ground truth only**. No model had been trained on ReactGrid-RS. Pilot results on the original ReactGrid were already known, as stated in the audit.

## Research question

Can a world model distinguish an entity that is unpredictable because it responds to another agent from one that is unpredictable because of its own randomness?

## Design

- **Environment:** ReactGrid-RS, look-alike rendering, so behaviour category cannot be read from appearance. Each of the 6 entities independently gets one of the 6 categories.
- **Training data:** `main` (1,000 episodes, σ = 0.3); exploration sets `cov_s0`, `cov_s03`, `cov_s1` (500 episodes each, σ = 0, 0.3, 1.0).
- **Models on `main`:** RF-JEPA, CF-JEPA+a, CF-JEPA, LeWM (token), RF-shared; 3 seeds each.
- **Models on exploration sets:** RF-JEPA, CF-JEPA+a; 3 seeds each.
- **Capacity control:** a ground-truth-state MLP with category labels (deterministic), 3 seeds. It is not a world model from pixels, and is used to separate representation limits from task difficulty.
- **Training recipe:** identical to the pilot's token models (2,400 steps, batch 64, lr 3e-4), so that results can be related to the pilot.
- **Evaluation:** 300 held-out `main` test states × 9 plans (logged + 8 intervened) × 16 CRN noise draws. All exploration models are evaluated on the same `main` test states.

## Precondition V: simulator validation (must pass, on `main`)

| Check | Requirement |
|---|---|
| R of E0, E1 | < 0.05 px |
| R of F0, F1 | ≥ 5 px |
| R of Y0, Y1 | ≥ 1 px (yielders are moderately responsive; this is a limitation) |
| U of E0, F0, Y0 | < 0.05 px |
| U of E1, F1, Y1 | ≥ 1.5 px |

If V fails, no confirmatory conclusion is drawn.

## Confirmatory tests (per model)

Conflation direction is stated in each case. A test is **significant** if the point estimate meets the threshold, the 95% episode-bootstrap CI excludes the null, its Holm-adjusted p < 0.05, and the sign holds in **all 3 seeds**.

| Test | Statistic | Null | Conflation if | Models |
|---|---|---|---|---|
| **T1** | I_U | 0 | I_U ≥ 0.25 | RF-JEPA, RF-shared only (others emit no uncertainty) |
| **T2** | I_R | 0 | I_R ≥ 0.25 | all five |
| **T3F, T3Y** | RR ratio (followers, yielders) | 1 | ratio ≤ 0.75 | all five |
| **T4R** | ΔAUC_R | 0 | ≥ 0.10 | all five |
| **T4U** | ΔAUC_U | 0 | ≥ 0.10 | RF-JEPA, RF-shared only |
| **T5** | e_R improvement from σ = 0 to σ = 1.0, with P change bounded | 0 | see below | RF-JEPA, CF-JEPA+a |

**T5 (exploration, matched episode counts).** Coverage is said to improve counterfactual identification specifically if e_R decreases by at least 10% (CI excludes 0, same sign in all seeds) while |change in P| ≤ 5%. Action distributions per σ are reported, because σ changes them by construction, so this test cannot fully separate coverage from action distribution.

## Verdict rule (from the frozen config)

- **SUPPORTED:** T2, T3 or T4 significant in the conflation direction in at least 3 of 5 model families, in models whose factual error is not worse than stay-put, with the GT-state control not showing the effect.
- **PARTIALLY SUPPORTED:** at least one model family shows a significant effect, but the conditions above aren't all met.
- **NOT SUPPORTED:** no confirmatory test significant in any family, and each CI excludes its threshold.
- **INCONCLUSIVE:** anything else, including CIs too wide to exclude the thresholds.

## Exploratory analyses (separate; no confirmatory claim)

- **A:** factual vs counterfactual: entity-level and per-run Spearman of P vs e_R; share of entities with P better than the median but e_R worse than the 75th percentile.
- **B:** R̂ and Û by category; regression of Û on R̃ and Ũ.
- **C:** RR and e_R by category, deterministic vs stochastic.
- **E:** failure-mode attribution using the evidence in §Failure analysis.
- **Pilot re-analysis:** R̂ and Û on the pilot's saved rollouts, with one CRN draw.
- **Downstream:** plan-selection regret (METRICS §8).
- **r_i, γ_i and action-gradient norm** by category.

## Failure analysis (decided in advance)

| Candidate explanation | Evidence used |
|---|---|
| Insufficient counterfactual coverage | T5; response error by category across σ |
| Stochasticity absorbed into uncertainty | T1, T4U; Û by category |
| Factual objective ignoring interventions | P vs e_R; factual-good, response-poor share |
| Representation or capacity | Token-model e_R against the GT-state control |
| Simulator noise or intervention control | Precondition V; CI widths |
| Metric artefact | Position-based e_R is not affected by the pilot's energy-distance choice; CRN-paired targets remove noise from the response |

A failure is attributed to conflation only if the competing explanations above do not explain it.

## Questions answered in `DECISION.md`

1. Do existing models systematically confuse responsiveness with stochasticity?
2. Is the confusion present across model families?
3. Does it persist after controlling for factual quality, capacity, coverage and simulator noise?
4. Can R and U be independently measured from interventions?
5. Does the confusion materially affect planning?
6. Is the effect large and consistent enough for a standalone paper?

## Power

With 3 seeds the seed-level CI is wide. If a statistic's sign is consistent but its seed-level CI spans a threshold, I'll estimate the seeds needed using n ≈ (2 · 1.96 · SD_seed / δ)², with δ the distance from the null to the threshold, and report it rather than run more seeds speculatively.

## Reproducibility

Everything runs from `diagnostic/build_notebook.py`, which embeds the scripts into one Kaggle notebook. Random seeds are fixed in the frozen config.

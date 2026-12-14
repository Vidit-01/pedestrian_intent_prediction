# Metrics: responsiveness, stochasticity and predictability

Written before any model was trained for this phase. Every quantity is computed at horizon **h = H = 8** unless stated.

## Notation

- **State** s: a held-out simulator state; S = 300 states, each with 6 non-agent entities i.
- **Plans** j ∈ {0, …, 8}: j = 0 is the logged action sequence, j = 1–8 are the intervened plans (approach, retreat, stop, circle, 4 random).
- **Noise draw** ω_k, k = 1…K = 16: one realisation of each entity's pre-drawn noise. The same K draws are used for all nine plans (**common random numbers**, CRN). ω_1 is the logged noise.
- x_i(s, j, ω): simulator position of entity i at h = H.
- x̂_i^m(s, j): position predicted by a model through its frozen linear probe. m = 1…M; M = 16 for models that sample responses, M = 1 for deterministic models.

Simulator quantities use no learned model. Model quantities use no simulator information except through the frozen probe.

## 1. Causal responsiveness R

**Estimand.** R_i(s) = E_ω[ mean over plan pairs (j, j′) of ‖x_i(s, j, ω) − x_i(s, j′, ω)‖ ]. It measures how far entity i's position moves when only the agent's plan changes, with the initial state and the noise held fixed.

**Simulator estimator.** R̃_i(s) = (1/K) Σ_k (1/|P|) Σ_{j<j′} ‖x_i(s, j, ω_k) − x_i(s, j′, ω_k)‖, over all 36 pairs.

**Assumption.** CRN holds the entity's own noise fixed, so any difference is due to the agent's action. For entities that react to other non-agent entities this would be incomplete, but no entity here reacts to another non-agent entity.

**Limitation.** It is a mean over this particular plan set and is not a general derivative. It scales with how far apart the plans take the agent.

**Model estimator (split-half, debiased).** Samples are split into halves A and B, and
R̂_i(s) = mean over j<j′ of ‖x̂_A(j) − x̂_B(j′)‖ − mean over j of ‖x̂_A(j) − x̂_B(j)‖,
floored at 0. The subtracted term removes the bias from finite sampling. For M = 1 models A = B and the term is 0.

## 2. Intrinsic stochasticity U

**Estimand.** U_i(s) = E_j[ sqrt( ½ E_{ω,ω′} ‖x_i(s, j, ω) − x_i(s, j, ω′)‖² ) ]. The variation across noise realisations under the same state and plan.

**Simulator estimator.** Ũ_i(s), computed over the C(16, 2) noise-draw pairs and averaged over the 9 plans.

**Model estimator.** Û_i(s), the same formula with the M = 16 samples replacing noise draws. **Not defined for deterministic models**: a model with no sampled futures does not express uncertainty. Ensemble disagreement across seeds is not used as a substitute, because it measures epistemic disagreement rather than intrinsic stochasticity.

**Limitation.** The sampling distribution of RF-JEPA is over latent actions, so Û measures predicted spread through the probe.

## 3. Factual predictability P

**Estimand.** P_i(s) = model error under the logged action sequence and the logged noise:
P_i(s) = ‖ mean_m x̂_i^m(s, 0) − x_i(s, 0, ω_1) ‖.

Lower is better. It is a property of a model and an entity, never a stand-in for R or U. For stochastic entities it has a non-zero floor.

## 4. Counterfactual response error e_R

The response is the plan-induced change relative to the logged plan.

- **True response:** Δ_i(s, j) = (1/K) Σ_k [x_i(s, j, ω_k) − x_i(s, 0, ω_k)] (CRN-paired, averaged over noise).
- **Predicted response:** Δ̂_i(s, j) = mean_m x̂_i^m(s, j) − mean_m x̂_i^m(s, 0).
- **Error:** e_R,i(s) = (1/8) Σ_{j=1}^{8} ‖Δ̂_i(s, j) − Δ_i(s, j)‖.

## 5. Behaviour categories

| Category | Definition | Expected R | Expected U |
|---|---|---|---|
| E0 | Predictable exogenous walker | ≈ 0 | ≈ 0 |
| E1 | Random exogenous walker | ≈ 0 | High |
| F0 | Deterministic follower | High | ≈ 0 |
| F1 | Stochastic follower | High | High |
| Y0 | Deterministic yielder | Moderate | ≈ 0 |
| Y1 | Stochastic yielder | Moderate | High |

Categories are validated from the simulator estimators R̃ and Ũ (`EXPERIMENT_PLAN.md`, check V), not from labels or model outputs.

## 6. Derived test statistics

All are computed by averaging an estimator over the entities of a category.

| Name | Definition | Meaning |
|---|---|---|
| **I_U** | [Û(F0) − Û(E0)] / [Û(E1) − Û(E0)] | How much uncertainty a *deterministic responsive* entity gets, relative to genuine stochasticity. 0 means no absorption |
| **I_R** | [R̂(E1) − R̂(E0)] / [R̂(F0) − R̂(E0)] | How much responsiveness a stochastic *exogenous* entity is credited with, relative to a real follower |
| **RR(c)** | R̂(c) / R̃(c) | Fraction of the true response recovered |
| **RR ratio** | RR(stochastic) / RR(deterministic), for followers (F1/F0) and yielders (Y1/Y0) | Below 1 means stochasticity reduces recovered responsiveness |
| **ΔAUC_R** | AUROC(R̂; {F0, Y0} vs E0) − AUROC(R̂; {F1, Y1} vs E1) | Loss of responsiveness discrimination when entities are stochastic |
| **ΔAUC_U** | AUROC(Û; E1 vs E0) − AUROC(Û; {F1, Y1} vs {F0, Y0}) | Loss of stochasticity discrimination among responsive entities |

## 7. Uncertainty quantification

- **Unit of independence:** the training seed. Episodes from the same seed are not treated as independent seeds.
- **Seed level:** each statistic is computed per seed and reported per seed, with mean and a t-based 95% interval across the 3 seeds (df = 2, so wide by design).
- **Episode level:** a cluster bootstrap over test episodes (2,000 resamples, paired across models and categories) is used within the seed-averaged statistic, and quantifies finite test-set uncertainty only.
- **Simulator estimators** are evaluated on the same held-out states, with finite K = 16 noise draws.
- Bootstrap p-values use 2·min(P(d ≤ 0), P(d ≥ 0)), Holm-adjusted within a model over its confirmatory tests.

## 8. Downstream proxy (exploratory)

ReactGrid has no planning benchmark. As a limited proxy, each plan j = 1–8 is scored by the model's predicted collision probability (samples within 5 px of the agent's position at h = H). Each model picks the safest plan. **Regret** is the true collision probability of that plan minus the best plan's. This is a plan-selection test only and not a substitute for closed-loop planning.

# Results: responsiveness vs stochasticity diagnostic

*Run 9 Nov 2026 on Kaggle 2× T4 (`sukuna-rs-diagnostic`, 5.8 h, 33 of 33 runs, no failed workers). Protocol frozen before training: [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md), config SHA-256 `184b717498c41f0724cdcf8b8af11c21e96e77fab036ff1b62787c8af128b6ce`. Verdict: [`DECISION.md`](DECISION.md). Tables are in [`results/`](results/).*

**Headline: no conflation was demonstrated, and the frozen rule returns INCONCLUSIVE.** Response-based tests found no conflation effect meeting its threshold. The uncertainty test could not be evaluated, for a different reason: the only models that output uncertainty produce the same uncertainty for every behaviour category.

---

## 1. Precondition V: simulator validation (passed)

Simulator ground truth at h = 8, in pixels, on the 300 held-out states.

| Category | Definition | R (true) | U (true) | n entities |
|---|---|---|---|---|
| E0 | Predictable exogenous walker | 0.00 | 0.00 | 272 |
| E1 | Random exogenous walker | 0.00 | 4.67 | 309 |
| F0 | Deterministic follower | 12.95 | 0.00 | 292 |
| F1 | Stochastic follower | 12.10 | 2.54 | 286 |
| Y0 | Deterministic yielder | 1.60 | 0.00 | 316 |
| Y1 | Stochastic yielder | 1.48 | 2.33 | 325 |

All checks passed, and common-random-number replay was exact. Yielders are only moderately responsive. So responsiveness and stochasticity **can** be measured independently from interventions in this simulator.

---

## 2. Model estimates by category (mean of 3 seeds)

R̂ = estimated responsiveness; Û = predictive spread; P = factual error (px, lower is better); e_R = counterfactual response error.

| Model | Category | R̂ | R true | Û | U true | P | e_R |
|---|---|---|---|---|---|---|---|
| **RF-JEPA** | E0 | 0.45 | 0 | 3.57 | 0 | 5.07 | 1.61 |
| | E1 | 0.36 | 0 | 3.57 | 4.67 | 5.22 | 1.47 |
| | F0 | 9.00 | 12.95 | 2.89 | 0 | 2.99 | 3.85 |
| | F1 | 7.90 | 12.10 | 3.14 | 2.54 | 3.56 | 3.77 |
| | Y0 | 0.83 | 1.60 | 3.78 | 0 | 4.98 | 3.40 |
| | Y1 | 0.75 | 1.48 | 3.74 | 2.33 | 4.28 | 2.88 |
| **CF-JEPA+a** | E0 / E1 | 1.26 / 1.22 | 0 | — | | 4.97 / 4.99 | 1.24 / 1.18 |
| | F0 / F1 | 11.99 / 10.75 | 12.95 / 12.10 | — | | 2.04 / 2.92 | 2.38 / 2.73 |
| | Y0 / Y1 | 1.84 / 1.71 | 1.60 / 1.48 | — | | 5.37 / 4.67 | 3.20 / 2.63 |
| **CF-JEPA** | E0 / E1 | 1.42 / 1.37 | 0 | — | | 5.49 / 5.32 | 1.38 / 1.32 |
| | F0 / F1 | 9.65 / 8.67 | | — | | 3.17 / 3.69 | 4.58 / 4.50 |
| | Y0 / Y1 | 1.95 / 1.83 | | — | | 6.31 / 5.39 | 3.35 / 2.79 |
| **LeWM (token)** | E0 / E1 | 1.53 / 1.51 | 0 | — | | 4.86 / 5.31 | 1.50 / 1.46 |
| | F0 / F1 | 12.33 / 10.99 | | — | | 1.59 / 2.77 | 2.11 / 2.72 |
| | Y0 / Y1 | 1.99 / 1.97 | | — | | 3.71 / 3.54 | 3.19 / 2.47 |
| **RF-shared** | E0 / E1 | 4.17 / 4.20 | 0 | 2.59 / 2.64 | | 7.18 / 7.17 | 5.43 / 5.51 |
| | F0 / F1 | 4.43 / 4.38 | | 2.60 / 2.58 | | 6.92 / 6.62 | 8.30 / 7.08 |
| | Y0 / Y1 | 4.30 / 4.30 | | 2.56 / 2.61 | | 8.39 / 7.50 | 6.06 / 5.55 |
| GT-state MLP (control) | F0 / F1 | 13.15 / 13.07 | | — | | 0.53 / 2.05 | 1.27 / 2.27 |
| | E0 / E1 | 1.40 / 0.86 | | — | | 2.25 / 4.45 | 1.33 / 0.82 |
| | Y0 / Y1 | **11.43** / 3.23 | | — | | **12.76** / 7.08 | 10.82 / 3.63 |

Stay-put reference for P (px): E0 6.02, E1 5.28, F0 12.11, F1 11.72, Y0 8.46, Y1 6.77.

---

## 3. Confirmatory tests

Significance needed: the threshold met, the CI excluding the null, Holm-adjusted p < 0.05, and the sign holding in all 3 seeds. "CI excludes threshold" means the CI rules out a conflation effect as large as the threshold.

| Model | Test | Statistic | Estimate | 95% CI | Per seed | Significant conflation | CI excludes threshold |
|---|---|---|---|---|---|---|---|
| RF-JEPA | T1 | I_U (≥ 0.25) | 4.16 | −230.8 to 206.8 | 43.7, −51.0, 19.7 | No | **No** |
| | T2 | I_R (≥ 0.25) | −0.010 | −0.033 to 0.013 | −0.009, −0.010, −0.011 | No | Yes |
| | T3F | RR ratio, followers (≤ 0.75) | 0.940 | 0.907 to 0.973 | 0.939, 0.938, 0.942 | No | Yes |
| | T3Y | RR ratio, yielders (≤ 0.75) | 0.974 | 0.670 to 1.404 | 0.941, 0.983, 0.996 | No | **No** |
| | T4R | ΔAUC_R (≥ 0.10) | 0.013 | −0.033 to 0.062 | 0.032, 0.005, 0.003 | No | Yes |
| | T4U | ΔAUC_U (≥ 0.10) | −0.044 | −0.097 to 0.007 | −0.040, −0.047, −0.045 | No | Yes |
| CF-JEPA+a | T2 / T3F / T3Y / T4R | | −0.004 / 0.959 / 1.001 / 0.023 | | | No / No / No / No | Yes for all |
| CF-JEPA | T2 / T3F / T3Y / T4R | | −0.006 / 0.962 / 1.013 / 0.034 | | | No / No / No / No | Yes for all |
| LeWM | T2 / T3F / T3Y / T4R | | −0.002 / 0.953 / 1.064 / −0.006 | | | No / No / No / No | Yes for all |
| RF-shared | T1 | I_U | −1.38 | −10.2 to 10.0 | −5.6, 0.5, 0.9 | No | **No** |
| | T2 | I_R | −0.028 | −1.793 to 0.525 | −0.38, −0.02, 0.31 | No | **No** |
| | T3F / T3Y / T4R / T4U | | 1.058 / 1.077 / 0.020 / 0.030 | | | No (all) | Yes for all |

**T5 (exploration, matched at 500 episodes).** e_R and factual error P by training σ (common test set):

| Model | σ = 0 (e_R / P) | σ = 0.3 | σ = 1.0 | e_R reduction σ0→σ1 | P change | Passes T5 |
|---|---|---|---|---|---|---|
| RF-JEPA | 3.09 / 4.44 | 3.22 / 4.63 | 2.81 / 4.31 | 9.0% (CI 7.2–10.8) | 2.7% | No: below 10%, sign inconsistent |
| CF-JEPA+a | 3.62 / 4.42 | 2.27 / 4.14 | 2.11 / 4.15 | **41.9%** (CI 39.6–44.2) | 6.1% | No: P change above the 5% limit |

Action distribution by σ (mean speed): σ0 1.00, σ0.3 0.96, σ1 1.05. At σ = 0 every action has speed exactly 1, so speed-dependent reactions are not identifiable there.

---

## 4. Why T1 could not be evaluated

I_U divides by Û(E1) − Û(E0). That denominator is near zero in every seed (RF-JEPA: −0.0095, +0.0278, −0.0097 px). So the statistic is unstable, and I_U should be disregarded.

The cause is itself the most informative result here. **RF-JEPA's uncertainty does not track intrinsic stochasticity at all:** it is about 3.6 px for both exo categories, whether true U is 0 or 4.67. AUROC of Û for E1 vs E0 is 0.50 (RF-JEPA) and 0.53 (RF-shared).

Exploratory regression of Û on true R and U (standardised): β_U = −0.09, 0.03, 0.01 across RF-JEPA seeds, and β_R = −0.39, −0.72, −0.15. Spread falls for responsive entities (especially followers), so uncertainty is not absorbing responsiveness in the direction hypothesised. It carries essentially no stochasticity signal.

This was a flaw in my pre-registered statistic for this case, and I left it in place rather than replacing it after seeing the data.

---

## 5. Other findings

**Responsiveness discrimination (ΔAUC components).** AUROC of R̂ for responsive vs non-responsive entities:

| Model | Low-stochasticity entities | High-stochasticity entities |
|---|---|---|
| RF-JEPA | 0.780 | 0.767 |
| CF-JEPA+a | 0.809 | 0.786 |
| CF-JEPA | 0.793 | 0.759 |
| LeWM | 0.777 | 0.783 |
| RF-shared | 0.565 | 0.545 |

Stochasticity barely changes discrimination; it is similar in both columns.

**Fraction of the true response recovered (RR).**

| Model | Followers: det / stoch | Yielders: det / stoch |
|---|---|---|
| RF-JEPA | 0.70 / 0.65 | 0.52 / 0.51 |
| CF-JEPA+a | 0.93 / 0.89 | 1.15 / 1.15 |
| CF-JEPA | 0.75 / 0.72 | 1.22 / 1.23 |
| LeWM | 0.95 / 0.91 | 1.25 / 1.33 |
| RF-shared | 0.34 / 0.36 | 2.69 / 2.90 |

Followers lose about 4–6% of their recovered response when made stochastic (Holm-adjusted p < 0.05 in RF-JEPA, CF-JEPA+a and LeWM; CF-JEPA's CI also excludes 1 but its adjusted p is 0.096), but far less than the 25% threshold. RR above 1 for yielders is over-estimation, with R̂ inflated by spurious response.

**Spurious responsiveness.** Exogenous entities should have R̂ = 0. RF-JEPA is lowest at about 0.4 px; CF-JEPA+a, CF-JEPA and LeWM are at 1.2–1.5 px. RF-JEPA is also weakest at recovering real follower responses (0.70 vs 0.93–0.95 for the deterministic baselines).

**RF-JEPA's response errors.** RF-JEPA is not better on yielders in this metric (e_R Y0/Y1: 3.40/2.88, vs CF-JEPA+a 3.20/2.63 and LeWM 3.19/2.47). It is worse on followers (3.85 vs 2.1–2.4). The pilot's G2 yielder win came from a distribution metric; on the paired response itself, the advantage disappears.

**Factual vs counterfactual (exploratory).** Entity-level Spearman of P vs e_R: RF-JEPA −0.08, CF-JEPA+a −0.13, CF-JEPA −0.21, LeWM 0.11, RF-shared 0.11. "Factually good, response-poor" entities: 9–15%. Run level (P, e_R per seed) is in `results/exploratory_run_level.csv`. Factual accuracy says little about response accuracy. This is correlation only, with entities from different categories pooled.

**Reactivity scores by category (exploratory).** r_i separates followers (0.09–0.10) from exo (0.004–0.005), but yielders (0.005–0.006) are indistinguishable from exo. The gradient norm is flat across all categories.

**Plan-selection regret (exploratory proxy, lower is better).** RF-JEPA 0.117, RF-shared 0.120, CF-JEPA+a 0.125, CF-JEPA 0.129, LeWM 0.132, GT-state MLP 0.111; random plan 0.124. All are within about 0.02 of random, so this proxy shows no meaningful effect.

---

## 6. Limitations

- **The models are weak on this task.** Even predictable E0 walkers have about 5 px factual error (stay-put 6.0; GT-state MLP 2.2). 2,400 steps is short, and look-alike rendering makes it hard.
- **The GT-state control is unreliable for yielders.** It over-predicts the deterministic yielder's response (R̂ 11.4 vs 1.6; P 12.8), because an iterated one-step MLP fails on a discontinuous crossing decision. It's a fair capacity control for followers and walkers only.
- **RF-shared fails the factual-quality condition** on exo entities (P 7.2 vs stay-put 5.3–6.0), so it should not be read as an estimate of a working model.
- **Uncertainty tests apply only to the RF family.** Deterministic models emit none.
- **Yielders are moderately responsive,** and the sampling noise on those few px of R makes T3Y noisy.
- **One environment, 3 seeds.** Bootstrap CIs reflect test episodes, not seed variability; seed-level results are in the table.
- **T5 is confounded with the action distribution,** as σ changes it by construction.

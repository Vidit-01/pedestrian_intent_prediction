# 04 · Evidence so far

Three sources:
1. **PIE R3/R4** (your runs; numbers copied unchanged from your handoff, not recomputed);
2. **a trained transformer** with known ground truth (run 2026-12-04);
3. **a synthetic random-network check** of the audit script (2026-12-03).
4. **Runs of 2026-12-04 (PREREG.md):** an independent rebuild of the toy experiment, and Stage 0 on PIE (§5). The §2 numbers are unchanged.

---

## 1. The trained-transformer experiment (the key new evidence)

### 1.1 Design

| Item | Choice |
|---|---|
| Model | 2-layer pre-LN transformer, d = 64, 4 heads, causal; trained from scratch, 3 seeds (1,500 Adam steps, batch 512) |
| Task | Sequence of 8 tokens. Position 2: a subject token, **singular or plural (z)**. Position 4: an adjective from **family A or B (w)**. Position 7: query. Target at the query: VERB_SG or VERB_PL, **set by z only**. w is irrelevant to the output (independent of z in training) |
| Steering site | Residual stream at the input to block 2, all 8 tokens ("all_tokens") or the query token only ("query_only") |
| Fields | **μ_z**: balanced set, z = 1 minus z = 0. **μ_w balanced**: z-stratified w-difference (the adjusted field). **μ_w confounded**: w-difference in a contrast set where w = z with probability 0.85. **random**: same norm as μ_z |
| Evaluators | **Native**: the model's own logit(VERB_PL) − logit(VERB_SG) at the query. **z-probe / w-probe**: linear probes trained afterwards on mean-pooled block-2 features (the CLIP-style "encoder + readout" setup) |
| Measured | Observational contrast Δ_P(F) in each construction set (no intervention); first-order effect (mean gradient · field); actual effect at α ∈ {0.25, 0.5, 1, 2}; ρ = first-order effect ÷ Δ_P(F) |

Accuracy: native 1.000 on all seeds; z-probe 0.997–0.999; w-probe 0.939–0.967. Both concepts are highly decodable, but **only z is used** by the model's output.

### 1.2 Results (means over 3 seeds, all tokens edited, unless stated)

**Theorem 1 (confound replay) holds almost exactly at first order.**

| Check | Result |
|---|---|
| Decomposition: e(μ_w confounded) vs 0.7·e(μ_z) + e(μ_w balanced) (0.7 = 0.85 − 0.15) | Native first order: predicted 3.585, observed **3.577**. Median relative error across seeds and evaluators **1.4%–3.4%** at first order; native at α = 1: ~16% |
| Confound sweep, P(w = z) from 0.5 to 1.0, 3 seeds (21 points) | Effect ratio w-vector / z-vector vs realised imbalance: **slope 1.000, intercept −0.004, max deviation 0.013** at first order. The actual edit at α = 1 bends into an S-shape (max deviation 0.17) |
| Adjustment | The z-stratified w-vector moves the native output by **−0.02** (observational contrast −0.03), against **10.85** for the confounded w-vector and **13.0** for μ_z (α = 1) |

**Probe-scored steering certifies decodability, not use (Corollary C1).**

| Evaluator | Balanced w-vector effect (α = 1), per seed | Evaluator's observational contrast, per seed |
|---|---|---|
| Model's own output | −0.017, −0.068, 0.001 | −0.016, −0.079, −0.010 |
| Post-hoc w-probe | **4.13, 4.81, 3.64** | 4.25, 4.83, 4.04 |

The model never uses w. A probe-scored steering experiment would still report a large, clean "w-steering" effect.

**Theorem 2 (absolute margin identity) holds only for shallow readouts.**

| Evaluator, field | Observational contrast | First-order effect | ρ, mean [min, max] | Actual effect α = 1 |
|---|---|---|---|---|
| w-probe, μ_w balanced | 4.14 | 4.01 | **0.965** [0.92, 1.00] | 3.98 |
| z-probe, μ_z | 18.68 | 10.82 | 0.58 [0.47, 0.71] | 13.37 |
| Native, μ_z | 24.05 | 5.15 | **0.21** [0.16, 0.29] | 13.05 |

**Label permutation (20 shuffles per seed):** permuted μ_z moves the native output by at most 0.114–0.197 (per seed), against 12.5–13.7 for the real μ_z. Beating this null says only that z separates the outputs.

**Mediation by site:** with only the query token edited, native ρ falls to 0.14 (from 0.21 with all tokens), because part of the z-contrast reaches the output through other positions. ρ_S is site-specific, as Theorem 2(a) says.

### 1.3 What this changes

- **Keep:** Theorem 1 (confound replay, adjustment fix) and Corollary C1 (probes move for unused concepts). Both held across seeds and evaluators.
- **Demote:** "predict steering from margins without intervening" works for shallow post-hoc probes (ρ ≈ 1) but not for a trained model's own output (ρ ≈ 0.2). ρ becomes a *measurement*, not an assumption.

**Figure:** `toy_steering_replays_contrast.png`. Panel a is the confound sweep; panel b is the unused concept steering the probe but not the model.

**Files:** `results/toy/steering_vs_margin.csv`, `confound_decomposition_check.csv`, `confound_sweep.csv`, `permutation_null.csv`, `accuracies.csv` (in the analysis workspace; the notebook can be exported on request).

**Limits:** a tiny model on a synthetic task, not a pretrained network; additivity of z and w holds by construction here (different token positions); real models may have interaction terms (Theory §7).

---

## 2. PIE (CLIP ViT-B/16, block 8): your R3/R4 results read through the theory

Numbers are from your handoff, unchanged.

| Result | Number | Reading under Theorems 1–2 / corollaries |
|---|---|---|
| Steering effect | +0.385 linear, +0.510 MLP | = α·ρ·Δ_P(readout)/‖μ‖. ρ is unknown until Stage 0 measures it; the toy says shallow readouts have ρ ≈ 0.6–1 |
| Gradient cosine | 0.112–0.139 (random 99th percentile 0.092) | Positive alignment is forced for any field whose readout contrast is positive. Small cosine = pattern vs filter (Haufe et al.), not "weak semantics" |
| Label permutation | 100th / 99.5th percentile | Corollary C2: says the readouts decode intention. Nothing more |
| A2 gradient-matched controls | original at the 12th percentile, Δ 0.385 vs control mean 0.406 | Corollary C4: degenerate if matched and scored on the same gradient; a weak cross-evaluator test if matched on train and scored on test (cos 0.833). **Check which gradient A2 used** |
| Nuisance projection | effect rises to 133% / 132%; gradient cos 0.123 → 0.161 | Theorem 1 in action: removing components with negative δ·e terms raises the effect. Expected, not evidence |
| Nuisance cosines | vertical position −0.62, box size +0.35, action −0.47 | Theorem 1 says each nuisance contributes δ_z · e(M_z). **Stage 0 S0.4 measures these shares directly** |
| JVP R² | 0.9994 / 0.9989 | First-order regime holds at your α, so Theorems 1–2 apply |
| Second-order residual of *v* | 1.5th percentile (linear) | The one effect outside first order. Worth isolating |
| Nonlinear dose (α\* = 2) | 49.5th / 89.5th percentile | No advantage beyond the linear regime |
| Cross-fitting | cos(v_A, v_B) = −0.14; p = 0.79 / 0.84; 22 / 29 pairs | Corollary C3: transfer is guaranteed in expectation for a well-estimated field, so this failure is estimation noise. The exploratory all-track estimators (aligned with the other fold in 80–92% of splits) are what C3 predicts |
| Readout disagreement across folds | gradient cos 0.33 (linear), 0.66 (MLP) | Evaluator non-uniqueness. Relevant to Proposition 3's power |

**Bottom line:** nothing in R3/R4 contradicts the theory, and most of it is *forced* by it. The open quantitative items are ρ on the PIE readouts and the confound shares δ_z · e(M_z) for action, box size and vertical position (Stage 0).

---

## 3. Synthetic random-network check of the audit script (2026-12-03)

| Check | Result |
|---|---|
| Proposition 2 (same-evaluator gradient-matched controls degenerate) | ‖r_anchor‖ = 2.6 × 10⁻¹⁵ |
| First-order regime | R² = 0.9986–0.9997 |
| Proposition 3 null calibration (200 random directions) | KS p = 0.54 / 0.20 / 0.50 |
| Proposition 3 power, true concept | 68th–99th percentile over 5 seeds (moderate) |
| ρ for random-network readouts | 0.95–0.99 |

---

## 4. Open evidence gaps (in order of importance)

1. **A pretrained model.** The theory is checked only on toy networks. The LLM experiment (plan E2) is the step that makes the paper general.
2. **ρ and the confound shares on PIE** (Stage 0). Cheap; uses cached features. *Measured 2026-12-04, see §5: ρ ≈ 0.23–0.24 for R3's L and M, but readout-dependent; confound share 12–18%, dominated by context; ego speed adds < 1%.*
3. **A re-analysis or replication of one 2026 failure report** (e.g. answer-letter swapping in multiple-choice CAA) with a quantitative prediction from Theorem 1.
4. **PSI 2.0**, for a second dataset.

---

## 5. Runs of 2026-12-04 (preregistered in `PREREG.md`)

### 5.1 Toy rebuild (`code/toy_confound_replay.py`, `runs/2026-12-04_toy/`)
The §1.1 experiment was rebuilt from its written description alone: new code, new vocabulary, 3 seeds.

| Check | Rebuild | Reference (§1) |
|---|---|---|
| Slope of the first-order effect ratio vs δ (21 points) | **1.0012** (intercept −0.011, max deviation 0.026) | 0.9995 |
| Actual edit at α = 1 | slope 1.10, max deviation 0.16 (S-shape) | max deviation 0.17 |
| Decomposition at p = 0.85, first order: median relative error | native 1.0%, w-probe 0.6%, z-probe 0.2% | 1.4–3.4% |
| Balanced μ_w: native vs w-probe | −0.06 vs 5.5–5.9 (90–97% of the probe's contrast) | −0.02 vs 3.6–4.8 |
| First-order ρ: native / z-probe / w-probe | 0.16–0.28 / 0.46–0.64 / 0.95–0.99 | 0.21 / 0.58 / 0.965 |

### 5.2 Stage 0 on PIE (`code/pie_stage0.py`, `runs/2026-12-04_stage0/`)
**Setup:**
- Readouts: R3's own L and M.
- Fields: built on train, 647 tracks.
- Gradients and margins: on val, 180 tracks across 9 videos. The test split was never touched.
- First-order analysis: uncapped and in fp32.
- The CLIP downstream (`layers[8:]` + `post_layernorm` + ROI mean) reproduces the cached features **bit-exactly** in fp16 with batch 4, aligned to the cache's batches.

| Item | Result |
|---|---|
| **S0.2:** predict R3's val steering effect of v from capped first order, without running the edit | L 0.4375 vs measured 0.4217 (**+3.7%**); M 0.5452 vs 0.5436 (**+0.3%**). Gate passed. A theory-only version (margin × ρ, no v-specific gradient) misses by +119% and +272% |
| **S0.1:** ρ of the class-mean intention field (val margin) | **L 0.240 [0.18, 0.37]; M 0.226 [0.17, 0.33]** |
| ρ under other definitions | Train margin: 0.12 / 0.09. Audit-script Rashomon readouts: 0.06–0.15, tracking the training fold. ρ is positive and stable within a readout, but not a constant across readouts or margin definitions |
| **S0.3:** box-size positive control (R3's area probe) | ρ = 0.34. Higher than for intention, but far from 1 |
| **S0.4:** Theorem 1 decomposition, binary confounds | Identity exact. The actual edit with the cap off matches the sum of parts to 0.3%. **Confound share: 18% (L) and 12% (M).** Almost all of it is context: δ_context = +0.51 (four-way intersections), term +0.08. Action (δ −0.03) and vertical position (δ +0.26, but its field barely moves the intention readouts) contribute about 0 |
| Adjusted (OLS) intention field | Still moves both readouts: **82% (L) and 88% (M)** of the raw effect. The stratified field gives 81% and 87% |
| Probe corollary on a real encoder | From raw to adjusted field: box probe −0.77 → −0.007; vertical probe +0.51 → −0.02; action probe −0.58 → −0.19; context probe +0.72 → +0.24 |
| Interaction fields | All four norms exceed 30% of ‖μ_c‖, but all are inside a within-stratum permutation null (p 0.31–0.82). The check is underpowered; the actual-edit additivity check is the informative one |
| **Ego speed as a 5th confound** (Stage 2b, `runs/2026-12-04_stage0b_speed/`; PIE OBD speed, mean over the observation window up to the image) | δ_speed = −0.04 (crossers' ego vehicle 0.4 km/h slower on train). Speed term **−0.4% (L), −0.7% (M)**. 5-confound share **17% (L), 9.5% (M)**; retention 0.83 / 0.91. Speed mostly takes over part of the box term (r = −0.48 with box size); context stays the largest term (+0.08). Full-window, anchor-frame and continuous variants agree |
| Cap convention in S0.2 | R3's val effects were measured **with** the 10% cap (`continue_from_block8`, `cap_ratio = 0.10`). The prediction used the same per-token capped displacement, min(m, 0.1‖h_t‖), along the unit v |

**Status:** the S0.2 gate passed. The preregistered ρ-stability criterion (Rashomon IQR/median < 0.5) failed (observed 0.64), so work stopped before E2. See `runs/2026-12-04_stage0/STAGE0_REPORT.md`. **The user then ruled (2026-12-04) that this is a confirmed prediction failure, not a blocker**, matching the toy's native ρ ≈ 0.21. The retained claim is "gradient first-order effects predict steering; Theorem 1 decomposes them".

**What this changes:**
- First-order gradient effects predict PIE steering to within 4%, and Theorem 1's confound decomposition holds through the real network.
- Margin-based prediction with a single ρ does not hold, because ρ varies with the readout.
- The PIE confound story is **context imbalance, not vertical position or action**. The R3 nuisance cosines in §2 (vertical −0.62, etc.) describe geometry, and they do not translate into effect shares on the intention readouts.
- **Both preregistered priors for the largest term were wrong.** The user predicted vertical position, from the cos −0.62 geometry; I predicted action. Ego speed, the user's driver-reaction hypothesis, is also negligible (< 1%). The PIE paragraph reads: "12–18% of the first-order intention-steering effect is replayed context imbalance (four-way intersections, δ = 0.51); the adjusted field keeps 82–91%."

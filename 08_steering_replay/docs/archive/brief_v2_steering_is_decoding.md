# Steering Is Decoding in Disguise
## A first-order account of how activation steering is evaluated, tested on CLIP pedestrian-intention steering

**Version 2, 2026-12-03.** This replaces v1's "readout-gradient audit" framing.
**What changed:** the literature check showed that "steering effects ride on the readout gradient" is already published (Gao et al. 2026; Venkatesh & Kurapath 2026). Working through the theory gave a more basic statement that, as far as I could find, is not published. A synthetic check (§6) supports it.
**PIE numbers:** §4 is carried over unchanged from v1. Nothing was recomputed.
**Code:** `rashomon_steering_audit.py` (day-1 check; validated on synthetic data, §6).

---

## Contents
0. [The idea in one page](#0-the-idea-in-one-page)
1. [Main claim](#1-main-claim)
2. [Theory: three propositions](#2-theory-three-propositions)
3. [Papers around us](#3-papers-around-us)
4. [PIE results, with numbers (from v1, unchanged)](#4-our-pie-results-with-numbers-from-v1-unchanged)
5. [PIE results reinterpreted](#5-pie-results-reinterpreted)
6. [Synthetic validation of the theory](#6-synthetic-validation-of-the-theory)
7. [Planned experiments](#7-planned-experiments)
8. [Risks, kill criteria, open items](#8-risks-kill-criteria-open-items)

---

# 0. The idea in one page

The usual recipe for a steering claim is:
1. Build a direction from labels: the class-mean difference *μ* (CAA, "diff-in-means"), or a matched-pair version of it.
2. Add *αμ̂* to activations.
3. Show that an evaluator *F* (a probe, a classifier, a judge score) moves the right way.
4. Back it up with a permutation test, a held-out readout, or random-direction controls.

**The identity (Proposition 1).** To first order, the effect of step 2 on *any* differentiable evaluator *F* is

  **mean steering effect ≈ (α / ‖μ‖) · [E(F | y=1) − E(F | y=0)]**

that is, the evaluator's own **decoding margin**, rescaled. In plain terms, steering along the class mean moves any readout by exactly as much as that readout already separates the classes. **Mean-difference steering on a readout measures decodability a second time.** The only new information is the ratio

  **ρ(F) = ⟨ḡ_F, μ⟩ / margin(F)**,

which is 1 when *F* is linear along the class-separation axis. Its deviation from 1 is the nonlinear part.

**Why this is fundamental.** Each standard check in step 4 reduces to a decoding check (Corollaries 1–3):
- the permutation test asks whether the readout decodes the label;
- cross-fitting to an independently trained readout asks whether that readout decodes it too;
- gradient-matched controls scored on the anchor readout are degenerate (they tie by construction);
- a held-out readout passes whenever it is accurate.

So none of these can separate "the representation causally carries the concept" from "the concept is linearly decodable here." That holds for CLIP intention steering, and for any setting where steering is scored by a model-external evaluator.

**Your PIE results are an empirical instance of exactly this.** The pattern that looked confusing (permutation passes at the 100th percentile, gradient-matched controls tie, nuisance removal raises the effect, cross-fitting fails) is what the identity predicts for a mean-difference direction estimated from 22–29 pairs.

**What remains testable beyond decoding (§2.4):**
- ρ ≠ 1 (nonlinear transport);
- per-example targeting, which the identity does not fix;
- dose-response beyond the linear regime;
- the cross-readout test (Proposition 3), which is exact but has only moderate power;
- directions that are **not** fitted from the evaluated labels.

---

# 1. Main claim

## 1.1 Thesis

> **When a steering direction is a (matched) class-mean difference and its success is scored by a differentiable evaluator, the first-order steering effect equals that evaluator's decoding margin rescaled by α/‖μ‖. Steering "success" is therefore a re-measurement of decodability. The standard validation checks (label permutation, held-out or cross-fitted readouts, gradient-matched random controls) test decodability, not causal use. In CLIP ViT-B/16 pedestrian-intention steering on PIE, every observed result follows this account. We give an intervention-free predictor of steering effects (ρ), name the evidence that goes beyond decoding, and test it on PIE and PSI 2.0.**

## 1.2 Contributions

| # | Contribution | Type | Status |
|---|---|---|---|
| T1 | **Decodability identity**: first-order mean-difference steering effect = evaluator margin × α/‖μ‖; ρ measures the deviation | Theory (elementary) + measurement | Proved for affine evaluators; ρ = 0.95–0.99 in synthetic (§6) |
| T2 | **Corollaries**: permutation, cross-fit and held-out-readout checks reduce to decoding checks; same-evaluator gradient-matched controls are degenerate | Theory | Proved (§2) |
| T3 | **Cross-readout test** with an exact first-order Beta null (no sampling of controls needed), valid when evaluators come from disjoint data | Method | Null calibrated in synthetic (KS p = 0.20–0.54); moderate power |
| E1 | **PIE reinterpretation**: all R3/R4 outcomes predicted by T1–T2 (§5) | Empirical | Mapping done; quantitative check of ρ on PIE is day-1 work |
| E2 | **Intervention-free prediction**: the PIE effect of 0.385 should be predictable from the readout margin and ‖μ_pairs‖ without running any edit | Empirical | **Planned (day 1)** |
| E3 | **External replication** on PSI 2.0, using multi-annotator readouts as natural evaluator sets | Empirical | Planned |
| E4 | **Generality check**: one LLM setting (probe-scored CAA) to show the identity is not CLIP-specific | Empirical | Planned (cheap) |

## 1.3 What we do NOT claim

- That steering is useless, or that CLIP lacks intention information. The identity says steering with mean differences inherits decodability, and PIE decodability exists (AUROC 0.78–0.88).
- That the identity is deep mathematics. It is first-order linear algebra. The contribution is identifying it as the hidden common factor in standard steering evaluations, measuring ρ, and showing which checks escape it.
- That it applies to directions not fitted from the evaluated labels (e.g., SAE features, text-derived directions), or to non-differentiable behavioural endpoints. Those are outside scope, or are the escape route (§2.4).
- That the cross-readout test (T3) detects "semantics". It detects label-level sensitivity beyond the anchor readout, which can include shortcuts shared by all readouts.

## 1.4 Novelty position (after three literature passes; not exhaustive)

| Known | By whom |
|---|---|
| Steering directions are non-identifiable (Jacobian null space) | Venkatesh & Kurapath 2026 |
| Steering effects concentrate in a low-rank output-sensitive subspace | Gao et al. 2026 |
| Same-construction null controls leak alignment | Luo et al. (SteerCheck) 2026 |
| Random-vector controls vary a lot between draws | Mashayekhi et al. 2026 |
| Decodable ≠ causal; probe directions mainly move the probe | Tiwari et al. 2026; Canby et al. 2025; several 2026 LLM papers |
| Mean of differences is the optimal steering vector (for moving negatives to positives) | Im & Li 2025 |
| Pattern vs filter: class-mean direction ≠ classifier weight | Haufe et al. 2014 (neuroimaging) |
| **Not found:** the evaluator-margin identity stated as a critique of steering *evaluation*; the reduction of permutation, cross-fit and held-out-readout checks to decoding; ρ as an intervention-free predictor; an exact Beta null for cross-readout gradient-matched tests | — |

**Honest risk:** because the identity is elementary, a reviewer may say it is folklore. The defence is that published steering evaluations keep relying on exactly the checks it makes uninformative. A short audit of recent steering papers that score with probes would make that concrete (§7, E4b).

## 1.5 Working titles

- *Steering Is Decoding in Disguise: A First-Order Account of Mean-Difference Steering Evaluations* (preferred)
- *What Steering Checks Actually Check: Decodability, Readout Geometry, and a Case Study in CLIP Pedestrian Intention*

---

# 2. Theory: three propositions

**Setup.** *h ∈ ℝ^{T×d}* are residual tokens at the intervention site. *S* is the set of edited tokens. An edit adds the same *v ∈ ℝ^d* to every token in *S*. The evaluator *F: ℝ^{T×d} → ℝ* is the downstream blocks plus a readout (linear, MLP, zero-shot score, …). Per-example gradient: *g(x) = Σ_{t∈S} ∇_{h_t}F(h(x))*. Mean gradient: *ḡ = E_x g(x)*. First-order mean effect: *E[F(h+αv) − F(h)] = α ḡᵀv + O(α²)*. Your R4.0 (R² = 0.9994 / 0.9989) shows this regime holds on PIE.

## 2.1 Proposition 1: decodability identity

Let *m(x) = |S|⁻¹ Σ_{t∈S} h_t(x)* and *μ = E[m | y=1] − E[m | y=0]*. Define margin(F) = *E[F | y=1] − E[F | y=0]*.

**(a) Per-token form, exact for affine F.** If the edit adds the per-token class-mean difference *M_t = E[h_t|1] − E[h_t|0]* to every token, and *F* is affine in *h*, then *F(h + αM) − F(h) = α · margin(F)* exactly, for every example.
*Proof:* *F(h) = Σ_t a_tᵀh_t + b*, so *F(h+αM) − F(h) = α Σ_t a_tᵀM_t = α(E[F|1] − E[F|0])*. ∎

**(b) Shared-vector form (your setup).** With one vector *μ* added to every token in *S*, *ḡᵀμ = margin(F)* holds for affine *F* when (i) tokens outside *S* carry no class difference and (ii) either the class difference is the same across tokens in *S*, or *F* weights the tokens in *S* equally (e.g., mean pooling). Otherwise, the deviation is a token-heterogeneity term.

**(c) Nonlinear F.** Define *ρ(F) = ḡᵀμ / margin(F)*. Then ρ = 1 + (terms from the curvature of *F* along the class-separation path and from token heterogeneity). **ρ is measurable without running any intervention**: it needs the mean gradient, the class means and the evaluator's scores.

**Consequence.** For a unit direction *μ̂*, the mean steering effect is *α · ρ · margin(F) / ‖μ‖*. A "large steering effect" therefore means "an accurate evaluator, a small ‖μ‖, and ρ ≈ 1." None of these involves the evaluator using the direction causally in any sense beyond decoding.

## 2.2 Corollaries for standard checks

**C1. Label permutation.** Under permuted labels, *μ_π = O(n^{-1/2})* and margin_π(F) ≈ 0, so the steering effect of *μ̂_π* is ≈ 0 for any evaluator. "The original beats the permutation null" ⇔ "the evaluator decodes the true labels." *(PIE A3: 100th / 99.5th percentile = the readouts work.)*

**C2. Held-out or cross-fitted readouts.** For an independent evaluator *F′* that is accurate, the effect of the true *μ̂* is ≈ ρ′·margin(F′)/‖μ‖ > 0. Transfer is therefore **guaranteed in expectation** for a well-estimated mean-difference direction. Failure means *μ̂* was poorly estimated (estimator noise), not that semantics are missing; success means only that *F′* decodes too. *(PIE R4.2: 22 and 29 pairs, split-half cosine ≈ chance; all-track class means aligned with the other fold in 80–92% of splits. Exactly as predicted.)*

**C3. Matched pairs.** Pairing on covariates *X* (action, box, position) estimates the conditional mean difference, giving effect ≈ *E_X[margin(F | X)]/‖μ_X‖*: the **within-stratum decoding margin**. Still decoding.

## 2.3 Proposition 2: degeneracy of same-evaluator gradient-matched controls

Controls *u = (vᵀĝ)ĝ + w*, with *w* uniform on the sphere in *ĝ^⊥* and ‖w‖ = ‖v_⊥‖. **If ĝ is the mean gradient of the same evaluator used for scoring, then *ḡᵀu = ḡᵀv* exactly for every draw**, so the mean-effect control distribution collapses onto the original to first order. Its percentile is set only by O(α²) terms and noise. *(Per-example statistics such as SMD keep some first-order spread, from g(x) − ḡ.)*

*Corollary for PIE A2:* if A2 matched on the **training-set** gradient and scored on the **test** set (cos 0.833 between them), it was not fully degenerate. It was a weak cross-evaluator test (Proposition 3 with *k* = the test gradient), and the 12th percentile means *v_⊥* is slightly anti-aligned with the test-minus-train gradient. **Confirm from the logs which gradient A2 matched on** (open item).

## 2.4 Proposition 3: cross-readout gradient-matched test, with an exact null

Match the controls on anchor *a* (and optionally nuisance directions *N*): *Q* = orthonormal basis of span{ḡ_a, N}, *n = d − rank Q*, *v_⊥ = (I − QQᵀ)v*, *u = QQᵀv + w*, with *w* uniform on the sphere of radius ‖v_⊥‖ in *Q^⊥*. Score with evaluator *k*. Then

  *ḡ_kᵀu − ḡ_kᵀv = ⟨r_k, w⟩ − ⟨r_k, v_⊥⟩,  r_k = (I − QQᵀ)ḡ_k*

and, because *w/‖w‖* is uniform on *S^{n−1}*,

  **percentile of v among controls = F_Beta((1 + cos(r_k, v_⊥))/2; (n−1)/2, (n−1)/2)** exactly, to first order.

- *k = a* gives *r_a = 0*: degenerate (this is Proposition 2).
- *k* trained on **disjoint** data: a valid test of "v carries sensitivity that independent readouts share beyond what anchor *a*'s gradient explains." No control sampling is needed. The empirical check is built into the script.
- **Power** ∝ ‖r_k‖, i.e. it needs evaluators to disagree. Under a toy model ḡ_k = a_k c + ε_k with independent idiosyncrasies, *⟨r_k, c_⊥⟩ ∝ a_k σ_a² / (a_a² + σ_a²) > 0*: the true concept passes **only to the extent that the anchor is idiosyncratic**. Expect moderate power. In synthetic data the true concept landed at the 68th–99th percentile across 5 seeds (§6).
- **Caveat:** a shortcut that all good readouts share (e.g., vertical position) also passes. Use the nuisance-matched variant and report both.

## 2.5 What escapes the identity (the real tests of "semantic" steering)

1. **ρ ≠ 1.** The nonlinear part of the effect is not decoding. Your R4.0 residual for *v* (linear: −0.015, at the **1.5th percentile** of A2 controls) is exactly this quantity. It is the one place on PIE where *v* is atypical, and it is worth a dedicated analysis.
2. **Per-example targeting.** The identity fixes the *mean* effect. Whether the edit moves the examples it should (e.g., not-crossing → crossing near the decision boundary) more than gradient-matched controls do is not fixed by it.
3. **Beyond the linear regime.** R4.1 at α\* = 2 (49.5th / 89.5th percentile) showed no advantage there.
4. **Directions not fitted from the evaluated labels.** For example, a direction from another dataset (frozen PIE → PSI), another annotator (PSI), or CLIP's text tower. Then margin(F) does not mechanically control the effect.
5. **The cross-readout test (Proposition 3)**, with nuisance matching.

---

# 3. Papers around us

Records were checked against arXiv / ACL Anthology on 2026-12-03 unless marked otherwise. Full texts were read only where noted.

## 3.1 Closest: steering attribution

| Paper | What it shows | Overlap with us | Our difference |
|---|---|---|---|
| **Gao, Peng, Wakamiya, Aramaki 2026** (arXiv:2608.22985). Methods section read | Gradient-of-logit-difference SVD subspace: 15.4% of the direction's energy keeps 96.3% of the effect; first-order Jacobian check, r = .83–.96; gradient baseline beats CAA. LLMs only (Qwen2.5, Llama-3.1, Mistral, Gemma-2) | **Highest.** Takes "effects live in the output-sensitive subspace" | We explain *why* any mean-difference direction scores well on any accurate evaluator (identity), and that standard checks are decoding checks |
| **Venkatesh & Kurapath 2026** (arXiv:2602.06801, v4) | Steering vectors are non-identifiable; Jacobian null space; orthogonal perturbations are nearly as effective | High (concept) | Their non-identifiability is about the *direction*. Ours is about what the *evaluation* measures |
| **Luo, Liang, Xuan 2026, SteerCheck** (arXiv:2608.24335) | Preregistered audit; sign-randomised nulls leak alignment (ρ = .94; 25.3% of draws with cos > 0.5); Qwen gate fails | High (audit design) | Explains A3's leaky null (95th-percentile cos 0.65); our controls condition on the evaluator gradient |
| **Mashayekhi, Hosseini, Amiramjadi 2026** (BlackboxNLP) | One random control hides large variation (9 of 20 fresh draws beat the steering arm in GPT-2-XL ActAdd) | Medium | Proposition 3 replaces control sampling with an exact first-order null |
| **Tiwari et al. 2026** (arXiv:2609.18080) | Probe-aligned vs gradient-sensitive SAE features overlap ~12% (ρ = .10); probe-only features mainly move the probe | Medium-high | Our identity is the first-order reason "probe directions move probes" |
| **Canby et al. 2025** (IJCNLP-AACL; arXiv:2408.15510) | Completeness and selectivity measured with validation probes; trade-off | Medium | Corollary C2: a validation probe on a mean-difference direction is a decodability check. Their framework needs non-mean-difference directions, or ρ |
| **Im & Li 2025** (arXiv:2502.02716) | Theorem: mean of differences is the optimal steering vector; it beats PCA and classifier directions empirically | Medium | Their optimality result and our identity are two sides of the same linear algebra. We use it to critique evaluation, not to choose a method |

## 3.2 Decodability vs steering (adjacent, 2026 LLM work)

- *Read-Best Is Not Steer-Best* (Wang et al., arXiv:2609.22135): in omni-modal models (text, audio, image), the probe-best layer is not the steer-best layer. Random controls show an ~26× causal gap. **The only multimodal steering paper found.** It has no gradient-matched controls and no evaluator-margin analysis.
- *Steerability without decodability* (function vectors, arXiv:2604.02608): steering succeeds where the logit lens cannot decode. This is the **opposite** dissociation, and evidence that ρ-type deviations exist.
- *Decodable but not corrected* (arXiv:2605.05715): probe weights and contrastive vectors classify equally well with cosine 0.23–0.54. Supports the evaluator non-uniqueness point.
- *Heading-specific tool-use steering* (arXiv:2607.05790): the most decodable direction (probe AUROC 1.0) is the weakest steering control. Consistent with filter ≠ pattern.

## 3.3 CLIP / vision interpretability

- Joseph et al. 2025, *Steering CLIP's vision transformer with sparse autoencoders* (arXiv:2504.08729): steerability metrics for SAE features. No gradient-matched or decoding-identity analysis.
- Concept-vector and TextSpan audits of CLIP (e.g., arXiv:2603.11793), and circuit discovery in ViTs (arXiv:2604.14477). None audit steering *evaluations*.

## 3.4 Task side (pedestrian intention)

- ClipCross (Uziel & Bialer, WACV 2025), PedVLM (Munir et al., OJITS 2025), PedestrianQA (Mishra et al., ICRA 2026), concept-bottleneck + IG (Novo, Sci. Rep. 2026). All are predictive or interpretability-by-design; none do intervention audits. *Records come from the Consensus report and are not individually re-verified.*

---
# 4. Our PIE results, with numbers (from v1, unchanged)

> Copied unchanged from v1. Cross-references inside this section ("§4.4", "E0", "E5") point to v1's plan, which is replaced by §7 here. The interpretation in §5 supersedes the "Reading" lines below where they conflict.

## 3.1 Setup

| Item | Value |
|---|---|
| Dataset | PIE: >6 h onboard video, 30 FPS, ~1,842 pedestrians, 293,437 annotated frames |
| Model | CLIP ViT-B/16 |
| Intervention site | Block 8, pedestrian-ROI tokens |
| Intervention | Additive, `h' = h + αv` |
| Direction *v* | Matched-pair difference between intention classes |
| Readouts | Linear (logistic) and MLP (hidden 256, α_L2 = 0.1, chosen on validation AUROC) |
| Effect | `Δs = f(h+αv) − f(h)`, in logits (and probabilities) |

**Readout quality:**

| Readout | Val AUROC | Test AUROC |
|---|---:|---:|
| MLP | 0.846 | 0.878 |
| Linear | 0.852 | 0.778 |

Note the linear readout's val→test drop (0.852 → 0.778). The conclusions agree across both readouts, but this is worth one line in the paper.

## 3.2 Why the direction first looked promising

1. Positive Δlogit: **+0.385** (linear) and **+0.510** (MLP).
2. Label-dependent: at the **100th** and **99.5th** percentile against 200 label permutations.
3. Removing nuisance components *raised* the effect to **133%** (linear) and **132%** (MLP).

Each of these turns out to be compatible with "aligned with the readout gradient, nothing more."

## 3.3 R3: geometry of the direction

### A1: alignment with the readout gradient

| Quantity | Value |
|---|---:|
| cos(v, train linear-readout gradient) | 0.123 |
| cos(v, val linear-readout gradient) | 0.139 |
| cos(v, MLP-readout gradient) | 0.112 |
| cos(train grad, val grad) | 0.833 |
| cos(train grad, MLP grad) | 0.716 |
| E\|cos\| for a random direction | 0.029 |
| 99th percentile of random \|cos\| | 0.092 |
| Median per-example cos(v, gᵢ), test | 0.089 |
| Median per-example cos(v, gᵢ), train | 0.095 |

Equal-norm comparison:

| Readout | Effect of *v* | Effect of the gradient direction | Ratio |
|---|---:|---:|---:|
| Linear | 0.385 | 3.262 | 0.118 |
| MLP | 0.510 | 4.765 | 0.107 |

**Reading:** *v* is aligned with ∇f well above chance (0.12–0.14 against a random 99th percentile of 0.092), and gets about 11–12% of the gradient direction's effect. This sets up the alternative explanation; on its own it does not refute semantic content.

### A2: gradient-component-matched controls (N = 200). **The key experiment.**

Construction: `v = (vᵀĝ)ĝ + v⊥`. Keep `(vᵀĝ)ĝ` and replace `v⊥` with a random orthogonal direction of the same norm.

| Metric | Original | Controls | Percentile of original |
|---|---:|---:|---:|
| Linear Δlogit | 0.385 | mean 0.406, 95% interval [0.377, 0.438] | **12th** |
| Δprob | 0.0411 | mean 0.0420 | 31.5th |

Collateral effects (lower is more selective):

| Collateral | Original | Control mean |
|---|---:|---:|
| Action | 0.080 | 0.098 |
| Context | 0.072 | 0.105 |
| Box size | 0.067 | 0.073 |
| Vertical position | 0.081 | 0.104 |

Cross-action transfer:

| Transfer | Original | Control mean | Percentile |
|---|---:|---:|---:|
| Standing → walking (linear) | 0.359 | 0.385 | 10.5th |
| Walking → standing (linear) | −0.078 | −0.061 | 17.5th |

**Reading:** replacing *v*'s orthogonal part with noise does **not** reduce the readout effect; the controls slightly *beat* the original. Collateral effects of the original are somewhat lower, which is weak and post hoc, and not a specificity claim.

### A3: label permutation (N = 200, shuffled within action strata)

| Quantity | Value |
|---|---:|
| Mean cos(original, permuted directions) | 0.14 |
| 95th percentile cos | **0.65** |

| Metric | Original | Permutation null | Percentile |
|---|---:|---:|---:|
| Linear Δlogit | 0.385 | mean 0.017, 95th percentile 0.180 | **100th** |
| MLP Δlogit | 0.510 | mean 0.074, 95th percentile 0.369 | **99.5th** |

Standing → walking transfer was above the permutation null; the reverse direction was not.

**Reading:** *v* depends on the labels. But the readout was **trained on the same labels**, so label dependence is exactly what produces gradient alignment. This experiment cannot separate "semantic" from "aligned with a label-trained readout." The 0.65 upper-tail cosine also shows the permutation null leaks alignment with *v* (cf. SteerCheck).

### A4: nuisance decomposition

| Nuisance direction | cos with *v* |
|---|---:|
| Walking–standing action | −0.47 |
| Box size | +0.35 |
| Vertical position | −0.62 |
| Context | −0.01 |
| R2 action direction | −0.43 |

Gram–Schmidt coefficients: action −0.469, box size +0.186, vertical position −0.421, context −0.021, **residual norm 0.753**.

| Readout | Original *v* | *v*_res (projected, rescaled) | Kept |
|---|---:|---:|---:|
| Linear | 0.385 | 0.514 | 133% |
| MLP | 0.510 | 0.673 | 132% |

| Direction | Linear gradient cos |
|---|---:|
| *v* | 0.123 |
| *v*_res | **0.161** |

Single-component directions: action-only 0.129; context-only 0.328; box-only and vertical-only negative.

**Reading:** the nuisance parts *oppose* the readout gradient, so removing them raises the effect **and** the gradient alignment. That is fully consistent with "projection makes *v* more readout-aligned" and gives no support for a purer intention signal. Also note that *v* is strongly (−0.62) tied to vertical position, which is a geometric/distance cue.

### A5: walking/standing asymmetry

| Baseline | Walking | Standing |
|---|---:|---:|
| Mean logit | 2.05 | 2.13 |
| Mean prob | 0.816 | 0.822 |
| Share with p > 0.95 | 27% | 28% |

| Direction | On walking | On standing |
|---|---:|---:|
| Standing-derived | +0.359 | +0.382 |
| Walking-derived | −0.053 | −0.078 |
| Pooled | +0.373 | +0.392 |

The walking direction rests on **16 pairs** with a different caliper. cos(walking, standing) = **−0.73**; gradient cos ≈ −0.02 (walking) against +0.12 (standing). Matched random controls reproduce the reversal.

**Reading:** estimator instability and small samples, not a population difference. Baselines are matched, so floor or ceiling effects are ruled out.

## 3.4 R4: frozen-protocol tests

**Protocol:** test set already seen in R3; α and rank chosen on validation; one test run per experiment; cluster bootstrap over (set_id, video_id) with **12 test / 11 validation clusters**; FP32 with TF32 off; per-example JVP = Σ token-gradient · actual (capped) displacement, checked against tiny-α finite differences (≈ 0.1% agreement); Holm correction across H4.1–H4.5 per readout.

### R4.0: exact first-order JVP accounting (417 directions)

| Fit | Linear | MLP |
|---|---:|---:|
| R² | **0.9994** | **0.9989** |
| Slope | 0.986 | 1.006 |
| Intercept | 0.006 | 0.017 |
| RMSE | 0.007 | 0.014 |

Original direction:

| | Linear | MLP |
|---|---:|---:|
| Actual Δlogit | 0.385 | 0.510 |
| JVP prediction | 0.400 | 0.507 |
| Residual (actual − JVP) | −0.015 | +0.003 |
| Median \|r\|/\|Δ\| | 0.044 | 0.065 |
| Residual percentile vs A2 controls | **1.5th** | 11th |
| Residual percentile vs A3 permutations | **0.5th** | 5th |

**Reading:** about 96% or more of the small-edit effect is first-order readout sensitivity. That Taylor expansion holds is not the finding. The finding is that *nothing beyond it* is left to attribute to semantics. **Nuance to keep:** the original's linear-readout residual is *unusually negative* (1.5th percentile of A2). So "the original is a typical member of its gradient-matched class" is **false** for the linear readout's second-order term. Report this; do not smooth it over.

### R4.1: nonlinear dose-response

α grid {0.25, 0.5, 1, 2, 4, 8, 16}, cap ON and OFF. The cap binds on **97%** of tokens already at α = 0.25, so cap-ON is nearly dose-independent. Validation chose **α\* = 2** (where the median |residual|/|Δ| of gradient controls under the MLP first passes 0.20). At α = 2 with the cap OFF, post-edit token norms are **about 2.2×** the originals.

| α = 2, cap OFF | Original | A2 95th percentile | Percentile of original |
|---|---:|---:|---:|
| Linear Δlogit | 3.56 | 6.82 | **49.5th** |
| MLP Δlogit | 7.02 | 8.16 | **89.5th** |

H4.2 (fewer than 5% of controls weakly dominate the original): formally passes, with **0/200** dominating. A post-hoc calibration found the same rule holds for **73% (MLP) and 76% (linear) of the controls themselves**, so it is **non-diagnostic**.

Collateral percentiles of the original: 4th, 7th, 8th, 5.5th. Low, but **exploratory and post hoc**.

**Reading:** large edits produce large readout shifts, but not shifts distinctive relative to gradient-matched controls.

### R4.2: cross-fitted direction and readout

| | Fold A | Fold B |
|---|---:|---:|
| Matched pairs | 22 | 29 |
| Tracks | 296 | 351 |
| Videos | 11 | 12 |

| Agreement metric | Value |
|---|---:|
| SMD fold A (linear / MLP) | −0.15 / −0.16 |
| SMD fold B (linear / MLP) | +0.02 / −0.03 |
| cos(v_A, v_B) | **−0.14** |
| cos(v, v_A) / cos(v, v_B) | 0.20 / 0.75 |
| cos(fold gradients), linear / MLP | 0.33 / 0.66 |

None of the 12 components passed the 95th percentile of the within-action permutation null. Combined p = **0.79** (linear) and **0.84** (MLP). Fold A moved the independent readout the *wrong* way.

Exploratory estimator analysis (train/val only, **not confirmatory**):

| Estimator | Split-half cos | Aligns with other-fold readout above null | n for cos ≈ 0.8 |
|---|---:|---:|---:|
| Matched pair (~25 pairs/half) | ≈ chance | — | ≥ 400 pairs/half |
| All-track (logistic weights, class means) | ≈ 0.3 | 80–92% of splits | ≈ 3,000 tracks/half |

**Reading:** the matched-pair estimator does not reproduce at PIE's size. All-track estimators carry weak but reproducible signal, **which is why we cannot claim CLIP lacks intention information.** Note that the fold-gradient cosine is itself low (0.33 linear), meaning the *readouts* also disagree across folds. Part of the transfer failure is readout instability, not only direction instability.

### R4.3: gradient-subspace null (k = 32, chosen on validation)

| Coverage | Value |
|---|---:|
| Gradient mass captured by Q_k | 75.5% (target 80% **not reached**) |
| ‖P_Q v‖² / ‖v‖² | 6.4% |
| ‖P_Q v_res‖² / ‖v_res‖² | 7.6% |

| Test | Linear | MLP |
|---|---:|---:|
| Original vs subspace null at α\* | 93.5th | 93.5th |
| *v*_res vs rank-1 null (H4.5) | 64th | 94th |

**Reading:** close to the bar, but under it. H4.5 needed both readouts to pass, and neither did.

### R4 verdict

| Hypothesis | Result | Interpretation |
|---|---|---|
| H4.1 nonlinear vs A2 | ❌ both readouts | Not distinguishable |
| H4.2 dominance | ✅ formally, but non-diagnostic | 73–76% of controls also pass |
| H4.3 cross-fit transfer | ❌ | Not established |
| H4.4 gradient subspace | ❌ | 93.5th < 95th |
| H4.5 residual direction | ❌ | Not both readouts |

Revival rule `(H4.1_M ∨ H4.4_M) ∧ H4.3`: **not met.**

**Final PIE statement, as written for the paper:**
> In this PIE-based CLIP ViT-B/16 block-8 setting, observed activation-intervention effects on frozen intention readouts are largely accounted for by readout-gradient sensitivity. Gradient-matched, nonlinear, cross-fitted and gradient-subspace controls do not establish an intention-specific effect for the original matched-pair direction.

## 3.5 Key numbers at a glance

| Finding | Number |
|---|---|
| Gradient cos of *v* | 0.112–0.139 (random 99th percentile 0.092) |
| Effect / equal-norm gradient effect | 0.118 (linear), 0.107 (MLP) |
| Original vs gradient-matched mean | 0.385 vs 0.406 → **12th percentile** |
| JVP R² | 0.9994 / 0.9989 |
| Nonlinear percentile at α\* = 2 | 49.5th / 89.5th |
| Cross-fit cos(v_A, v_B) | −0.14 |
| Cross-fit combined p | 0.79 / 0.84 |
| Gradient-subspace percentile | 93.5th / 93.5th |
| Label-permutation percentile | 100th / 99.5th (circular, see A3) |

## 3.6 Weaknesses a reviewer will find in the PIE results

1. **No positive control.** Every direction tested failed. We have not shown the battery can *pass* a direction that really is specific. This is the single largest gap (fixed by E0 in §4).
2. **The readout is the only endpoint.** "Semantic" is never measured independently of a label-trained readout. A readout-free endpoint is needed (E5).
3. **Controls are matched to the aggregate gradient, not per example.** Per-example median cos (0.089) is lower than aggregate cos (0.123). For nonlinear readouts, aggregate matching may not equalise per-example first-order effects. Report per-example-matched controls, or show that it does not matter.
4. **Small cluster count.** 12 test clusters for the bootstrap means CIs are wide and percentiles near the bar (93.5th) are within noise.
5. **The test set was seen in R3.** R4 is frozen-protocol, not untouched.
6. **The cap behaves badly.** It binds on 97% of tokens at α = 0.25. The cap-ON arm is effectively one dose and should be reported as such, or dropped from the main text.
7. **Linear readout's val→test AUROC drop** (0.852 → 0.778) suggests a distribution shift between splits.

---


---

# 5. PIE results reinterpreted

| PIE result | Number | What the identity / propositions say |
|---|---|---|
| *v* moves the readouts | +0.385 linear, +0.510 MLP | = α·ρ·margin/‖μ_pairs‖. **Testable now:** compute margin and ‖μ_pairs‖ and predict these numbers without any intervention (E2) |
| Gradient alignment above chance | cos 0.112–0.139 vs random 99th percentile 0.092 | Expected: ḡᵀμ = margin > 0 forces positive alignment for any accurate readout |
| Equal-norm ratio to the gradient direction | 0.118 / 0.107 | = cos(v, ḡ). The gradient direction is the *filter*; *v* is a *pattern*. Their ratio is a pattern/filter angle, not a semantics score |
| A2 tie with gradient-matched controls | 12th percentile | Proposition 2 (degenerate) if matched and scored on the same gradient; otherwise a weak Proposition 3 test (train vs test gradient, cos 0.833). **Check the logs** |
| Label permutation passes | 100th / 99.5th percentile | Corollary C1: equivalent to "the readout decodes the labels" |
| Nuisance removal raises the effect | 133% / 132%; gradient cos 0.123 → 0.161 | Removes pattern components with negative projection onto the filter. Whether the gain carries to other readouts depends on whether the nuisance directions oppose *their* gradients too (testable with the Rashomon set). *Correction to the earlier chat claim that "the gain won't hold": that is a test, not a prediction* |
| JVP R² | 0.9994 / 0.9989 | Precondition for Propositions 1–3 |
| *v*'s second-order residual is atypical | 1.5th percentile (linear) | **The one non-decoding signal on PIE** (escape route 1). Worth isolating |
| Nonlinear dose-response | 49.5th / 89.5th percentile at α\* = 2 | Escape route 3 tested; no advantage |
| Cross-fit fails | cos(v_A, v_B) = −0.14; p = 0.79 / 0.84 | Corollary C2: transfer is guaranteed for a well-estimated mean difference, so failure = estimator noise at 22–29 pairs. The all-track exploratory result (80–92% aligned) is what C2 predicts when the estimate is better |
| Readouts disagree across folds | grad cos 0.33 (linear), 0.66 (MLP) | Gives Proposition 3 its power. Also shows "the intention readout" is not one object |
| Linear vs MLP verdicts differ | 49.5th vs 89.5th percentile | A verdict flip across the evaluator set |
| *v* ↔ vertical position | cos −0.62 | The pattern is entangled with geometry. Run the nuisance-matched Proposition 3 test |

**Bottom line for PIE:** nothing contradicts the identity, and most results are forced by it. The open quantitative test is whether ρ ≈ 1 on the PIE readouts (day 1). **If ρ ≈ 1, the PIE steering effect is fully accounted for by decoding**, which is a much stronger and cleaner statement than "explained by gradient alignment."

---

# 6. Synthetic validation of the theory

`rashomon_steering_audit.py --synthetic`: d = 64, T = 17, 3,000 tracks in 60 videos, a 2-layer random transformer as the downstream stack, linear and MLP readouts on pooled features. A concept *c* and a label-correlated shortcut *s* are planted in block-L space.

| Check | Result | Verdict |
|---|---|---|
| Proposition 2 (same-evaluator degeneracy) | ‖r_anchor‖ = 2.6 × 10⁻¹⁵ for every direction | ✅ Exact |
| First-order regime (α = 5% of median token norm) | R² of measured vs first-order control effects = 0.9986 – 0.9997 | ✅ |
| Proposition 3 null calibration (200 random directions) | KS p = 0.54 (seed 0), 0.20 (seed 3), 0.50 (seed 5); tail rates 2–6.5% at nominal 5% | ✅ Calibrated |
| Analytic vs empirical percentile (100 sampled controls) | 72.5 vs 65.0 (class mean); 53.8 vs 42.0 (random) | ⚠️ Roughly agrees; empirical runs a bit low. Second-order terms plus finite-control noise (SE ≈ 5 points). Watch this on CLIP |
| Proposition 1 identity (all Rashomon readouts) | ρ median 0.967 [0.948, 0.972] (seed 0); 0.972 [0.957, 0.990] (seed 3) | ✅ **Steering along the class mean ≈ decoding** |
| Proposition 3 power, true concept *c* vs disjoint readouts, 5 seeds | 68, 99, 91, 96, 97th percentile | ⚠️ Moderate power, as Proposition 3 predicts |
| Same, shortcut *s* | 87, 45, 91, 39, 40 | Mixed. When *s* is declared a nuisance, the test is correctly undefined |
| Same, class-mean direction from fold A / fold B | 88–96 / 77–100 | Mostly passes |

**Takeaway:** Propositions 1 and 2 are robust. Proposition 3 is valid but not a strong detector. This is why the paper is led by the identity, not by the Rashomon test.

---

# 7. Planned experiments

## 7.1 Day 1 (PIE, CPU or one T4 session, test split stays sealed)

Run `rashomon_steering_audit.py` on the cached PIE block-8 tokens with `--eval-split val`.

**Preconditions (do these first, or the numbers are meaningless):**
1. Confirm the `--start-layer` index that corresponds to your "block 8" (the input to which layer receives the edit).
2. Confirm `--pool` matches what the R3/R4 readouts were trained on, and that `D(h8_cached)` reproduces the cached readout features to ~1e-4. The HF CLIP path is untested here because no weights were available offline.
3. Confirm `--edit-tokens` matches the ROI-token set used in R3/R4.

**Outputs and what each decides:**

| Output | Decides |
|---|---|
| **ρ per readout** | ρ ≈ 1 (say 0.8–1.2) → the PIE steering effect *is* decoding: the paper's headline. ρ far from 1 → the downstream blocks are strongly nonlinear along the class axis, so the escape routes matter more |
| **Predict 0.385 / 0.510** (add the original *v* via `--directions`, using its own α) | If predicted ≈ observed, the intervention-free predictor works on real data |
| Rashomon geometry (pairwise gradient cos, effective rank) | KILL FLAG for Proposition 3 if the median cos is > 0.9 within same-data readouts |
| Proposition 3 for classmean_A/B, the original *v*, *v*_A, *v*_B, *v*_res, with and without nuisance | Is there label-level sensitivity beyond the anchor? Is it a shortcut (gone after nuisance matching)? |
| Null calibration (200 random directions) | Validates the Beta null on CLIP geometry |
| `--empirical 100` | Checks analytic vs empirical percentiles on real CLIP (the synthetic gap was ~10 points) |
| Positive control: rerun with `--label-col box_big` (binarised box height) | Box size is known to be encoded. Expect ρ ≈ 1 and strong Proposition 3 results. If the box-size control fails Proposition 3, report Proposition 3 as low-power |

## 7.2 Core experiments for the paper

| ID | Experiment | Why | Cost |
|---|---|---|---|
| **E1** | ρ and intervention-free prediction across *all* PIE directions (the 417 from R4.0) and both readouts | Main quantitative evidence for the identity on a real VLM | CPU, cached |
| **E2** | ρ across layers (blocks 4–11) and evaluators (linear, MLP, CLIP zero-shot score with intention prompts) | Where does steering stop being decoding? A zero-shot evaluator tests whether the identity holds for evaluators *not trained on the labels* (it should, since the identity covers any F) | 1–3 T4 h |
| **E3** | Escape route 2, **per-example targeting**: for the original *v*, is Δ larger for boundary examples of the source class than for gradient-matched controls with the same mean effect? | The first test on PIE that the identity does not determine | CPU |
| **E4a** | **LLM generality**: CAA in a small LLM (e.g., sentiment or refusal in a ~1–2B model), scored by a held-out probe and by the model's own logits; measure ρ | Shows the identity is not CLIP-specific. Makes the paper general | 2–4 T4 h |
| **E4b** | **Literature audit**: classify ~20–30 recent steering papers by whether their evidence is mean-difference + probe/permutation/held-out readout (decoding-equivalent) | Answers the "folklore" objection with data | Reading only |
| **E5** | Proposition 3 with nuisance matching on PIE and PSI | Secondary method contribution | CPU |
| **E6** | PSI 2.0: the identity on a second dataset. **Multi-annotator evaluators:** train readouts per annotator. A direction fitted from annotator A's labels scored by annotator B's readout is a *non-self-fitted* evaluator (escape route 4) | Main external replication, plus the most interesting PSI-specific test | 8–20 T4 h (extraction dominates) |
| **E7** | Frozen PIE direction → PSI readouts | Escape route 4 across datasets | Small |

## 7.3 PSI 2.0 logistics (from v1, still valid)

The trainval set is 204 videos. The 40-video test set is **not released**, so build a video-level held-out split from trainval, hash it, and seal it. Labels are `cross` / `not_cross` / `not_sure` per annotator. Primary mapping: majority over definite votes, excluding `not_sure`. Sensitivity analyses: not_sure → not_cross, soft labels, unanimous-only. The TASI data agreement must be signed by you. Preregister before extraction.

---

# 8. Risks, kill criteria, open items

## 8.1 Risks

1. **"It's folklore."** The math is elementary. Defence: E4b (how often published evidence is decoding-equivalent) and the fact that nobody uses ρ. If E4b finds that most recent papers already use non-decoding evidence, the paper shrinks to a workshop note.
2. **ρ far from 1 on CLIP.** Then the identity is only approximate in the setting that matters. That is still publishable: "how much of steering is decoding" becomes a measured fraction, and the nonlinear remainder becomes the interesting object.
3. **Proposition 3 is low-power.** It is already demoted to secondary.
4. **Token heterogeneity** (Proposition 1b) can bias ρ under shared-vector edits. Report the per-token form (1a) alongside.
5. **The HF CLIP path in the script is untested** (no weights offline). Validate that D reproduces your cached features before trusting any number.

## 8.2 Kill criteria

- ρ is unstable across readouts *and* the prediction of 0.385 fails badly (error > 50%) → the identity doesn't describe CLIP steering. Fall back to the v1 audit framing (workshop).
- E4b shows the field already avoids decoding-equivalent evidence → narrow to a CLIP case study.
- Box-size positive control fails Proposition 3 → drop Proposition 3 from the main text.

## 8.3 Open items from the logs

1. Which gradient A2 matched on (train/val/test; linear/MLP). This decides whether A2 was degenerate (Prop 2) or weakly informative (Prop 3).
2. The α and norm convention for the 0.385 number, needed to predict it from the margin.
3. The "block 8" layer index convention, the ROI-token set, and the pooling used for the readouts.
4. Labels for R4.1's "collateral metric 1–4".
5. Whether the 75.5% gradient-mass shortfall in R4.3 was a preregistered deviation.

## 8.4 Sources

- Gao et al. 2026: https://arxiv.org/abs/2608.22985
- Venkatesh & Kurapath 2026: https://arxiv.org/abs/2602.06801
- SteerCheck 2026: https://arxiv.org/abs/2608.24335
- Mashayekhi et al. 2026: https://aclanthology.org/2026.blackboxnlp-1.73/
- Tiwari et al. 2026: https://arxiv.org/abs/2609.18080
- Canby et al. 2025: https://arxiv.org/abs/2408.15510
- Im & Li 2025: https://arxiv.org/abs/2502.02716
- Read-Best Is Not Steer-Best 2026: https://arxiv.org/abs/2609.22135
- Steerability without decodability (FV) 2026: https://arxiv.org/abs/2604.02608
- Decodable but not corrected 2026: https://arxiv.org/abs/2605.05715
- Heading-specific tool-use steering 2026: https://arxiv.org/abs/2607.05790
- Joseph et al. 2025 (CLIP SAE steering): https://arxiv.org/abs/2504.08729
- PSI 2.0: https://huggingface.co/datasets/ise-ice-lab/PSI2.0
- PIE: https://data.nvision2.eecs.yorku.ca/PIE_dataset/

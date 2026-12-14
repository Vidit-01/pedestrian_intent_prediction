# Readout Sensitivity Is Not Semantic Steering
## Research brief: auditing activation steering in CLIP for pedestrian crossing intention

**Status as of 2026-12-03.** The PIE audit (R3 and R4) is complete, and its semantic-steering hypotheses were not supported. The project has been reframed as a methodological audit, and external validation on PSI 2.0 is the next step.
**Source of numbers:** every PIE number below is copied unchanged from the R3/R4 handoff. None have been recomputed. Any number that disagrees with a raw log should be flagged, not edited.
**Literature status:** four arXiv records were checked against arXiv on 2026-12-03 (§2). Three task and probing papers have not yet been checked against their full text and are marked as such.

---

## Contents

1. [Our main claim: what the paper is](#1-our-main-claim--what-the-paper-is)
2. [Papers around us](#2-papers-around-us)
3. [Our PIE results, with numbers](#3-our-pie-results-with-numbers)
4. [Planned next experiments](#4-planned-next-experiments)
5. [Appendix: notation, protocol constants, open discrepancies](#5-appendix)

---

# 1. Our main claim: what the paper is

## 1.1 One-sentence thesis

> **A change in a downstream readout caused by an activation edit shows that the edit influences the readout. It does not, by itself, show that the edit manipulates the intended semantic property. In a CLIP ViT-B/16 pedestrian-intention setting, a label-derived steering direction that looks successful on raw metrics turns out to be accounted for by the readout's gradient geometry once controls match that geometry.**

## 1.2 The paper idea, stated exactly

**Type of paper:** an empirical methodology paper (an audit), not a method paper and not a better-classifier paper.

**Object of study:** additive activation edits `h' = h + αv` at block 8 of CLIP ViT-B/16, applied to pedestrian ROI tokens. Effects are read out through frozen downstream crossing-intention readouts (linear and MLP).

**Question:**
> When an activation intervention in a VLM changes a downstream pedestrian-intention prediction, is it manipulating intention-specific information, or is it mainly using the geometry and sensitivity of the downstream readout?

**Core distinction the paper formalises:**

| Concept | Definition | What establishes it |
|---|---|---|
| **Readout effectiveness** | `Δs = f(h+αv) − f(h)` is large | Raw Δlogit, Δprob |
| **Semantic intervention specificity** | The effect comes from *v* carrying the intended property, beyond what any direction with the same readout sensitivity would do | Beating **sensitivity-matched** controls, transferring to **independent** readouts, holding under **external** data |

**Mechanism behind the confound:** for a differentiable readout, `Δs ≈ ∇f(h)ᵀ αv`. Any *v* with a non-trivial component along ∇f moves the readout, whatever else *v* contains. A direction built from intention labels will usually have such a component, because the readout was trained on the same labels. So "the label-derived direction moves the intention readout" is close to a tautology unless the controls hold the gradient component fixed.

## 1.3 Claims the paper makes (scoped)

| # | Claim | Evidence | Status |
|---|---|---|---|
| **C1** | In the tested setting, small-edit steering effects are almost entirely predicted by the exact per-example first-order JVP of the readout | R4.0: R² = 0.9994 (linear), 0.9989 (MLP) across 417 directions | Established on PIE |
| **C2** | The label-derived direction does no better than random directions that keep its readout-gradient component | A2: original is at the 12th percentile of 200 gradient-matched controls | Established on PIE |
| **C3** | Moving into the nonlinear regime does not reveal a distinctive effect | R4.1 at α* = 2: 49.5th (linear) and 89.5th (MLP) percentile, both below the 95th required | Established on PIE |
| **C4** | The matched-pair direction does not reproduce across independent folds or transfer to independently trained readouts | R4.2: cos(v_A, v_B) = −0.14; combined p = 0.79 / 0.84 | Established on PIE, but **underpowered** (22 / 29 pairs) |
| **C5** | Standard positive-looking evidence (label-permutation significance, an effect that grows after nuisance removal) can coexist with C1–C4 and therefore does not validate a steering claim | A3 at the 100th / 99.5th percentile; A4 effect rising to 133% while gradient cosine rises 0.123 → 0.161 | Established on PIE |
| **C6** | C1–C5 hold on an independent pedestrian-intention dataset | PSI 2.0 | **Planned** |
| **C7** | The audit can *pass* a direction that really is specific, so its failures carry information | Positive-control experiment (§4.4, E0) | **Planned, and needed** |

## 1.4 Claims the paper does NOT make

- That CLIP has no pedestrian-intention information. The exploratory all-track estimators show weak but reproducible label signal: split-half cosine around 0.3, aligned with the other fold's readout above the null in about 80–92% of splits.
- That CLIP has no intention representation at any layer, or under any estimator or intervention family.
- That all activation steering in VLMs reduces to gradient alignment.
- That the gradient-matched control, the JVP accounting, or the general concern about steering attribution is new. See §2: the conceptual point is already made in LLMs.
- That PIE R4 is an untouched replication. The test set was seen in R3.

## 1.5 Where the contribution actually sits (after the literature check)

The general concern is already in print for LLMs: non-identifiability of steering vectors, alignment leakage in steering controls, output-sensitive subspaces carrying most of a steering effect, and decodability ≠ causality. **We cannot claim the idea.** The defensible contribution is narrower:

1. **Setting:** the first (to be verified) such audit in a **vision encoder on a safety-relevant perception task** (pedestrian intention), where steering and probing claims are increasingly used to argue that models "understand" intent.
2. **Control that is matched to the readout, not to the target direction:** controls keep the projection onto the *downstream readout gradient*, not the cosine to the steering direction itself. This differs from SteerCheck's isotropic and sign-randomised comparators (to be confirmed from full text).
3. **Exact per-example JVP accounting** used as an attribution decomposition: effect = first-order readout sensitivity + residual, with the residual ranked against control classes.
4. **Direction/readout cross-fitting** on disjoint video folds, separating "same labels built both" from real transfer.
5. **External dataset replication** (PSI 2.0) with explicit handling of annotation uncertainty (`not_sure`).
6. **A positive control** showing the audit can pass something (§4.4). Without it, a reviewer can say the battery fails every direction.

## 1.6 Working titles

- *Readout Sensitivity Is Not Semantic Steering: Auditing Activation Interventions in CLIP-Based Pedestrian Intention Prediction* (preferred, because it states the finding)
- *When Does Activation Steering Actually Steer? A Gradient-Controlled Audit of Semantic Interventions in Vision-Language Models* (broader; only justified if C6 and C7 land)

## 1.7 Possible headline outcomes and the paper each one supports

| Outcome | PSI result | Paper |
|---|---|---|
| **A: replicates** | JVP accounts for the effect, no advantage over gradient-matched controls, no cross-fit transfer | Cross-dataset audit: "raw steering metrics are explained by readout sensitivity in two pedestrian datasets; here is the battery that catches it" |
| **B: stable direction on PSI** | Some estimator beats controls and transfers | More interesting: what separates PSI from PIE (estimator, sample size, annotation)? The audit becomes a tool that *discriminates* |
| **C: disagreement** | Mixed | Test the explanations (sample size, horizon, annotation, context dependence) rather than explaining the gap away |
| **D: underpowered** | PSI cannot support cross-fitting | Report it as inconclusive. Do not switch estimators or thresholds after seeing test results |

---

# 2. Papers around us

## 2.1 Verification status

| Paper | Record checked against arXiv | Full text read | Notes |
|---|---|---|---|
| Venkatesh & Kurapath, arXiv:2602.06801 | ✅ (v4, 2026-04-01) | ❌ | Authors and title confirmed |
| Luo, Liang & Xuan, **SteerCheck**, arXiv:2608.24335 | ✅ (v1, 2026-08-25) | ❌ | Authors were missing in the handoff; now filled in |
| Gao, Peng, Wakamiya & Aramaki, arXiv:2608.22985 | ✅ (v1, 2026-08-24) | ❌ | Handoff marked it "unverified"; **it exists as described** |
| Tiwari et al., **Decodability is Not Causality**, arXiv:2609.18080 | ✅ (v1, 2026-09-16) | ❌ | Numbers in the handoff match the abstract |
| Canby et al., *How Reliable are Causal Probing Interventions?* (IJCNLP-AACL 2025) | ❌ | ❌ | Check the ACL Anthology record |
| Uziel & Bialer, *ClipCross* (WACV 2025) | ❌ | ❌ | Check the CVF open-access page |
| Munir et al., OJITS 2025, DOI 10.1109/OJITS.2025.3554387 | ❌ | ❌ | Check the DOI |

**Rule:** no novelty sentence goes into the paper until the full texts of SteerCheck and Gao et al. have been read, and every row above is ✅ in both columns.

## 2.2 Closest methodological neighbours (steering attribution)

### (1) Gao, Peng, Wakamiya & Aramaki (2026): *What Does Activation Steering Control? Attribution Across Answer Encodings and Output-Sensitive Subspaces.* arXiv:2608.22985

- **What they do:** keep a steering intervention fixed and reassign the answer identifiers for the same held-out items (Cross-Encoding Steering Evaluation). On NormBank, CAA shifts scores more for answer-extraction indices than for semantic labels ("extraction-index following"). They also find that a low-rank output-sensitive component holding **15.4% of the direction's squared norm keeps 96.3% of the effect**. An ITI-style method shows the same pattern in three models. MNLI favours extraction-index following, while SC101 favours semantic-label following.
- **Overlap with us: high.** Their low-rank output-sensitive component is conceptually the same object as our gradient subspace `Q_k`. Our *v* puts only **6.4%** of its squared norm in `Q_k` (k = 32), yet the effect is accounted for by readout sensitivity. That is the same "a small output-sensitive slice carries the effect" phenomenon.
- **Difference:** LLM, text tasks, and an output-*format* confound (answer encodings). Ours is a vision encoder, a learned downstream readout, and the confound is the readout's *gradient geometry*. They analyse the subspace as a component of the direction; we also use it as a **null** (random directions sampled within it).
- **What to check in the full text:** how the output-sensitive subspace is built (gradient SVD? Jacobian of logits?), whether it is used as a null, and whether they do per-example JVP accounting.

### (2) Luo, Liang & Xuan (2026): *SteerCheck: Attribution Specificity and Alignment Leakage in Activation-Steering Audits.* arXiv:2608.24335

- **What they do:** a preregistered steering audit in Qwen3-14B, with additional language-control results in Qwen and DeepSeek. Their comparators are isotropic directions and sign-randomised same-construction directions, with off-target KL matched. Sign-randomised draws often stay aligned with the target: within that family, effect tracks signed cosine at **ρ = 0.94**, about **25.3%** of draws exceed cosine 0.5, and every draw whose effect beats the observed mean has cosine > 0.80. They call this **alignment leakage**. The primary Qwen gate fails, mainly in the protected tail.
- **Overlap with us: high on the philosophy** (preregistered gates, control families, attribution specificity), and **directly relevant to our A3**. Our within-action label permutations give directions whose cosine with the original has a **95th percentile of 0.65**. That is alignment leakage in our own null. See §4.3 for the consequence.
- **Difference:** their controls are matched in *direction space* (to *v* or its construction). Ours are matched to the *readout gradient*. We also have per-example JVP accounting, independent-readout cross-fitting, and a perception setting. These differences have to be confirmed from their full methods section, because they may have a gradient-conditioned family that the abstract does not mention.

### (3) Venkatesh & Kurapath (2026): *On the Non-Identifiability of Steering Vectors in Large Language Models.* arXiv:2602.06801 (v4)

- **What they do:** argue that, with single-layer access, steering directions cannot be recovered uniquely from input-output behaviour. Large equivalence classes of interventions produce the same behaviour. Orthogonal perturbations are found to be nearly as effective as the original steering. The null-space dimension is estimated by SVD of activation covariance. They conclude that structural constraints beyond behavioural testing are needed.
- **Overlap with us: high, conceptually.** Our A2 result (replacing *v*⊥ with random orthogonal noise leaves the effect unchanged) is an empirical instance of their equivalence-class argument, made concrete for a learned readout: the equivalence class is "everything with the same `vᵀĝ`".
- **Difference:** they make a theoretical identifiability argument about LLM behaviour. We make an empirical attribution audit in a VLM with an explicit readout gradient. **We must cite this as the conceptual predecessor** and present our A2/JVP results as a concrete, testable form of their claim in a new modality.

### (4) Tiwari, Davis, Sinha, Weaver, Shah & Chaudhary (2026): *Decodability is Not Causality: Dissociating Probe Readouts from Behavioral Drivers via SAE Decomposition.* arXiv:2609.18080

- **What they do:** split a True/False probe (TTPD) into SAE features in Gemma2-9B-Instruct. They rank features by probe alignment and by gradient sensitivity of behaviour, and the two rankings overlap only about **12%** (Spearman **ρ = 0.10**). Shared features flip behaviour up to **27%** of the time, against **6%** for probe-only features and **1%** for random ones, and probe-only features mostly perturb the probe's own readout. Activation-aware selection reaches **17.6%** against **6.1%** for the probe's geometric top features.
- **Overlap with us: medium.** "Probe-only features mainly perturb the probe's own readout" is the same phenomenon as our finding, seen from the feature side: a label-derived object moves the label-trained readout without that showing a behavioural driver.
- **Difference:** LLM, SAE features, ablation. Ours is additive steering in CLIP with no SAE, and our "behaviour" *is* the readout. That is a weakness we have to address: we have no readout-independent behavioural endpoint yet (§4.4, E5).

### (5) Canby et al. (2025): *How Reliable are Causal Probing Interventions?* IJCNLP-AACL 2025 (*unverified*)

- **Claimed content:** introduces **completeness** (how fully the target property changes) and **selectivity** (how little non-target properties change), shows a trade-off between them, and compares intervention methods.
- **Overlap: medium.** Our collateral metrics (action, context, box size, vertical position) are a selectivity measure. Our gradient-matched comparison is a stricter completeness test: completeness *beyond* what readout sensitivity predicts.
- **How to use it:** adopt their vocabulary in the paper. Report completeness and selectivity for the original direction *and* for its control class.

## 2.3 Task-side neighbours (CLIP and pedestrian intention)

### (6) Uziel & Bialer (WACV 2025): *Optimizing Vision-Language Model for Road Crossing Intention Estimation* (ClipCross) (*unverified*)

- Builds a CLIP-based intention estimator with temporal processing, optimised text embeddings and an MLP head, evaluated on PIE, PSI and JAAD.
- PIE numbers as reported in the handoff:

| Method | Balanced acc. | Balanced F1 | MCC | AUC |
|---|---:|---:|---:|---:|
| Vanilla CLIP | 0.584 | 0.561 | 0.158 | 0.646 |
| CoOp | 0.593 | 0.588 | 0.178 | 0.656 |
| CoCoOp | 0.597 | 0.598 | 0.196 | 0.654 |
| ClipCross | 0.814 | 0.789 | 0.586 | 0.854 |

- **Relevance:** shows that CLIP features support intention prediction. Our MLP readout (test AUROC **0.878**) is in the same range, so our readouts are competent and the null results cannot be blamed on a broken classifier. **Caveat:** the splits and evaluation protocols differ, so the AUROCs are **not** directly comparable. Say so in the paper.
- **Difference:** a predictive method, with no causal or intervention analysis (confirm from the full text and supplement).

### (7) Munir et al. (2025): *Pedestrian Vision Language Model for Intentions Prediction.* IEEE OJITS 6:393–406 (*unverified*)

- A VLM for pedestrian intention prediction. Check the architecture, whether CLIP is used, the datasets, and whether there is any representation-level or causal analysis.

## 2.4 Related-work matrix

| Paper | Model | Modality | Intervention | Control family | Per-ex JVP | Indep. readout / cross-fit | External data | Overlap |
|---|---|---|---|---|---|---|---|---|
| Venkatesh & Kurapath 2026 | Several LLMs | Text | Steering vectors | Orthogonal perturbations, null-space via SVD | ? | ? | Prompt distributions | **High (concept)** |
| SteerCheck (Luo+ 2026) | Qwen3-14B (+Qwen, DeepSeek) | Text | Activation steering | Isotropic, sign-randomised same-construction, off-target KL matched | ? | ? | Language controls | **High (audit design)** |
| Gao+ 2026 | 3 LLMs (unnamed in abstract) | Text | CAA, ITI | Encoding reassignment; low-rank output-sensitive component | ? | ? | NormBank, MNLI, SC101 | **High (output-sensitive subspace)** |
| Tiwari+ 2026 | Gemma2-9B-IT | Text | SAE feature ablation | Probe-only, random sets; coherence gate | Gradient ranking | Held-out split, 5 seeds | — | Medium |
| Canby+ 2025 | LLMs | Text | Causal probing | Completeness / selectivity | ? | ? | ? | Medium (vocabulary) |
| ClipCross 2025 | CLIP | Vision | None | — | — | — | PIE, PSI, JAAD | Task only |
| Munir+ 2025 | VLM | Vision | ? | ? | ? | ? | ? | Task only |
| **Ours** | **CLIP ViT-B/16** | **Vision** | **Additive steering at block 8** | **Gradient-component-matched, label permutation, gradient-subspace, nuisance decomposition** | **Yes (exact)** | **Yes (disjoint video folds)** | **PSI 2.0 (planned)** | — |

`?` = not stated in the abstract. Fill these in from the full texts before writing related work.

## 2.5 Literature tasks still open

1. Read the full texts of SteerCheck and Gao et al. *first*. They decide how narrow the novelty claim must be.
2. Search specifically for: (a) controls that keep a **downstream-gradient component** and randomise the rest; (b) steering in **CLIP or ViT** encoders (vision steering, concept-direction editing in CLIP); (c) direction/readout **cross-fitting**.
3. Look for the vision-side analogues of "decodability ≠ causality": concept-direction work in CLIP (TCAV-style, sparse concept dictionaries for CLIP, text-span decomposition of CLIP heads). A reviewer from vision will ask why those are not cited.
4. Verify the three remaining records (Canby, ClipCross, Munir).

---

# 3. Our PIE results, with numbers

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

# 4. Planned next experiments

## 4.1 Dataset facts for PSI 2.0 (checked on the HF card, 2026-12-03)

| Item | Status |
|---|---|
| Trainval | **204 videos**, ~15 s, egocentric dashcam |
| Test | **40 videos, not released**; `test/` is a placeholder. The card says "expected mid-May 2026", which is now stale → **treat the test set as unavailable** |
| Suggested partition | Videos 0001–0110 train, 0112–0146 val. **Videos 0111 and 0147–0204 are not assigned** by the card |
| Intent labels | `cross`, `not_cross`, `not_sure`, **per annotator** |
| Annotation format | Per-video JSON: track IDs, observed frames, bounding boxes, per-annotator intent, key-frame flags, free-text reasoning; plus LLaVA-format QA JSON |
| Licence | MIT on the upload, **plus** the TASI Benchmark Data Sharing Agreement (academic, non-commercial). The agreement must be signed by you; I cannot sign it |

**Consequence:** we build our own **video-level held-out test split from the 204 trainval videos** and freeze it before any feature extraction. Recommended: about 30–40 videos as test, stratified on the per-video crossing rate, sealed (hash the list and commit it), and touched only once.

## 4.2 Stage overview and gates

```
Stage 0  Data + protocol audit ──► GATE 0: labels defensible, splits frozen, power OK
Stage 1  Features, readouts, positive control (E0) ──► GATE 1: readouts competent AND E0 passes
Stage 2  Core audit (E1–E4) on PSI
Stage 3  Nonlinear, subspace, robustness (E6–E8)
Stage 4  (optional) IDD-PeD as a behavioural extension
```

## 4.3 Stage 0: dataset and protocol audit (CPU only, no GPU)

1. Parse all 204 JSONs. Count videos, tracks, pedestrians, and frames per track. Record the distribution of per-annotator labels.
2. **Label mapping.** The primary rule is **majority vote over annotators, excluding `not_sure`**: a track-frame is positive if most definite votes are `cross`; ties and all-`not_sure` cases are excluded from the primary analysis.
   - Sensitivity S1: `not_sure` → `not_cross`.
   - Sensitivity S2: soft labels (fraction of `cross` votes) with a weighted logistic readout.
   - Sensitivity S3: unanimous-only.
   - Report Fleiss' κ (or Krippendorff's α) per video.
3. **Prediction horizon.** Match PIE as closely as the annotation allows: use the intent label at the last observed frame of the window. Document the mismatch with PIE explicitly.
4. **Split.** Video-level train / val / test, frozen and hashed. Cross-fitting folds are drawn *within* train+val, again at the video level.
5. **Power check (decisive).** Count how many matched pairs the PIE matching procedure would yield on PSI. **If there are fewer than about 100 pairs per fold, the matched-pair estimator is pre-declared underpowered** (PIE gave chance-level reliability at ~25/half, with ≥400/half projected for cos 0.8). The confirmatory analysis then moves to **all-track estimators** (class-mean difference, logistic weights), stated *before* any results are seen.
6. **Preregistration document:** hypotheses, endpoints, α grid, rank-selection rule, control counts, multiplicity correction and stopping rules, committed before extraction.

**GATE 0:** stop if the licence is not obtained, if label agreement is so low (e.g., κ < 0.2) that "intention" is not well defined on PSI, or if fewer than about 300 usable tracks remain after mapping.

## 4.4 Stage 1: features, readouts, positive control

**E-feat. Feature extraction (2–5 T4 h).**
- Same CLIP ViT-B/16 checkpoint, block 8, same ROI-token definition and crop/resize as PIE. Benchmark 5 videos first.
- Cache block-8 token activations *and* the inputs needed to rerun blocks 9–12 for interventions. Cache once.
- **Report activation-norm statistics for PSI against PIE** (per-token ‖h‖ distribution). If they differ, express α in units of the median token norm, not raw α. Otherwise "same α" means different edit sizes across datasets.

**E-read. Baseline readouts.** Linear and MLP, with the MLP chosen by validation AUROC. Report AUROC with video-cluster bootstrap CIs. **Gate:** if test AUROC is below about 0.65, the readouts are too weak for a steering audit to mean anything; report that and stop the confirmatory arm.

**E0. Positive control (NEW, required).** Show that the audit *can* pass something.
- **E0a (planted direction):** pick a property with a clean label that is not intention, for example **box size** or **vertical position**, both with strong signal (A4 shows *v* is −0.62 aligned with vertical position). Build its class-mean direction on fold A, train a readout for *that property* on fold B, and run the full battery (JVP, gradient-matched controls, cross-fit, subspace null).
- **E0b (synthetic):** take a feature subspace, plant a known shift on a random subset of examples (`h + δ·u` for a chosen *u*), label by planting, and check that the battery recovers *u* as specific.
- **Expected:** E0a/E0b *pass* the gradient-matched and cross-fit tests. **If they fail, the battery is too conservative and every negative result is uninformative**, which changes the paper. Run E0 before E1–E4.

## 4.5 Stage 2: core audit on PSI (confirmatory)

**E1. Frozen PIE direction on PSI (transfer test).**
- Fixed *v* from PIE, fixed CLIP, fixed block, α in norm-calibrated units.
- Two readout conditions: (i) the frozen PIE readout applied to PSI features (pure transfer); (ii) a PSI-trained readout (does *v* move a readout it was never built for?).
- Measure Δs, the JVP prediction, gradient cos, the A2 control percentile and collateral effects, stratified by action state where PSI provides it.
- Condition (ii) is the cleanest test in the whole project: **v and the readout share no labels**. If *v* still beats gradient-matched controls there, that is evidence for specificity.

**E2. PSI-specific estimators, compared and not cherry-picked.**
- Matched pair (only if Gate 0 says powered), class-mean difference, logistic-readout weights.
- All three are reported. The **primary** estimator is fixed in the preregistration (recommended: class-mean difference, since it is the simplest and least readout-coupled).
- Split-half reliability (cosine across disjoint video halves) with a bootstrap CI for each estimator.

**E3. Gradient-matched controls (N = 200, or N = 1,000 if cheap).**
- As in A2, plus **two refinements**:
  - **Per-example matching:** controls keep `vᵀĝᵢ` for each example's gradient (where feasible), or at least confirm that the aggregate-matched controls reproduce the per-example JVP distribution.
  - **Norm matching:** controls keep ‖v‖ exactly and match the post-edit token-norm ratio.
- Report the full control distribution (mean, SD, 5/50/95 quantiles), the original's percentile, and a randomisation p-value `(1 + #{controls ≥ orig}) / (N + 1)`.

**E4. Cross-fitted direction and readout.**
- Three-way video split inside train+val: direction from A, readout from B, evaluation on C, rotating all 6 assignments.
- Measure cos(v_A, v_B), cos(∇f_A, ∇f_B), the transfer effect versus the permutation and gradient-matched nulls, combined across rotations (Fisher or Stouffer, decided in advance).
- **Report readout stability separately from direction stability.** On PIE the fold-gradient cosine was only 0.33 (linear).

**E5. Readout-independent endpoint (NEW, recommended).**
The weakness from §3.6.2: "semantics" is only ever measured through a label-trained readout. Options, from cheapest to strongest:
- **E5a CLIP zero-shot:** use CLIP's own text tower. Compute the post-edit change in similarity to prompts such as "a pedestrian about to cross the street" versus "a pedestrian waiting at the curb". This is a readout trained on none of our labels. Compare against the same gradient-matched controls, with the controls matched on the *trained* readout's gradient. If *v* moves the zero-shot score more than its gradient-matched controls, that is evidence the orthogonal part carries semantics.
- **E5b Held-out-annotator readout:** train the readout on annotator subset 1 and the direction on subset 2 (PSI has per-annotator labels).
- **E5c Reasoning-text probe (exploratory):** PSI free-text reasoning can be mapped to cue categories (gaze, motion, proximity). Test whether *v* moves cue-specific probes.

**E-perm. Label permutation (secondary).** As in A3, within action strata. **Also report the cosine of permuted directions to the original** (SteerCheck's alignment leakage), and a *cosine-matched* permutation null (keep only permuted directions with cos(v_perm, v) below a fixed bound, or stratify by cos). Treat this as context, not evidence of specificity.

## 4.6 Stage 3: nonlinear, subspace, robustness

**E6. JVP accounting and dose-response.**
- JVP R², slope, intercept and RMSE over all directions; the original's residual percentile against the controls.
- α grid in **norm-calibrated units**; rechoose α\* on PSI validation with the same rule as PIE (median |r|/|Δ| of gradient controls > 0.20 under the MLP).
- **Drop cap-ON from the confirmatory set** (on PIE it bound 97% of tokens at α = 0.25). Keep it as an appendix ablation, and report the binding fraction for each α.
- Report actual displacement ‖Δh‖ and the post-edit norm ratio for each α.

**E7. Gradient-subspace null.** Choose *k* on validation to reach ≥80% gradient mass (PIE reached only 75.5% at k = 32). Report the mass captured, ‖P_Q v‖²/‖v‖², and the percentile against the subspace null. Cross-reference Gao et al.'s low-rank output-sensitive component.

**E8. Robustness.** Label-mapping sensitivities S1–S3; subgroups (action, distance/box size, occlusion); a second layer (block 6 or 10) **exploratory only** (no layer search for a passing result).

## 4.7 Confirmatory hypotheses for PSI (preregister these)

| ID | Hypothesis (direction is "specific" if…) | Test | Bar |
|---|---|---|---|
| P0 | Positive control passes | E0a, E0b on the battery | Passes at ≥95th percentile and cross-fit p < 0.05 |
| P1 | Small-edit effect ≈ JVP | E6 | Descriptive (R², slope) |
| P2 | *v* beats gradient-matched controls | E3 | ≥95th percentile |
| P3 | *v* transfers to an independent readout | E4 and E1(ii) | Combined p < 0.05 |
| P4 | *v* beats gradient-matched controls on a readout-free endpoint | E5a | ≥95th percentile |
| P5 | *v* beats the gradient-subspace null at α\* | E7 | ≥95th percentile, both readouts |

Holm correction across P2–P5 per readout. **Specificity is claimed only if P0 holds and (P2 or P5) and (P3 or P4) hold.** This is the PIE revival rule, extended with the readout-free endpoint.

## 4.8 Stopping rules

1. **Licence or data not available** → stop PSI; write up PIE with the positive control on PIE (E0 can run on PIE now) and narrow the claims.
2. **Gate 0 fails** (κ too low, fewer than ~300 tracks) → report PSI as unable to support the analysis; do not change the label mapping after seeing results.
3. **The positive control fails** → stop interpreting negatives. Diagnose the battery's conservatism (control count, cluster count, matching rule) before running anything else.
4. **Readout AUROC below ~0.65** → stop the confirmatory arm.
5. **Matched pairs underpowered** → the confirmatory estimator becomes all-track, decided before results.
6. **No post-hoc rescues:** no new estimators, layers, thresholds or α values chosen after the test split has been opened.

## 4.9 Stage 4: IDD-PeD (optional, behavioural extension only)

- About 4,916 pedestrians, >650k boxes, 9 GoPro sets, unstructured Indian traffic (from the handoff; not rechecked).
- The labels describe **observed crossing behaviour, not pre-crossing intention**. Any IDD-PeD section has to be framed as "does the readout-geometry confound appear for a *behaviour* readout in a new visual domain," not as intention validation.
- Begin only if PSI Stage 2 is interpretable, the licence is clear, and a temporal mapping (label at t + Δ, features at t) can be defended.
- Highest-value use: **cross-recording-set transfer** (direction from sets 1–4, readout from sets 5–9), since that gives far more data than PIE or PSI for cross-fitting.

## 4.10 Compute plan (planning estimates, not measured)

| Item | T4 hours |
|---|---:|
| PSI feature extraction | 2–5 |
| Readouts | 0.1–0.5 |
| E0 positive controls | 0.5–1.5 |
| E1 frozen PIE transfer | 0.2–0.8 |
| E2 PSI estimators | 0.2–0.8 |
| E3 gradient-matched controls | 0.5–2 |
| E4 cross-fitting | 0.5–2 |
| E5a zero-shot endpoint | 0.3–1 |
| E6 JVP + dose-response | 1.5–5 |
| E7 subspace null | 0.5–2 |
| Debugging / reruns | 2–5 |
| **PSI subtotal** | **≈ 8–25** |
| IDD-PeD (optional) | 5–15 |

Start with 30 T4 hours and release 20 more only if Stage 2 justifies it. Everything after extraction except token-level gradients and JVPs is CPU or light tensor work.

## 4.11 Order of work (immediate next actions)

1. Read the full texts of **SteerCheck** and **Gao et al.**; fill in the `?` cells in §2.4 and narrow §1.5 as needed.
2. **Run E0 on PIE now** (no new data needed). This answers the most likely reviewer objection to the existing results.
3. Sign the TASI agreement, download PSI, run Stage 0, write the preregistration.
4. Extraction → readouts → E0 on PSI → E1 → E2–E4 → E5a → E6–E7.
5. Draft the paper in parallel, following §1 and §3, since the PIE half is complete.

---

# 5. Appendix

## 5.1 Notation

| Symbol | Meaning |
|---|---|
| *h* | Block-8 ROI token activations |
| *v* | Steering direction (unit or fixed norm) |
| α | Intervention strength |
| f | Readout (linear / MLP), scalar logit |
| g, ĝ | Readout gradient w.r.t. *h* (aggregate), normalised |
| gᵢ | Per-example gradient |
| v⊥ | *v* − (vᵀĝ)ĝ |
| *v*_res | *v* after Gram–Schmidt against nuisance directions, rescaled |
| Q_k | Top-k gradient subspace |
| JVP | ∇f(h)ᵀΔh with Δh the actual (capped) displacement |

## 5.2 PIE protocol constants

N controls = 200 (A2, A3); 417 directions in R4.0; α grid {0.25, 0.5, 1, 2, 4, 8, 16}; α\* = 2; k = 32; 12 test / 11 val clusters; FP32 with TF32 off; JVP finite-difference agreement ≈ 0.1%; Holm correction per readout over H4.1–H4.5.

## 5.3 Open discrepancies and items to confirm in raw logs

1. **Equal-norm ratio:** 0.385/3.262 = 0.118 and 0.510/4.765 = 0.107, consistent with the table.
2. **A4 retention:** 0.514/0.385 = 1.335 and 0.673/0.510 = 1.320, consistent with the reported 133% / 132%.
3. **"Collateral metric 1–4" in R4.1** is unlabelled in the handoff. Confirm which of action / context / box / vertical each is before it appears in a table.
4. **H4.2's 73% / 76% calibration** is post hoc. It belongs in the paper as a lesson about non-diagnostic criteria, not as a test.
5. **Gradient-subspace coverage of 75.5%** fell short of the 80% target. Record whether this was a pre-registered deviation.
6. **Which gradient defines A2's ĝ** (train-set mean? val?) for the linear and MLP readouts. Needed to reproduce the controls on PSI.

## 5.4 Sources

- PIE: https://data.nvision2.eecs.yorku.ca/PIE_dataset/
- PSI 2.0 (HF): https://huggingface.co/datasets/ise-ice-lab/PSI2.0
- PSI repo: https://github.com/ise-ice-lab/PSI
- IDD-PeD: https://huggingface.co/datasets/Ruthvik9/IDD-PeD
- SteerCheck: https://arxiv.org/abs/2608.24335
- Gao et al.: https://arxiv.org/abs/2608.22985
- Non-identifiability: https://arxiv.org/abs/2602.06801
- Decodability is Not Causality: https://arxiv.org/abs/2609.18080
- Canby et al.: https://aclanthology.org/2025.ijcnlp-long.47/ (unverified)
- ClipCross: https://openaccess.thecvf.com/content/WACV2025/html/Uziel_Optimizing_Vision-Language_Model_for_Road_Crossing_Intention_Estimation_WACV_2025_paper.html (unverified)
- Munir et al.: https://doi.org/10.1109/OJITS.2025.3554387 (unverified)

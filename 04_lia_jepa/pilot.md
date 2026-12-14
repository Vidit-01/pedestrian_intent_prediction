# Minimum Pilot: Is LIA-JEPA Worth Pursuing?

**Budget:** about 4–5 days and ~4–6 T4 GPU-hours. PIE only, frozen backbone, cached features.

**The pilot answers four questions. Each maps to a go/no-go gate:**

| Gate | Question | Why it decides the project |
|---|---|---|
| **G1 World model learns something** | Does the predictor beat trivial baselines (copy-last, constant velocity in latent space) at forecasting future pedestrian latents? | If not, the "world model" is copying the present and every later claim is empty |
| **G2 Imagination helps intent** | Does crossing prediction from predicted futures beat a **matched-capacity** supervised head on the same frozen present features, at 100% and at 10% labels? | This is the core premise (H1/H2). If it fails, LIA-JEPA is just a feature extractor |
| **G3 Intent emerges** | Do the unsupervised modes carry crossing information with **no** intent labels in Stage 1? | Shows the latent is intent-like (H6), and makes the strongest "wow" result |
| **G4 Ego channel behaves** | Is the predictor actually *using* the ego plan, and do counterfactual plans move p(cross) in the expected direction, while the posterior stays free of ego information? | Tests the central explaining-away and counterfactual idea (H4/H5) cheaply |
| **G5 Response types (v2)** | Do the types differ in *how* they respond to the plan, rather than all shifting equally? | Separates LIA-JEPA from outcome modes (*Where Will They Go?*). If it fails, claim 3 is dropped |

Simulation, cross-dataset tests, PSI, leakage-controlled splits and ablation sweeps are left out of the pilot.

---

## 1. Fixed pilot choices
| Item | Choice |
|---|---|
| Dataset | PIE, official train/val/test sets, split by pedestrian |
| Backbone | V-JEPA 2.1 ViT-L, frozen, fp16 (fallback: V-JEPA 2-L). Cosine check against fp32 ≥ 0.999 on 50 clips |
| Inputs | Pedestrian clip only (scale-normalised **and** background-stabilised), plus the box track. **No context clip** in the pilot |
| Segments | 16 frames, stride 8, over every annotated frame of every PIE pedestrian track |
| Tokens | 8 pooled tokens per segment (2×4 grid over the temporal mean) |
| Past / horizon | T_p = 2 segments (~0.8 s of history); H = 4 segments (~1.1 s) |
| Modes | K = 4 (with K = 1 as the control) |
| Ego plan | GPS speed + acceleration at segment rate. **Predictor only**, via joint type–plan FiLM, with plan dropout 0.25 (learned null plan) |
| Marginal inference | Null plan (constant-speed reported alongside) |
| Seeds | 3 for every trained model |

**Before Step 1, validate GPS timing:** run the road-plane-homography speed cross-correlation on 30 clips (the method from the leakage project). If the GPS lag is not measurable or exceeds ±3 frames consistently, apply a measured global shift; if lag spread IQR > 6 frames, note it and continue (G4 becomes directional only).

---

## 2. Steps

### Day 0–1 — Data and features
1. **Crops.** Extract pedestrian crops for all PIE tracks locally (RTX 3050): fixed per-track scale, 1.5×/2× margin, 224².
2. **Stabilisation.** Per-frame background homography (ORB + RANSAC, pedestrian box masked), applied to the crops. Log the failure rate. If failures exceed 15%, fall back to scale-normalised only and record it.
3. **Segments.** Build segments; expect ~90k for PIE.
4. **Feature cache (Kaggle T4).** V-JEPA 2.1-L pooled tokens, (N, 8, 1024) fp16. Estimated ~2–3 GPU-hours at ~10–15 clips/s.
5. **Evaluation windows.** WACV'21 protocol on the test split (16-frame observation ending 30–60 frames before the event). Map each window to its last segment, which serves as the "present" segment. Add phase-matched negatives as a secondary evaluation set (the track-end confound control).

### Day 2 — Stage 1 (self-supervised, no intent labels)
- Train LIA-JEPA-pilot as specified in `idea.md` §4, with the reductions from §1:
  - adapter + EMA target;
  - posterior (2-layer transformer, no ego input);
  - predictor (4-layer, d = 384, joint FiLM on [type ; plan], plan dropout 0.25);
  - WTA loss + posterior CE + diversity KL.
- **Training:** ~20 epochs on train-split segment sequences, AdamW 3e-4, batch 256, fp16 AMP.
- **Variants** (3 seeds each):

  | ID | Variant |
  |---|---|
  | **M-full** | K = 4, joint type–plan FiLM, plan dropout |
  | **M-add** | K = 4, additive conditioning (type token + plan FiLM separately), plan dropout |
  | **M-K1** | K = 1 (no intent latent), ego in predictor |
  | **M-noego** | K = 4, no ego conditioning |

- **Copy-last and constant-velocity-latent baselines:** computed analytically, no training.
- About 0.5–1 GPU-hour in total on cached tokens.

### Day 3 — Gates G1 and G3

**G1: world-model quality (test split, per horizon step h = 1..4):**
- $\min_k \|\hat s^{(k)}_{t+h} - \bar s_{t+h}\|_1$ for M-full, against copy-last ($\bar s_t$) and constant-velocity-latent ($2\bar s_t - \bar s_{t-1}$).
- **Check:** the error ratio vs. copy-last, with a pedestrian-clustered bootstrap CI.
- **Probe sanity:** a linear probe from the predicted $\hat s^{(k^\star)}_{t+h}$ to the **future box displacement** and the **future walking/standing** label, compared with the same probe on the present latent.
- **G1 pass:**
  - M-full error < copy-last error at h ≥ 2, CI excluding 0 (≥ 5% relative reduction);
  - **and** the future-walking probe on predicted futures beats the present-latent probe (AUROC +0.03, CI excluding 0).

**G3: emergent intent (Stage 1 only, no crossing labels used so far):**
- On WACV test windows, compute AUROC of crossing from:
  - (i) the single best mode probability $\pi_k$, with the mode chosen on **val**;
  - (ii) a logistic map from $\pi$ fitted on **1%** of train labels.
- Also report walking/standing AUROC from $\pi$, and mode usage (no dead modes: each mode > 5% of assignments).
- **Clustering control (from the Consensus sweep: UnPIE).** A weighted kNN (k = 20, cosine) on **present** frozen V-JEPA pooled tokens, using the same 1% labelled train pedestrians (3 subsets). This takes minutes on CPU.
- **G3 pass:**
  - (i) ≥ 0.65 **or** (ii) ≥ 0.70, with the CI lower bound > 0.6;
  - **and** (ii) beats the kNN control by ≥ 0.02 AUROC (paired CI excluding 0).
  
  If only the threshold part passes, crossing information is in V-JEPA features already, not created by the predictive objective. Record G3 as "fail (feature-level)".

### Day 4 — Gates G2 and G4

**G2: does imagination help crossing prediction?** Stage 2 readouts on the same cached features, all with **matched trainable parameters for the readout path**:

| ID | Model | Trainable for crossing |
|---|---|---|
| **R-present-lin** | Linear probe on present pooled V-JEPA tokens (+ box) | Linear |
| **R-present-head** | 2-layer transformer head on the past segments' tokens + box, trained on crossing (**no** world-model pretraining). Parameter count matched to adapter + posterior + κ (~3M) | Full head |
| **R-present-head+speed** | Same as R-present-head, with ego speed as an input (the "leaky" reference) | Full head |
| **LIA-κ** | M-full Stage 1 frozen; κ trained on futures under the logged plan, evaluated on $\sum_k \pi_k\,\sigma(\kappa(\hat s^{(k)}))$ under the **null (marginal)** plan | Linear |
| **R-MTP** | *Where Will They Go?*-style mode-aware CVAE (crossing/non-crossing modes) on box tracks, crossing readout from mode probabilities. Use the authors' code if released; otherwise a 1-day re-implementation on BiTraP, or skip and note it | Full model |
| **LIA-κ-ft** | Same, plus fine-tuning of the posterior at low LR | Posterior + κ |
| **LIA-K1-κ** | M-K1 + κ | Linear |

- **Label fractions:** 100% and 10% of train pedestrians (3 random subsets for 10%).
- **Metrics:** test AUC, with a paired pedestrian-clustered bootstrap. Standard windows are primary; phase-matched negatives secondary.
- **G2 pass:** LIA-κ or LIA-κ-ft is
  - **≥ R-present-head − 0.01** at 100% labels (non-inferior),
  - **and ≥ R-present-head + 0.03** at 10% labels (CI on the difference excluding 0),
  - **and** better than LIA-K1-κ at either fraction. Otherwise the intent modes add nothing over a deterministic predictor.

**G4: does the ego channel behave as designed?**
1. **The predictor uses the plan.** M-full future-latent error with the **logged** plan vs. with a **shuffled** plan (from a random other track). M-full must beat its shuffled-plan self (CI excluding 0) and beat M-noego. *Analysis only: the logged plan is never used for benchmark numbers.*
2. **Counterfactual direction.** For test tracks where the ego is moving at the present segment, compute p(cross) under a **yield** plan (decelerate at 3 m/s² to stop) and a **maintain** plan (constant speed). Report the share of tracks with p(yield) > p(maintain), and the median difference.
3. **Posterior free of ego.** A linear probe from posterior features $h_Q$ to "ego decelerating in the past window" (GPS-based), compared between M-full and M-noego. **Expectation:** near chance for M-full, higher for M-noego.

4. **Plan explanatory gain** $G_a = \mathcal{L}_{\text{pred}}(\varnothing) - \mathcal{L}_{\text{pred}}(\mathbf{a}_{\text{logged}})$ on test, with a CI. This is the same question as (1), asked without shuffling.

**G4 pass:** (1) holds **and** (2) the share is ≥ 0.65 with the CI excluding 0.5. Parts (3) and (4) are reported but not gating in the pilot.

**G5: response heterogeneity (v2).**
- For M-full and M-add, compute per-type response curves $\rho_k(\mathbf{a})$ on test tracks with a moving ego, over decelerations {0, 1, 2, 3} m/s². The slope for type $k$ is the mean of $\rho_k(3) - \rho_k(0)$ over tracks.
- **Statistic:** the SD of slopes across active types (> 5% usage).
- **Null:** 200 refits of κ with plans permuted across tracks.
- **G5 pass:** M-full's slope SD exceeds the 95th percentile of the null, **and** at least one pair of active types has a slope difference with a pedestrian-bootstrap CI excluding 0.
- **Report:** M-add's slope SD. If M-add passes too, joint conditioning isn't needed; keep it anyway, since it's cheap.

---

## 3. Decision rules → `decision_pilot.md`

| Outcome | Decision |
|---|---|
| **G1 fails** | **Stop.** The latent predictor doesn't forecast pedestrian futures better than copying the present. Check 2–3 hours of debugging (target EMA, collapse, horizon) once. If it still fails, abandon the world-model approach on PIE |
| G1 passes, **G2 fails** | Narrow the scope: LIA-JEPA as a *representation* and *counterfactual* tool, not a better classifier. Proceed only if G3 **and** G4 pass (the paper becomes "emergent intent modes + counterfactual queries"). Otherwise stop |
| G1 + G2 pass, G3 fails | **Proceed**, but drop the "emergent intent" claim; lead with label efficiency and leakage resistance |
| G1 + G2 pass, G4 fails | **Proceed**, with the counterfactual and explaining-away claims demoted to future work. Check GPS timing first (G4 is sensitive to it) |
| G4 passes, **G5 fails** | Drop the response-type claim (types are outcome modes in disguise). The paper leads with the latent world model + ego separation + label efficiency, and must beat R-MTP on B1/B4 to justify itself against *Where Will They Go?* |
| G2 passes but **LIA-κ ≤ R-MTP** at both label fractions | Treat as a G2 failure. The latent world model adds nothing over the closest outcome-mode prior |
| **G1 + G2 + G3 + G4 + G5 pass** | **Full go.** Run `experiment_design.md` with the full headline set: label efficiency, leakage, response types / yield sensitivity, counterfactuals |

**All thresholds above are fixed in `pilot_config.json` before Day 2.** Deviations go in `deviations.md`.

---

## 4. Budget
| Day | Work | Compute |
|---|---|---|
| 0–1 | Crops, stabilisation, segments (local); GPS check; feature cache | Local + ~2–3 GPU-h |
| 2 | Stage 1, 4 variants × 3 seeds | ~0.7–1.3 GPU-h |
| 3 | G1, G3 | CPU + minutes of GPU |
| 4 | Stage 2 readouts × fractions × seeds; G2, G4 | ~0.5–1 GPU-h |
| 5 | Memo | — |
| **Total** | | **~4–6 GPU-h, 4–5 days** |

---

## 5. Outputs
```
pilot/
  pilot_config.json                (thresholds, seeds; hash)
  gps_validation.md
  segments.parquet, eval_windows.parquet (standard + phase-matched)
  feats_vjepa21L.npy               (N, 8, 1024) fp16
  stage1_{full,K1,noego}_seed{0,1,2}.pt
  g1_worldmodel.csv, g1_probes.csv
  g3_emergent.csv, g3_mode_usage.csv, g3_knn_control.csv
  g2_readouts.csv                  (fractions × models × seeds, paired CIs)
  g4_ego_channel.csv, g4_counterfactual.csv, g4_posterior_probe.csv, g4_plan_gain.csv
  g5_response_curves.csv, g5_heterogeneity.csv
  decision_pilot.md
  deviations.md
```

## 6. Known pilot limitations (state them in the memo)
- PIE only, with no context clip. Scene-dependent intent (signals, crosswalks) is under-represented.
- The counterfactual check on real data is directional only: there's no ground truth, and logged ego behaviour is confounded. Simulation comes in the full study.
- G2 uses the standard WACV windows, which carry the track-end confound. Phase-matched results are reported as secondary. The leakage-controlled evaluation (B2) waits for the full study.
- With 3 seeds and PIE's size, CIs are wide. Treat borderline passes as "investigate", not "go".
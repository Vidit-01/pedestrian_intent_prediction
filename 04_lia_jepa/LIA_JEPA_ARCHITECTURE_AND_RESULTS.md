# LIA-JEPA: architecture as implemented, and pilot results

*Pedestrian crossing intent on PIE. Pilot run on Kaggle 2× T4 on 7–8 Nov 2026. Design documents: [`idea.md`](idea.md), [`pilot.md`](pilot.md). Code: [`pilot_kaggle/src/`](pilot_kaggle/src/).*

**Decision under `pilot.md` §3: STOP.** G1 failed, and a one-time debugging pass found no implementation fault.

This document describes what was **actually built for the pilot**. It is a reduced version of the full design in `idea.md` §4.

---

## 1. The idea in one paragraph

A frozen video encoder embeds pedestrian-centred clips. A predictor forecasts the pedestrian's future latent states, given the ego vehicle's planned speed profile and a discrete latent "response type" z. Intent is the posterior over z, inferred from the past only, with no ego input. Crossing probability is read from the futures each type predicts. Ego information therefore enters only through the predictor, never through the intent posterior.

---

## 2. Data

### 2.1 Dataset

**PIE** (Pedestrian Intention Estimation), real dashcam video, 1920×1080 at 30 fps, via Kaggle `trnhuminhtr/pedestrian-intention-estimation-pie`. Official splits, which are disjoint by pedestrian.

| Split | Sets | Segments | Pedestrians with eval windows | Windows (not crossing / crossing) |
|---|---|---|---|---|
| Train | set01, set02, set04 | 43,757 | 532 | 1,998 / 1,194 |
| Val | set05, set06 | 10,259 | 160 | 690 / 270 |
| Test | set03 | 35,616 | 512 | 1,998 / 1,074 |
| **Total** | 53 videos | **89,632** | 1,842 tracked pedestrians overall | |

Phase-matched test set (secondary): the 1,074 crossing windows, plus 2,001 negatives drawn so their time-to-track-end distribution matches the positives'.

### 2.2 Preprocessing

| Step | Specification |
|---|---|
| Segments | 16 frames, stride 8, every annotated frame of every pedestrian track |
| Past / horizon | T_p = 2 segments (about 0.8 s); H = 4 segments (about 1.1 s) |
| Crop | Square, side = 2 × median box height of the track (minimum 32 px), resized to 224² |
| Stabilisation | Per-frame background homography (ORB 500 features + RANSAC, at 1/3 resolution, pedestrian boxes masked); frames warped into the segment's last frame. Failure rate **0.05%** (140 of 290,255 frame pairs) |
| Box track | 16 boxes in the stabilised frame → 124-D feature (normalised cx, cy, w, h + deltas) |
| Evaluation windows | WACV'21 protocol: 16-frame observation ending 30–60 frames before the crossing event, overlap 0.6, minimum track length 76 |

### 2.3 Ego plan

GPS speed (m/s), smoothed with a 15-frame moving average; acceleration from its gradient. The plan is (speed, acceleration) at the end of each of the 4 future segments, normalised by (10 m/s, 2 m/s²).

**GPS timing check:** 15 of 30 clips measurable, median lag 1 frame, IQR 26 frames. No shift applied, and the ego-channel results are read as directional only, as `pilot.md` prescribes.

---

## 3. Architecture

### 3.1 Frozen backbone

| Item | Value |
|---|---|
| Model | V-JEPA 2.1 ViT-L/16, `ema_encoder` weights (official checkpoint), frozen |
| Input | 16 frames, 224², ImageNet normalisation |
| Output | 8 × 14 × 14 patch tokens, d = 1024 |
| Pooling | Temporal mean, then adaptive pool to a 2×4 grid → **(N, 8, 1024)** |
| Precision | fp16 (cosine vs fp32: mean 0.999999 over 64 clips) |

### 3.2 Trainable model

```
 past segments (2 × 8 tokens, 1024-d) + box tracks
        │
        ├─ Adapter A ──────────► adapted tokens (384-d)
        │                              │
        │                 ┌────────────┴────────────┐
        │                 ▼                         ▼
        │        Posterior Q (no ego)         Predictor P ◄─ FiLM( [type embedding ; plan embedding] )
        │         logits over K types           │        ego plan a, or learned null plan (p = 0.25)
        │                                       ▼
        │                               future tokens ŝ^(k), k = 1..K
        │                                       ▲
 future segments ── EMA target adapter Ā ── targets s̄ (WTA L1 loss)
```

| Component | Specification | Parameters |
|---|---|---|
| **Adapter A** | Per-token LayerNorm(1024) → Linear(1024, 384) → GELU → Linear(384, 384) | 0.54M |
| **Target adapter Ā** | EMA of A, τ 0.996 → 1.0 on a cosine schedule; output passed through a parameter-free LayerNorm | (not trained) |
| **Past tokens** | 2 × (8 adapted tokens + 1 box token), learned position embeddings | |
| **Box embedding** | MLP 124 → 384 → 384 | |
| **Posterior Q** | CLS + 2 transformer layers (d 384, 6 heads, MLP ratio 4) → Linear(384, K). **No ego input.** h_Q is the CLS output | 3.75M |
| **Predictor P** | 4 transformer layers (d 384, 6 heads). 18 past tokens + 32 future queries (H × 8), causal across horizon | 8.40M |
| **Future queries** | Present adapted tokens + learned (h, token) embeddings | |
| **Output** | Linear(LN(x)) (zero-initialised) + stop-gradient EMA target of the present segment (the copy-last baseline), then parameter-free LayerNorm | |
| **Type embedding** | 64-D, K entries | |
| **Plan encoder φ** | Conv1d(2 → 32, kernel 3) + MLP over the 4-step plan → 64-D; a learned null-plan vector replaces it on dropout | |
| **FiLM** | Per layer: MLP (128 → 256 → 2·384), N(0, 0.02) last-layer weights, applied to both LayerNorm outputs in each block | |

**Model total: 12.7M trainable parameters (M-full).** The readout κ is linear on the mean-pooled future tokens (385 parameters).

### 3.3 Variants

| ID | K | Conditioning | Trainable parameters |
|---|---|---|---|
| **M-full** | 4 | Joint FiLM on [type ; plan] | 12.69M |
| **M-add** | 4 | Type as an extra token; FiLM from the plan only | 12.65M |
| **M-K1** | 1 | Joint FiLM, no intent latent | 12.69M |
| **M-noego** | 4 | FiLM from the type only | 12.62M |

### 3.4 Stage 1 training (self-supervised, no labels)

| Term | Definition |
|---|---|
| **L_pred** | Winner-take-all weighted L1 between ŝ^(k) and s̄, horizon weights 0.85^(h−1) (normalised). Winner always chosen under the logged plan; ε-soft (0.1 → 0 over the first 30% of steps) |
| **L_post** | CE(π, k\*). Posterior uses stop-gradient adapter tokens |
| **L_div** | 0.25 × KL(mean π ‖ uniform) |

AdamW, lr 3e-4, weight decay 0.05, batch 256, 20 epochs, one-epoch warm-up + cosine decay, fp16 with `cache_enabled=False`, grad clip 1.0. Plan dropout 0.25. 3 seeds per variant.

### 3.5 Stage 2 readouts

κ: linear on the mean-pooled predicted tokens, p(cross) = Σ_k π_k σ(κ(ŝ^(k))). Trained under logged plans, evaluated under the null plan. Full-batch Adam, 300 steps, best validation AUROC.

---

## 4. Baselines

| ID | Model | Parameters |
|---|---|---|
| **R-present-lin** | Logistic regression on present tokens (8×1024) + box | Linear |
| **R-present-head** | Adapter + 2-layer transformer on the past tokens + box; supervised | 4.30M |
| **R-present-head+speed** | Same, with ego speed and acceleration as a token | 4.30M |
| **LIA-κ** | M-full Stage 1 frozen + κ | Readout path 4.30M matched |
| **LIA-κ-ft** | LIA-κ, with posterior fine-tuned at low LR | |
| **LIA-K1-κ** | M-K1 + κ | |
| **R-MTP** | My compact re-implementation of *Where Will They Go?* (GRU mode-aware CVAE on box tracks, crossing/non-crossing modes). Not the authors' code | |
| **kNN control** | UnPIE-style weighted kNN (k = 20, cosine) on present V-JEPA tokens | No training |

---

## 5. Results

3 seeds. CIs are pedestrian-clustered bootstrap, 2,000 resamples.

| Gate | Result | Key number | Required |
|---|---|---|---|
| **G1** World model learns | **FAIL** | Error 0.79–0.83× copy-last, but future-walking probe gain +0.002 | ≥ 5% error reduction **and** probe gain +0.03 |
| **G2** Imagination helps | **FAIL** | +0.022 at 10% labels, CI [+0.005, +0.040] | ≥ +0.03 at 10%; non-inferior at 100%; beats K1 |
| **G3** Intent emerges | **FAIL** | π AUROC 0.50–0.55; kNN control 0.76 | ≥ 0.65 or 0.70, and beats kNN by 0.02 |
| **G4** Ego channel | **FAIL** | Doesn't beat M-noego; G_a ≈ 0 | Logged < shuffled and < M-noego; share ≥ 0.65 |
| **G5** Response types | PASS (borderline) | Slope SD 0.0030 vs null 95th 0.0029 | Above null + a significant pair |

### 5.1 G1: world model

Latent L1 error by horizon step, test split. Lower is better.

| h | Copy-last | M-full (null plan) | Ratio vs copy | 95% CI | M-full (logged plan) | Constant velocity, as written | Scaled with h |
|---|---|---|---|---|---|---|---|
| 1 | 0.311 | 0.249 | **0.800** | 0.793–0.808 | 0.806 | 1.443 | 1.443 |
| 2 | 0.435 | 0.344 | **0.792** | 0.784–0.801 | 0.796 | 1.317 | 1.865 |
| 3 | 0.501 | 0.405 | **0.808** | 0.801–0.815 | 0.811 | 1.282 | 2.279 |
| 4 | 0.543 | 0.448 | **0.826** | 0.818–0.833 | 0.827 | 1.248 | 2.664 |

Probes (mean of 3 seeds, test split):

| h | Future-walking AUROC: predicted | Present latent | Future box displacement R²: predicted | Present latent |
|---|---|---|---|---|
| 1 | 0.833 | 0.829 | 0.174 | 0.153 |
| 2 | 0.831 | 0.829 | 0.228 | 0.196 |
| 3 | 0.827 | 0.825 | 0.281 | 0.240 |
| 4 | 0.824 | 0.823 | 0.325 | 0.282 |

Gate gain at h = 4: **+0.002, CI [−0.004, +0.007]** (needed +0.03).

Stage-1 diagnostics: target spread rose (0.47 → 0.81), so there was no collapse. Minimum mode usage 0.17–0.19, no dead modes. M-K1 validation ratio against copy-last 0.88–0.89.

### 5.2 G2: crossing AUROC

| Model | 100% labels | Phase-matched | 10% labels | Phase-matched |
|---|---|---|---|---|
| **LIA-κ-ft** | 0.9425 | 0.374 | 0.9305 | 0.489 |
| **LIA-κ** | 0.9421 | 0.374 | 0.9298 | 0.488 |
| LIA-K1-κ (no intent modes) | 0.9405 | 0.373 | 0.9304 | 0.510 |
| R-present-lin | 0.9420 | 0.534 | 0.9069 | 0.607 |
| R-present-head | 0.9322 | 0.457 | 0.9081 | 0.664 |
| R-present-head+speed | 0.9318 | 0.442 | 0.9129 | 0.632 |
| R-MTP (re-implementation) | 0.9172 | 0.430 | 0.5996 | 0.472 |

| Comparison with R-present-head | Difference | 95% CI |
|---|---|---|
| LIA-κ, 100% labels | +0.010 | −0.004 to +0.024 |
| LIA-κ, 10% labels | +0.022 | +0.005 to +0.040 |

### 5.3 G3: emergent intent

| Score | Test AUROC | 95% CI |
|---|---|---|
| Best single mode π_k | 0.503 | 0.477–0.526 |
| Logistic map from π, 1% labels (5 pedestrians) | 0.546 | 0.530–0.562 |
| kNN control, 1% labels | 0.763 | per subset 0.857, 0.687, 0.745 |
| Logistic(π) − kNN | −0.217 | −0.252 to −0.178 |
| Walking AUROC from π | 0.498 / 0.500 | |

Mode usage on test windows ranges from 0.18 to 0.33, so all modes are in use but carry no crossing signal.

### 5.4 G4: ego channel

| Comparison | Mean difference in error | 95% CI |
|---|---|---|
| Shuffled plan − logged plan | +0.0032 | +0.0010 to +0.0051 |
| M-noego − M-full (logged plan) | +0.0007 | −0.0015 to +0.0025 |
| Plan gain G_a (null − logged) | −0.0015 | −0.0036 to +0.0003 |

- Counterfactual direction: p(yield) > p(maintain) for **90.6%** of pedestrians, CI [87.8%, 93.5%], on 384 pedestrians; median difference 0.010.
- Posterior → ego-deceleration probe AUROC: M-full 0.681, M-noego 0.689 (difference +0.007, CI −0.003 to +0.017). The posterior is no more ego-free than the no-ego model's.

The counterfactual share passes, but the gate requires the plan to be used more than M-noego, and it isn't.

### 5.5 G5: response types

| Model | Mean slope SD | Null 95th percentile | Seeds with a significant type pair |
|---|---|---|---|
| M-full | 0.0030 | 0.0029 | 3 of 3 |
| M-add | 0.0031 | 0.0028 | 3 of 3 |

Passes, but barely: M-full seed 2 alone is below its null (SD 0.0020 vs 0.0024, p = 0.68). M-add passes too, so joint conditioning isn't needed. The slopes are about 0.03–0.06 in probability, and types differ by a few thousandths.

---

## 6. Debugging pass (`pilot.md` §3)

A single debugging pass was run. Gate thresholds were not changed.

**H = 6 retrain (M-full and M-K1, 3 seeds, `lia-jepa-pilot-debug-g1`).** Error relative to copy-last:

| h | Best of 4 modes, chosen with hindsight (the gate metric) | Model's own pick (argmax π) | K = 1 model | Shrink toward the mean (no learning) |
|---|---|---|---|---|
| 1 | 0.835 | 0.879 | 0.850 | 0.983 |
| 2 | 0.816 | 0.877 | 0.851 | 0.963 |
| 4 | 0.847 | 0.932 | 0.903 | 0.936 |
| 6 | 0.857 | 0.938 | 0.908 | 0.916 |

- The hindsight mode selection in the gate metric accounts for 5–9 points of the gain. M-K1 beats the 4-mode model's own pick at every horizon.
- The model's own pick beats shrinkage at h = 1–3, ties at h = 4, and is significantly worse at h = 5–6.
- Walking changes state in only 1.4–7.7% of samples over the horizon; just copying the present label gives AUROC 0.92–0.99.
- Predicted futures add information on the transition subset (+0.048 at h = 6, CI +0.025 to +0.072), but both probes stay below chance there (0.42 → 0.47).
- EMA target: online and target adapters agree (cosine 0.996), and target spread grew. No collapse.
- At the gate horizon the H = 6 model shows no probe gain (h = 4: 0.805 vs 0.808; h = 6: 0.796 vs 0.801).

**Not completed:** the same smoothing comparison on the exact H = 4 models that were gated (the laptop run was stopped at your request), and a check against raw V-JEPA features.

---

## 7. Decision and interpretation

**STOP** under the pre-set rule: G1 failed, and debugging found no fault.

- **What works:** frozen V-JEPA features alone reach AUROC 0.94 with a linear probe. The predictor learns short-range latent dynamics and its futures decode box motion better than the present latent does.
- **What doesn't:** predicted futures add nothing about future walking. The 10% label gain is real (+0.022) but below threshold, and the model without intent modes does just as well, so the gain comes from pretraining rather than from intent modes.
- **Intent modes carry no crossing signal** (AUROC 0.50–0.55 vs 0.76 for kNN on the raw features).
- **The ego channel barely does anything,** and the posterior isn't free of ego information.
- **The benchmark is confounded.** On phase-matched windows every model falls well below its standard-window AUROC, and LIA-κ falls furthest at full labels (0.94 → 0.37, below chance).

## 8. Limitations

- PIE only, with no context clip, so scene-dependent intent is under-represented.
- The counterfactual check on real data is directional only; there is no ground truth.
- GPS timing is imprecise (IQR 26 frames).
- 3 seeds and PIE's size give wide CIs at low label fractions.
- R-MTP is my re-implementation, not the authors' model.
- Phase-matched negatives and GPS validation are my implementations from their descriptions.
- Pilot-specific implementation choices are listed in the pilot's `deviations.md` output.

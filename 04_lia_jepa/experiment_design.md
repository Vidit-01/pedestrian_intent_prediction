# Experiment Design: LIA-JEPA

This document covers every benchmark, dataset, baseline, ablation and experiment needed to establish the claims in `idea.md`. The pilot that gates all of this is in `pilot.md`.

---

## 0. Before anything: focused novelty check (1–2 days)

**Status (Nov 2026):** a first focused pass is done; see `idea.md` §0. Closest work: *Where Will They Go?* (2606.18824, outcome modes) and 2608.21400 (ego-conditioned prediction, no latent types). No JEPA or world model for PID was found. Still to do: a Consensus sweep, a Semantic Scholar citation crawl, the CVPR/ECCV/ICRA 2026 proceedings, and the full text of *Decouple Ego-View Motions* (TIP'24).

Search arXiv, Semantic Scholar, CVF, IEEE and OpenReview (2024–present) for:
- "JEPA" or "world model" or "latent prediction", together with "pedestrian intention" / "crossing";
- "action-conditioned" + "pedestrian" + ("latent" | "world model");
- "V-JEPA" + (PIE | JAAD | PSI);
- "counterfactual ego" + "crossing intention";
- multi-hypothesis latent prediction for pedestrian behaviour.

**Also check:** who cites V-JEPA 2-AC, Drive-JEPA and Human-JEPA in driving contexts.

**Output:** `novelty_check.md`. If a direct precedent exists, narrow the claims (e.g. to explaining away or counterfactual intent) before investing compute.

---

## 1. Datasets

| Dataset | Role | Labels used | Ego signal | Notes |
|---|---|---|---|---|
| **PIE** | Primary train/eval; Stage-1 pretraining | Crossing action, intention prob., walking/standing, looking | **GPS speed (~12.5 Hz)**; OBD is ~1.6 Hz and is **not used** | Official train/val/test sets; split by pedestrian |
| **JAAD** (beh, all) | Eval + cross-dataset; Stage-1 pretraining | Crossing, walking, looking | Categorical vehicle actions only, mapped to a coarse plan | Coarse ego plan; report separately |
| **PSI 2.0** | Eval: intent *distributions*, continuous intent; pretraining | Multi-annotator intent + reasoning | Check telemetry availability | First video-encoder baselines on PSI 2.0 |
| **IDD-PeD** | Cross-dataset generalisation (zero-shot and few-shot) | Crossing intent and behaviour attributes | OBD at 10 Hz | Unstructured traffic; check access and licence |
| **TITAN** | Stage-1 pretraining only (unlabelled for crossing) | — (action labels optional for probing) | Ego-motion labels available | Adds pedestrian dynamics data |
| **Synthetic (CARLA or ARCANE-PedSynth + controllable ego)** | Counterfactual ground truth (E6) | Known pedestrian decision under each ego plan | Exact | Pedestrians driven by a gap-acceptance / evidence-accumulation model, with an injected hidden intent variable |

**Stage-1 pretraining pool:** every annotated pedestrian track in the PIE, JAAD, TITAN, IDD-PeD and PSI **train** splits, including pedestrians irrelevant to crossing. No crossing labels are used. **Test pedestrians of every dataset are excluded** from pretraining.

---

## 2. Preprocessing (shared)
1. **Crops.** Pedestrian clip (scale-normalised, fixed per-track scale) and context clip (4× box), 224².
2. **Background stabilisation.** Per-frame homography (ORB + RANSAC on background, pedestrian and vehicles masked), applied to both clips. Report the homography failure rate; fall back to scale-normalised-only on failures.
3. **Segments.** 16 frames, stride 8.
4. **Feature cache.** Frozen V-JEPA 2.1-L (fp16, cosine check against fp32), with patch tokens pooled to 8 per clip. Also cache alternatives for ablations: V-JEPA 2-L, VideoMAE v2-L, DINOv3-L (per-frame CLS mean).
5. **Ego plan.** GPS speed → smoothed speed and acceleration at segment rate. Validate GPS vs. video lag on 30 clips; the method is road-plane homography speed cross-correlation.
6. **Labels per evaluation window.** Crossing action; walking/looking (last 8 frames); transition tags; TTE; time-to-track-end; box height; occlusion.

---

## 3. Models

### 3.1 LIA-JEPA variants
| Variant | Description |
|---|---|
| **LIA-JEPA (full)** | As in `idea.md` §4 (v2); K = 4, H = 6, joint type–plan FiLM in the predictor only, plan dropout 0.25; Stage 1 → Stage 2 (κ only) |
| LIA-JEPA-additive | v1 conditioning: type token + plan FiLM applied separately (A15) |
| LIA-JEPA S2-ft | Stage 2 also fine-tunes $Q_\phi$ (low learning rate) |
| LIA-JEPA + $\mathcal{L}_{\text{inv}}$ | Adds adversarial ego-removal on the posterior features |
| LIA-JEPA-LoRA | LoRA (r = 8) on the last 4 backbone blocks during Stage 1 (only if a GPU budget allows) |

### 3.2 Baselines
| Group | Baseline | Purpose |
|---|---|---|
| Classic PID | PCPA (C3D + GRUs + speed), SingleRNN | Standard reference |
| Shortcut probes | Box-only transformer (Achaji'22), speed-only GRU, box + speed | Quantify shortcuts |
| Skeleton | PedGraph+ (or a re-implementation) | Pose family |
| Debiased | LIM (Chen'25) re-implementation | Speed-removal comparison |
| Recent fusion | ACIT / PIT / TrajFusionNet, if code is available | State of the art |
| **Frozen-feature (same backbone)** | (a) V-JEPA 2.1 + linear probe on present features; (b) V-JEPA 2.1 + supervised temporal transformer head with **matched trainable parameters (~14M)**, with and without ego speed as input | Isolates "world-model training" from "good features" |
| Multimodal future (box space) | SGNet / BiTraP-style goal-conditioned box forecaster + crossing readout | Is *latent* future better than *box* future? |
| **Outcome modes (closest prior)** | *Where Will They Go?* MTP (mode-aware CVAE, crossing/non-crossing modes) on BiTraP, + crossing readout from mode probabilities. Re-implement if code is unavailable | Do response types and the latent world model beat outcome modes? **Mandatory** |
| **Unsupervised crossing (prior)** | (a) UnPIE (Scaccia'25), from code or a re-implementation; (b) UnPIE-style weighted kNN on **present frozen V-JEPA features** (no predictive training) | Does the *predictive* objective add anything over clustering? Used in E7 and B4 |
| Low-label (prior) | Riaz'25 synthetic-to-real self-labelling, if code is available | Label-efficiency competitor (B4) |
| Future-aided supervised | PedCMT (box futures) or MTMGN (pose futures), whichever has usable code | Supervised future prediction vs. self-supervised latent futures (H1) |
| Ego-conditioned, no latent type | LIA predictor with plan input, K = 1, stochastic (dropout sampling); the 2608.21400-style design in our setting | Is the latent type needed for counterfactuals, or is plan conditioning enough? |
| Pixel future (optional) | Chaabane'20-style future-frame classifier | Historical comparison; drop if code is unavailable |
| VLM (optional) | Qwen2.5-VL-7B zero-shot | Reference only |

All baselines are trained under one protocol (§4.1) with identical splits, windows, validation-based selection and 5 seeds. Never compare against numbers reported in other papers.

---

## 4. Benchmarks and metrics

### 4.1 B1: Standard (WACV'21 protocol)
- **Windows:** 16-frame observation, TTE 30–60 frames, overlap 0.6 (PIE) / 0.8 (JAAD).
- **Metrics:** AUC (primary), F1, accuracy, balanced accuracy, ECE, NLL.
- **Statistics:** 5 seeds; pedestrian-clustered bootstrap 95% CI (2,000 resamples); paired comparisons; Holm correction within tables.
- **Split robustness:** UnPIE drops from 0.78 AUC on the fixed split to 0.66–0.67 under 5-fold CV. So also report **video-level 5-fold CV on PIE** for LIA-JEPA, the matched head and the unsupervised baselines, with per-fold AUC and the worst fold.
- **LIA-JEPA:** run in **marginal** inference mode (learned null plan; constant-speed reported as a sensitivity check). Never the logged future.

### 4.2 B2: Leakage-controlled evaluation
Uses the infrastructure from the leakage project:
- phase-matched negatives (resolves the track-end confound);
- pre-reaction windows (ending before the ego deceleration onset from GPS), with TTE matching;
- **metric:** the drop from standard to leakage-controlled AUC, per model.
- **H3 test:** LIA-JEPA's drop < speed-fed baselines' drop (paired CI on the difference of drops).

### 4.3 B3: Cross-dataset generalisation
- **Directions:** train on PIE, test on JAAD-all, JAAD-beh and IDD-PeD (zero-shot); also IDD-PeD few-shot (10% labels).
- **Metric:** AUC drop relative to in-domain.
- **H7 test:** LIA-JEPA's drop < the supervised frozen-feature head's drop < classic PID's drop.

### 4.4 B4: Label efficiency
- Stage 2 / baseline training with 1%, 5%, 10%, 25% and 100% of PIE training pedestrians' crossing labels, with 5 random subsets per fraction.
- **Primary curve:** LIA-JEPA vs. frozen-feature supervised head vs. PCPA.
- **H2 test:** area under the label-efficiency curve, plus the gap at 10%.

### 4.5 B5: Early anticipation and streaming
- AUC vs. TTE in 0.5 s bins from 0.5 to 3.0 s.
- **Streaming alarm:** p(cross) > θ for k = 8 consecutive frames; θ calibrated on **validation** streams for false-alarm rates of 0.5, 1 and 2 per minute.
- **Metrics:** anticipation gain vs. the logged driver's deceleration onset (GPS-based, pedestrian-attributed subset); actionable recall.

### 4.6 B6: Distributional intent (PSI 2.0)
- KL divergence and Brier score between the predicted p(cross) and the **annotator intent distribution**.
- Correlation of the mode posterior's entropy with annotator disagreement.
- Continuous (frame-level) intent tracking error.

### 4.7 B7: Latent world-model quality
- **Future-latent error:** $\min_k \|\hat s^{(k)} - \bar s\|$ per horizon, against **copy-last**, **constant-velocity-in-latent** and **single-mode** predictors.
- **Decodability of predicted futures:** linear probes from $\hat s^{(k^\star)}_{t+h}$ to the future box position, future walking/standing and future on-road status. Compared with probes on the true future latents (an upper bound) and on the present (a lower bound).

---

## 5. Experiments

### E1 — Main results (B1, B2, B3)
LIA-JEPA vs. all baselines on PIE and JAAD standard, leakage-controlled and cross-dataset. This produces the headline table.

### E2 — Does imagination help? (H1)
Matched-capacity comparison on the same frozen features:
- (a) present-only supervised head;
- (b) LIA-JEPA without a predictor (posterior + readout only);
- (c) full LIA-JEPA;
- (d) LIA-JEPA with readout on present + predicted.

Under B1 and B4.

### E3 — Label efficiency (H2): B4 curves for all main models.

### E4 — Leakage resistance (H3)
- B2 for: LIA-JEPA; LIA-JEPA-*leaky* (ego speed fed to the encoder and posterior); frozen head ± speed; PCPA; LIM.
- Also an **ego-decodability probe**: linear probe from the posterior features $h_Q$ and from $\pi$ to "ego decelerating in this window". It should be at or near chance for LIA-JEPA.

### E5 — Explaining away (H4)
Compare:
- (i) the full model (ego in the predictor);
- (ii) no ego conditioning at all;
- (iii) ego in both encoder and predictor;
- (iv) the full model + $\mathcal{L}_{\text{inv}}$.

Measure:
- ego-decodability from $\pi$;
- mutual information between the mode and future ego deceleration;
- counterfactual consistency (E6);
- B1 and B2 performance.

**Prediction:** (i) has lower ego-decodability than (ii)/(iii), at similar or better B2 performance.

### E6 — Counterfactual validity (H5)
**Simulation (ground truth available):**
- Pedestrian agents with a hidden intent variable and a gap-acceptance rule respond to ego plans. The ego plan is randomised, so overlap is guaranteed.
- Train LIA-JEPA on simulated logs **where the ego driver reacts to the hidden intent** (confounded logging policy). Test against the true $p(\text{cross} \mid \text{intent}, \text{do}(\mathbf{a}))$.
- **Compare:** LIA-JEPA vs. a discriminative model with ego speed input vs. a conditional model without the posterior/predictor separation.
- **Metrics:**
  - error in counterfactual crossing probability;
  - correct sign of the yield-vs-maintain effect;
  - calibration.
- **Vary confounding strength:** how strongly the logging driver's reaction depends on the hidden intent.

**Real data (consistency only):**
- **Monotonicity:** the share of eligible tracks with p(cross | yield) ≥ p(cross | maintain), and monotonicity across deceleration levels.
- **Behavioural priors:** the effect grows with time gap and approach speed, consistent with gap-acceptance studies.
- **Overlap-restricted check:** on tracks where similar pedestrian states saw different logged ego behaviour (propensity overlap), compare the predicted contrast with the observed contrast.

**Wording:** on real data the result is "consistent with", never "identified".

### E7 — Emergent intent modes (H6)
- After Stage 1 only (no labels): AUROC of crossing from $\pi$ (best single mode, and a linear map from $\pi$ with ≤ 1% labels); walking/standing and looking from $\pi$.
- **Against clustering baselines at the same label budget:** UnPIE, and kNN on present frozen V-JEPA features. Also kNN on the adapter features $h_Q$, to see whether predictive training reorganises the space.
- Mode semantics: per-mode average future box trajectory, future walking share, on-road share; qualitative clips.
- K sweep (2 / 4 / 8): mode usage, emergent AUROC, B1.

### E8 — Surprise and intent change (H8)
- Online surprise $e_t$ aligned to walking↔standing transitions and crossing onsets (event-triggered averages).
- AUROC of $e_t$ for "transition within the next 0.5 s".
- Comparison with the surprise of a single-mode predictor.

### E11 — Response types and yield sensitivity (H9)
- **Response curves** $\rho_k(\mathbf{a})$ over the deceleration grid {0, 1, 2, 3} m/s², per active type. Report each type's slope.
- **Heterogeneity test:** the spread (SD) of per-type slopes vs. a null built by refitting κ with plans permuted across tracks (200 permutations).
- **Is $Y$ informative beyond $p(\text{cross})$?**
  - *Simulation:* correlation of predicted $Y$ with the true $p(\text{cross}\mid do(\text{yield})) - p(\text{cross}\mid do(\text{maintain}))$, partialling out marginal $p(\text{cross})$.
  - *Real data:* in propensity-overlap strata, do high-$Y$ pedestrians show a larger observed crossing contrast between logged yield and non-yield episodes?
- **Comparison:** the same analyses for LIA-JEPA-additive, the outcome-mode baseline (MTP + plan input), and the ego-conditioned no-type model.
- **Prediction:** joint conditioning gives heterogeneous slopes; the additive and outcome-mode variants give near-uniform slopes.

### E9 — Distributional intent on PSI 2.0 (B6)

### E10 — Streaming and anticipation (B5)
LIA-JEPA in streaming mode vs. baselines run as sliding windows: anticipation gain, actionable recall, false alarms per minute.

---

## 6. Ablations
| ID | Ablation | Question |
|---|---|---|
| A1 | No predictor (posterior + readout only) | Is the world model needed? (= E2b) |
| A2 | Predictor without ego conditioning | Role of the action channel (= E5-ii) |
| A3 | Ego in the encoder too (leaky) | Does structural separation matter? (= E5-iii) |
| A4 | K ∈ {1, 2, 4, 8} | Multimodality; K = 1 removes the intent latent |
| A5 | Horizon H ∈ {2, 4, 6, 9} segments | How far ahead to imagine |
| A6 | Past context T_p ∈ {1, 2, 4} segments | WACV-equivalent (1) vs. longer history |
| A7 | Backbone: V-JEPA 2.1-L / V-JEPA 2-L / VideoMAE v2-L / DINOv3-L | Predictive vs. reconstructive vs. image SSL |
| A8 | Inputs: pedestrian clip only / + context / + box | Which streams matter |
| A9 | Stabilisation on/off | Ego-motion leakage through pixels |
| A10 | Pretraining pool: PIE-only / PIE+JAAD / all datasets | Data scale |
| A11 | Target: EMA latent / frozen backbone latent (no adapter) / future box only | Is latent prediction the key? |
| A12 | Readout κ on predicted futures vs. on π alone vs. on present + π | Where the intent signal lives |
| A13 | Frozen vs. LoRA backbone | Adaptation value (if budget allows) |
| A14 | WTA + CE posterior vs. a CVAE-style latent (Gaussian or categorical z + prior–posterior KL) | Mode-learning mechanism; checks the multimodality-suppression issue raised by *Where Will They Go?* |
| A15 | Joint type–plan FiLM vs. additive (type token + plan FiLM) | Is joint conditioning needed for heterogeneous responses (H9)? |
| A16 | Plan dropout 0 / 0.25 / 0.5; null-plan vs. constant-speed marginal | Marginal inference quality; plan explanatory gain $G_a$ |
| A17 | Same architecture, targets = future box trajectory (no latent) | Latent world model vs. box-space version of the same design; the direct contrast with MTP |

---

## 7. Statistics and pre-registration
- **Unit of resampling:** the pedestrian, nested within video. Never the window.
- **CIs:** pedestrian-clustered bootstrap (2,000 resamples). Paired tests on identical pedestrians. Holm correction within tables.
- **Seeds:** 5 for all trained models, 3 for the ablations.
- **Primary endpoints (pre-specified):**
  1. B1 PIE AUC: LIA-JEPA vs. the matched frozen-feature supervised head (non-inferiority margin 0.01, superiority tested secondarily);
  2. B4 gap at 10% labels;
  3. B2 drop difference vs. speed-fed baselines;
  4. E6 simulated counterfactual error vs. the discriminative baseline;
  5. B1 PIE AUC: LIA-JEPA vs. the *Where Will They Go?* MTP outcome-mode baseline.
- Everything else is secondary.
- `config.json` freezes the architecture defaults, splits, windows, metrics and primary endpoints before test evaluation. Deviations are logged in `deviations.md`.

---

## 8. Compute (T4 / Kaggle 2×T4; estimates)
| Block | GPU-h |
|---|---|
| Crops + stabilisation (local CPU/GPU) | — (local) |
| Feature caching: V-JEPA 2.1-L for all datasets (PIE ~90k segments; JAAD; TITAN; IDD-PeD; PSI) | 8–14 |
| Alternative backbones for A7 (PIE only) | 4–6 |
| Stage 1 pretraining (cached tokens; ~14M parameters) × 3 seeds | 4–8 |
| Stage 2 + label-efficiency sweeps | 2–4 |
| Baselines (PCPA, LIM, PedGraph+, frozen heads, box forecaster) × 5 seeds | 15–25 |
| Ablations (A1–A14, 3 seeds, cached) | 8–15 |
| Simulation data generation (CPU) + E6 training | 2–4 |
| **Total** | **~45–75 GPU-h** |

---

## 9. Timeline (after a positive pilot)
| Week | Work |
|---|---|
| 1 | Novelty check; full preprocessing (crops, stabilisation, GPS validation); feature caching |
| 2 | Stage 1 on the full pretraining pool; B7 world-model quality |
| 3 | E1/E2 main results; baselines |
| 4 | E3 label efficiency, E4 leakage, E5 explaining away |
| 5 | E6 simulation and real-data counterfactual checks |
| 6 | E7 modes, E8 surprise, E9 PSI, E10 streaming |
| 7 | Ablations |
| 8–9 | Writing |

---

## 10. Outputs
```
novelty_check.md
data/          windows, segments, labels, ego plans (GPS), stabilisation logs
features/      vjepa21L/ (+ alternates) cached tokens
models/        lia_jepa_stage1_seed*.pt, stage2 readouts, baselines
results/       b1_standard.csv, b2_leakage.csv, b3_crossdataset.csv, b4_label_eff.csv,
               b5_anticipation.csv, b6_psi.csv, b7_worldmodel.csv, e5_explaining_away.csv,
               e6_counterfactual_sim.csv, e6_counterfactual_real.csv, e7_modes.csv, e8_surprise.csv,
               ablations.csv
plots/         label-efficiency curves, leakage drops, mode visualisations, surprise traces,
               counterfactual curves
config.json, deviations.md
```
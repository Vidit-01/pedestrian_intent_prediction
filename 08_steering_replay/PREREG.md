# PREREG.md: predictions written before each stage is run

Rules: each stage's section is written and saved **before** its code runs. Results are then reported against it in the "Result" subsection, which is added afterwards and marked with the time it was added. Predictions are not edited after results are seen. Deviations go in the stage's "Deviations" list.

Compute actually used: local **NVIDIA RTX 3050 Laptop GPU, 6 GB** (Windows 11, torch 2.9.0+cu126, transformers 4.57.1), not the T4 named in the task. Deviations that follow from this are listed per stage.

---

## Stage 1: toy reproduction (`code/toy_confound_replay.py`)

Written 2026-12-04, before the script existed.

**Goal.** Rebuild the trained-transformer experiment in `docs/04_EVIDENCE_SO_FAR.md` §1.1 from its written description alone, and check that the confound sweep comes out the same.

**Design (fixed in advance; from 04 §1.1).**
- 2-layer pre-LN causal transformer, d = 64, 4 heads, MLP 4d, trained from scratch, 1,500 Adam steps, batch 512, seeds 0, 1, 2.
- 8-token sequences. Position 2: subject noun, singular or plural (z). Position 4: adjective from family A or B (w). Position 7: QUERY token. Other positions: random filler tokens. Target at position 7: VERB_PL if z = 1, else VERB_SG. w is independent of z in training and plays no part in the target.
- Steering site: residual stream at the input to block 2, all 8 tokens edited. Field M = per-token difference of class means.
- Native evaluator: logit(VERB_PL) − logit(VERB_SG) at position 7. Evaluation set Q: fresh balanced sample (z, w independent).
- μ_z: balanced set, z = 1 minus z = 0. μ_w balanced: z-stratified w difference. μ_w confounded: w difference in a set with P(w = z) = p.
- Sweep p ∈ {0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0} × 3 seeds = 21 points. Realised imbalance δ = P(z=1 | w=1) − P(z=1 | w=0) in each construction set.
- Ratio = e(μ_w confounded) / e(μ_z), first order (Σ_t ⟨ḡ_t, M_t⟩) and actual edit at α = 1.

**Predictions.**
| ID | Quantity | Prediction | Reference (`results/toy/confound_sweep.csv`) |
|---|---|---|---|
| P1.1 | Native accuracy | ≥ 0.99, every seed | 1.000 |
| P1.2 | **Gate:** OLS slope of first-order ratio on δ (21 points) | **within 0.05 of 1.0** | 0.9995 |
| P1.3 | Intercept of the same fit | within ±0.03 of 0 | −0.0036 |
| P1.4 | Max |ratio − δ|, first order | < 0.05 | 0.0129 |
| P1.5 | Actual edit at α = 1 | departs from the line by more than first order (S-shape; max deviation > 0.05) | 0.17 |
| P1.6 | Decomposition at p = 0.85: e(μ_w conf) vs e(μ_w bal) + δ·e(μ_z), native, first order | median relative error < 5% | 1.4–3.4% |
| P1.7 | Balanced μ_w on the native output | |effect| < 0.2, while μ_z moves it by > 5 | −0.02 vs 13.0 |
| P1.8 | Balanced μ_w on a post-hoc w-probe | moves it by ≥ 50% of the probe's observational contrast | 3.6–4.8 vs 4.0–4.8 |

**Gate.** P1.2. If it fails, stop and write a report. The exact numbers will not match the reference (different random draws and unstated details such as vocabulary size and filler distribution); the comparison is of the fitted line, not the individual points.

**Unstated details I am choosing:** vocabulary of 16 filler tokens, 8 singular and 8 matching plural nouns, 8 adjectives per family; learning rate 1e-3; construction sets of 4,000 sequences; evaluation set Q of 2,000; w-probe = logistic regression on the mean-pooled final residual (after the final LayerNorm), trained on 4,000 fresh balanced sequences.

### Result (Stage 1). Added 2026-12-04 after the run. Run folder: `runs/2026-12-04_toy/`

| ID | Prediction | Observed | Verdict |
|---|---|---|---|
| P1.1 | native acc ≥ 0.99 | 1.000, 1.000, 1.000 | pass |
| **P1.2 (gate)** | slope within 0.05 of 1 | **1.0012** (reference 0.9995) | **pass** |
| P1.3 | intercept within ±0.03 | −0.0114 (reference −0.0036) | pass |
| P1.4 | max \|ratio − δ\| < 0.05 | 0.026 (reference 0.013) | pass |
| P1.5 | α = 1 bends away, max dev > 0.05 | slope 1.102, intercept −0.073, max dev 0.156 (reference 0.172) | pass |
| P1.6 | decomposition median rel. err < 5% (first order) | native 1.0%, w-probe 0.6%, z-probe 0.2%. At α = 1: 6.0% / 7.5% / 9.5% | pass |
| P1.7 | balanced μ_w on native \|e\| < 0.2; μ_z > 5 | −0.063, −0.046, −0.104 vs 10.5, 11.3, 10.7 | pass |
| P1.8 | balanced μ_w on w-probe ≥ 50% of its contrast | 5.47 / 5.85 / 5.52 vs contrast 5.63 / 6.12 / 6.13 (90–97%) | pass |

Also, not preregistered: first-order ρ was 0.16–0.28 (native, μ_z), 0.46–0.64 (z-probe) and 0.95–0.99 (w-probe), close to the 04 values (0.21, 0.58, 0.965).

**Gate passed.** The experiment rebuilt from the written description gives the same line. Differences from the reference: the w-probe is more accurate here (0.96–0.99 vs 0.94–0.97), and the max deviation is about 2× the reference because the construction sets are smaller (4,000), so δ and M are noisier.

---

## Stage 2: Stage 0 on PIE (CLIP ViT-B/16, block 8)

Written 2026-12-04, after the user confirmed paths and conventions and **before** any Stage 0 analysis code ran. Run folder: `runs/2026-12-04_stage0/`.

**Inputs (confirmed by the user).**
- Tokens: `Activation Steering Pilot/activation_steering_pilot/revision2/artifacts/features.npz`, with keys block8, final and roi_json.
- Rows: `revision2/data_audit/revision2_manifest.csv`, ordered as `r3_core.load_rows` orders it, with the id assert. Train 647, val 180, test 291.
- A derived `meta.csv` goes into the run folder.
- Fields are built from train rows only. Gradients are evaluated on val. **Test rows are never read for analysis:** no features, gradients or scores are computed on them. Their ROI lists and labels are read only because the cache file and the manifest contain them.

**Conventions (confirmed).**
- Start layer: HF `encoder.layers[8:]` (`--start-layer 8`).
- Pooling: `post_layernorm` on every token, then the mean over that sample's ROI patch tokens (roi + 1). No CLS, no projection. This is the `roi_mean` pool.
- Edits: that sample's ROI patch tokens only (`roi` edit mask). The ROI lists have no duplicate indices, 48–96 tokens each.
- Main readouts: R3's own models.
  - L = `logistic_boot_1`, from `r3_core.build_heads` on the cached final features.
  - M = `fit_mlp`, seed 3401, chosen on val AUROC.
  - Both are differentiated through `torch_score_fn`.
  - The audit script's freshly trained Rashomon readouts are a secondary analysis only.
- First-order analysis is **uncapped**: e(M) = E_val[Σ_{t∈ROI} ⟨∂F/∂h_t, M⟩], with gradients in fp32.
  - Actual-edit checks use cap OFF and small α.
  - The R2 10% cap appears only in the S0.2 side note. For a unit-norm direction the capped per-token magnitude min(m, 0.1‖h_t‖) does not depend on the direction, so the capped first-order effect is Σ_t c_t⟨g_t, v⟩.
- Confounds (primary, binary, as in R3's probes):
  - action: walking = 1
  - box: log area ≥ train median
  - vertical: y-centre above the train median in the image, i.e. upper = 1, the same as R3's `upper_y`
  - context: four-way = 1
- Confounds (sensitivity analysis): log area and y-centre/1080 as continuous variables.
- R2 directions audited, with built_on = 'all': v (make_pairs, caliper 0.5), v_s, v_w, d_action_r2, d_context_r2.

**Definitions fixed in advance.**
- μ_c: the raw intention field, i.e. the train class-mean difference (label 1 − label 0) of block-8 ROI-mean tokens.
- M_z: the raw field of confound z on train.
- δ_z = E[z | c=1] − E[z | c=0] on train.
- Adjusted field β_c: OLS of the ROI mean on [1, c, z_action, z_box, z_vertical, z_context] over train. The identity M_c = β_c + Σ_z δ_z β_z holds exactly.
- Also reported: a stratified adjusted field, the cell-size-weighted mean of within-cell class differences over the 16 confound cells that contain both classes.
- Interaction field for z: (class difference within z = 1) − (class difference within z = 0). Its norm is compared with ‖μ_c‖, and flagged if the ratio exceeds 0.30.
  - Because these fields are differences of small-cell means, sampling noise alone inflates their norms. Each norm is therefore also compared with a permutation null: c is shuffled within each z stratum, 200 times.
- ρ_F (primary) = e_F(μ_c) / Δ_val(F), where Δ_val(F) = E_val[F | c=1] − E_val[F | c=0].
  - Gradients are on val. The margin is on val because the readouts were fitted on train, which inflates the train margin.
  - Δ_train(F) is reported as an alternative denominator.
  - Uncertainty: a video-clustered bootstrap over the 9 val videos, B = 2,000. Each replicate recomputes the gradient mean and the margin.
- Confound share = Σ_z δ_z e(β_z) / e(μ_c).

**Predictions.**
| ID | Quantity | Prediction |
|---|---|---|
| P2.0a | Reproduction, fp16 model, batch 4 aligned to the cache's batches | max abs error on ROI-pooled features ≤ 1e-4 (I expect bit-exact for the 822 train/val rows in batches the cache used unchanged). **Gate** |
| P2.0b | Reproduction, fp32 | fails 1e-4 on features (expect ~1e-3–1e-2); max logit error ~3e-3–1e-2 |
| P2.1 | ρ_L, ρ_M (S0.1) | positive, between 0.1 and 0.7; point guess 0.35 for both. Lower than the toy probes (0.46–0.99), because part of the intention contrast in the final ROI pool comes from tokens outside the edited ROI and from blocks 9–12 |
| P2.1s | Stability of ρ (kill criterion "wildly unstable") | stable: the bootstrap 95% CI for ρ_L and ρ_M is within a factor of 2.5 (upper/lower), the sign never flips, and the Rashomon-set ρ has IQR/median < 0.5. If this fails, instability becomes the finding |
| P2.2 | S0.2: predict R3's val effect of v (E_L 0.4217, E_M 0.5436, from `revision3/artifacts/dev_val`; the test-split 0.385/0.510 are not recomputed) from capped first order, without running the edit | within 20% for both. **Kill if > 50%** |
| P2.2b | Theory-only S0.2: m_eff · ρ_pairs · Δ_pairs(F)/‖μ_pairs‖ with ρ_pairs := ρ_F from P2.1 (no v-specific gradient) | within 50% (weaker; token heterogeneity and differing ρ between fields) |
| P2.3 | Box-size positive control (S0.3): ρ with the box label as c | larger than intention ρ; ≥ 0.5 |
| P2.4a | Theorem 1 identity on PIE (first order) | holds to float precision (algebraic) |
| P2.4b | Sum of confound terms Σ δ_z e(β_z) | non-zero; \|share\| between 0.10 and 0.60 of e(μ_c), for both L and M |
| P2.4c | Largest single \|δ_z e(β_z)\| term | **my prediction: action** (walking is strongly tied to crossing, and the action field moves L by +0.14 in R3 A4). **User's prior: vertical position** (cos −0.62). Both are recorded and the data decide |
| P2.4d | Does the adjusted field still move the readouts? | yes: e(β_c) > 0 with the bootstrap CI excluding 0 for L and M, and e(β_c)/e(μ_c) between 0.5 and 1.5 |
| P2.4e | Actual edit, cap OFF, small scale s (‖s μ_c‖ = 0.05 · token_norm): e(μ_c) vs e(β_c) + Σ δ_z e(β_z) | relative error < 10% |
| P2.4f | Interaction fields | at least one raw ratio > 0.30 (flag), but within the permutation null's 95th percentile for most confounds, i.e. noise rather than real non-additivity. Recorded as the main threat to the adjusted-field reading |
| P2.5 | Continuous-confound sensitivity | same sign for the total confound term; same largest term as the binary coding |
| P2.6 | Secondary Rashomon set (audit script) | gradient geometry not near-identical (median cos < 0.9); identity ratio ⟨g_k, μ_val⟩ / margin_k with median between 0.1 and 0.8 |

**Stop rules.** The run stops and a report is written if:
- P2.0a fails, i.e. no precision reaches ≤ 1e-4 on features and the max logit error is > 2e-3. The error distribution is then shown.
- P2.2 misses by more than 50%.

**Deviations known in advance.** Hardware is an RTX 3050 6 GB, not a T4. The S0.2 target is R3's val number, because the quoted test numbers would require touching test.

### Result (Stage 2). Added 2026-12-04 after the runs. Run folder: `runs/2026-12-04_stage0/`

| ID | Prediction | Observed | Verdict |
|---|---|---|---|
| **P2.0a (gate)** | fp16, batch 4 aligned: features ≤ 1e-4 | **bit-exact on all 827 train+val rows** (final tokens and pooled features, error 0.0) | **pass** (see deviation D2) |
| P2.0b | fp32 fails 1e-4; logit error ~3e-3–1e-2 | max feature error 4.0e-3; max logit error L 4.5e-3, M 9.2e-3 | pass |
| P2.1 | ρ_L, ρ_M ∈ [0.1, 0.7], guess 0.35 | ρ_L = **0.240** [0.182, 0.368]; ρ_M = **0.226** [0.173, 0.334] | pass (point guess too high) |
| P2.1s | stable: CI ratio < 2.5, no sign flip, Rashomon IQR/median < 0.5 | CI ratio 2.02 / 1.93 ✓; 0 sign flips ✓; Rashomon (8 readouts, audit-script ρ) median 0.101, range 0.060–0.151, **IQR/median 0.64** ✗ | **fail (1 of 3 components)** |
| **P2.2 (kill if > 50%)** | capped first order within 20% of R3 val E_v | L: 0.4375 vs 0.4217 (**+3.7%**); M: 0.5452 vs 0.5436 (**+0.3%**) | **pass** |
| P2.2b | theory-only within 50% | L +119%, M +272% | **fail** |
| P2.3 | box control: ρ > intention ρ and ≥ 0.5 | area probe ρ_box = 0.335 (> 0.24, but < 0.5) | **fail** (half) |
| P2.4a | identity exact | residual ≈ 1e-15 | pass |
| P2.4b | confound share ∈ [0.10, 0.60] | L **0.183** [0.161, 0.202]; M **0.121** [0.101, 0.138] | pass |
| P2.4c | largest term: action (mine) / vertical (user's) | **context** for L and M, under both codings (δ_context = +0.51; term +0.080 L, +0.076 M). Action δ = −0.03, so its term is ≈ 0. Vertical δ = +0.26, but e_L(β_vertical) = 0.003 | **fail (both priors)** |
| P2.4d | adjusted field still moves readouts; adj/raw ∈ [0.5, 1.5] | e(β_c) L 0.414 [0.381, 0.449], M 0.633 [0.591, 0.677]; adj/raw 0.82 / 0.88. Stratified field gives 0.81 / 0.87 | pass |
| P2.4e | actual cap-OFF additivity error < 10% | +0.12% (L), −0.29% (M); central difference ±0.03%. actual/first order 0.977 / 0.983 | pass |
| P2.4f | some raw interaction ratios > 0.30, but within the permutation null | all four flagged (0.75–1.40), all within the null (p = 0.31–0.82; null medians 0.95–1.74) | pass as predicted. Caveat: this test cannot detect interactions smaller than ‖μ_c‖ |
| P2.5 | continuous coding: same sign, same largest term | share 0.175 / 0.110; largest = context | pass |
| P2.6 | geometry median cos < 0.9; identity ratio median ∈ [0.1, 0.8] | eps 0.01 kept only 2 same-data readouts, cos 0.96 ✗ (the script's Prop-3 power flag); identity median 0.101 ✓; cross-fold cos 0.31 | **fail (geometry)** |

**Stop rule.** The P2.1s stability rule was written as the operational version of 05's pivot criterion "ρ on CLIP is wildly unstable", and it failed on one component. Under the task rules, work stops here with a report: `runs/2026-12-04_stage0/STAGE0_REPORT.md`. E2 and E3 were **not** started.
- The spread comes from readouts trained on different data folds: fold-A MLPs 0.060–0.062, fold-B 0.121–0.151, whole-train 0.090–0.111.
- ρ also halves when the train margin replaces the val margin (0.119 / 0.089).
- The S0.2 gate itself passed.

**Deviations.**
- D1: `revision2/data_audit/revision2_manifest.csv` does not exist on disk. The same ordering rule was applied to the locked `revision2/revision2_manifest.csv`, whose role identities R3 asserts are equal. Alignment was verified against the ids stored in `features.npz`.
- D2: the first reproduction run (v1, kept as `repro_check_v1_gpu_fp16_pooling.json`) failed.
  - Its max feature error was 1.95e-3, with 33 rows off by fp16 ulps. Its max logit error was 1.46e-3 for L and 3.05e-3 for M.
  - A diagnostic showed the downstream tokens were bit-exact. The difference came from my pooling, an fp16 GPU mean, rather than R3's numpy `roi_pool`. v2 uses R3's pooling.
  - The last batch (824–826) is padded with a copy of row 823 instead of its test neighbour 827.
- D3: P2.2b used Δ_pairs on train with ρ from the val margin. With ρ on the train margin as well, the theory-only prediction gives +9% (L) and +46% (M). This is exploratory and was not preregistered.

**User decision (2026-12-04, after the stop report).** Option 1: the P2.1s failure is a confirmed prediction failure, not a blocker. The claim kept is "gradient first-order effects predict steering; Theorem 1 decomposes them". Margin prediction stays demoted, as in docs/02. Next: Stage 2b (speed confound), then E2, then E3.

---

## Stage 2b: ego-vehicle speed as a 5th confound (CPU only, train/val only)

Written 2026-12-04, **before** any OBD speed value was read. Run folder: `runs/2026-12-04_stage0b_speed/`. Code: `code/pie_stage0b_speed.py`.

**Inputs.**
- PIE vehicle annotations `annotations_vehicle/setXX/video_XXXX_obd.xml` (per-frame `OBD_speed`, km/h) and `annotations_attributes` (`exp_start_point`, `critical_point`), from the PIE repo copy at `Final/pilot/data_pie/repo/annotations/`.
- Only the 827 train+val rows are looked up; the test rows' speeds are never read.
- Gradients are reused from Stage 0 (`runs/2026-12-04_stage0/val_grads.npz`, fp32, uncapped, val) and fields are rebuilt on train from the cached block-8 tokens. No GPU, no new forward passes.

**Definitions fixed in advance.**
- The model sees one frame per track: the anchor = `critical_point − 30` (R2's `audit_pie.py` rule, with its fallbacks). PIE's annotation window for the track is `[exp_start_point, critical_point]`.
- **speed (primary):** mean OBD_speed over frames `[exp_start_point, anchor]` inclusive, i.e. the observation window up to the image the model sees, with no frames after the anchor.
  - Sensitivity 1: the full window `[exp_start_point, critical_point]`. This includes up to 30 frames after the image, which is where driver reaction would be largest.
  - Sensitivity 2: speed at the anchor frame alone.
- **Binary (primary):** speed > train median = 1 (faster). **Continuous (sensitivity):** km/h.
- Alignment check: for every row, the attributes file must give the row's `intention_prob`, and the row's `frame_id` must lie in `[exp_start_point, critical_point]`. Mismatches are counted and reported.
- Analysis: the Stage 0 OLS decomposition with 5 confounds, [1, c, action, box, vertical, context, speed], on train; e(·) with the Stage 0 val gradients for L and M; the same 2,000-replicate video bootstrap (seed 20261204). Reported: δ_speed, e(β_speed), its term, every term, total share, adjusted retention e(β_c)/e(μ_c), and the change in the context term from 4 to 5 confounds. Also the train correlation between speed and context. The 5-confound stratified field (32 cells) is reported only as a check.

**Predictions.**
| ID | Quantity | Prediction |
|---|---|---|
| P2b.1 | δ_speed (binary, primary window) | negative: ego vehicle slower for crossers. Between −0.40 and −0.05 |
| P2b.2 | Speed term share \|δ_speed e(β_speed)\| / e(μ_c) | **mine: < 0.05** for both L and M. A single frame carries little ego speed beyond what scene context already explains. **User's prior: non-trivial (≥ 0.05)**, from driver-reaction leakage. Both recorded; the data decide |
| P2b.3 | 5-confound total share; adjusted retention | share in [0.10, 0.30]; retention e(β_c)/e(μ_c) in [0.70, 0.90], CI excluding 0, for both L and M |
| P2b.4 | Largest term | still context |
| P2b.5 | Sensitivities (full window, anchor-only, continuous) | same sign of the speed term as primary; the full window gives a larger \|δ_speed\| than the primary window |

### Result (Stage 2b). Added 2026-12-04 after the run. Run folder: `runs/2026-12-04_stage0b_speed/`

Alignment: 827/827 train+val rows found in the PIE attributes, with matching `intention_prob`, and `frame_id` inside `[exp_start_point, critical_point]` for all of them. OBD coverage is 100% of window frames. 95.8% of anchors follow the `critical − 30` rule. The median observation window is 61 frames (about 2 s). Train mean speed: crossers 13.9 km/h, non-crossers 14.2 km/h (val: 20.6 vs 22.2).

| ID | Prediction | Observed | Verdict |
|---|---|---|---|
| P2b.1 | δ_speed ∈ [−0.40, −0.05] | **−0.040** (primary window). Full window −0.066; anchor frame −0.042 | **fail** (right sign, smaller than the predicted range) |
| P2b.2 | speed term share < 0.05 (mine) vs ≥ 0.05 (user's prior) | L **−0.4%** [−0.5, −0.3]; M **−0.7%** [−0.8, −0.6] | **pass (mine); user's prior not supported** |
| P2b.3 | 5-confound share ∈ [0.10, 0.30]; retention ∈ [0.70, 0.90], CI excludes 0 | share L 0.167 [0.147, 0.184], M **0.095** [0.078, 0.113]. Retention L 0.833, M **0.905**. e(β_c) CIs L [0.390, 0.457], M [0.611, 0.695] | **L pass, M fail** (just outside on both bounds) |
| P2b.4 | largest term = context | context for L and M, every coding (L +0.082, M +0.080) | pass |
| P2b.5 | same sign across sensitivities; full window \|δ\| > primary | speed term negative in all 5 variants (\|share\| ≤ 0.7%). \|δ\| full 0.066 > primary 0.040 (continuous: 0.62 > 0.36 km/h) | pass |

Notes (not preregistered):
- Speed is nearly uncorrelated with intention on train (r = −0.03) and with context (r = −0.005). It is strongly correlated with box size (r = −0.48 binary): near pedestrians are passed slowly.
- Adding speed therefore mostly takes from the **box** term (L +0.014 → +0.007; M +0.009 → −0.006), and the context term changes little (L 0.080 → 0.082; M 0.076 → 0.080).
- The 32-cell stratified field (18 cells usable, 66% coverage) retains 0.79 (L) and 0.85 (M).
- With 5 confounds, the adjusted intention field moves the box probe by −0.04 and the vertical probe by +0.04, both near zero as with 4.
- The driver-reaction leakage the user expected exists in the speed means (crossers −0.4 to −1.6 km/h), but it is small, and the speed field barely moves either intention readout.

---

## Stage 3: E2, LLM answer-letter sweep (Qwen2.5-1.5B-Instruct, fp16, SST-2)

Written 2026-12-04, **before** the model was loaded or any SST-2 prompt was scored. Run folder: `runs/2026-12-04_e2/`. Code: `code/e2_letter_sweep.py`. Hardware: local RTX 3050 6 GB.

**Task and prompt.**
- Qwen chat template with its default system prompt. User turn: `Review: "<sentence>"\n\nWhat is the sentiment of this review?\nA. <opt1>\nB. <opt2>\n\nAnswer with the letter only.`, then the generation prompt.
- Options are "positive" and "negative" in random order. The next-token logits of `A` and `B` are read at the last prompt position.
- **Native evaluators** (both read from that position):
  - F_AB = logit(A) − logit(B): the letter output.
  - F_sent = logit(letter of "positive") − logit(letter of "negative"): the behaviour output.
- **Evaluation set Q:** all 872 SST-2 validation sentences, with option order assigned so that the letter is exactly balanced within each sentiment. Q is used for the accuracy gate, gradients, margins and edits.
- **Contrast data:** from the SST-2 train split only. Sentences with ≥ 6 words, de-duplicated, none equal to a validation sentence. Both option orders are run for every contrast sentence.

**Fields (residual stream at the last prompt token; layers ℓ ∈ {8, 14, 20} of 28, i.e. `hidden_states[ℓ]`, the input to block ℓ+1).**
- c = sentiment (positive = 1); z = correct letter is A (= 1).
- **Pure fields from a balanced pool:** 1,500 train sentences (750 positive, 750 negative), each in both orders, so 3,000 rows with c ⟂ z exactly. OLS of h on [1, c, z] gives β_c (adjusted sentiment field) and β_z (letter field).
- **Confounded contrast sets:** from a disjoint pool of 3,000 train sentences (1,500 per sentiment). For δ ∈ {0, 0.25, 0.5, 0.75, 1} and R = 4 resamples:
  - draw 400 positive and 400 negative sentences;
  - give exactly round(400·(1+δ)/2) positives correct letter A, and exactly round(400·(1−δ)/2) negatives correct letter A;
  - field M^P(δ) = mean(h | positive) − mean(h | negative).
- 20 confounded fields per layer.
- **Theorem 1 prediction:** e(M^P(δ)) = e(β_c) + δ̂ e(β_z), with δ̂ the realised imbalance and e(M) = E_Q[⟨∂F/∂h_ℓ, M⟩] (first order; per-sample gradients on Q).

**Actual edits.**
- Add s_ℓ·M to `hidden_states[ℓ]` at the last prompt position only, through a forward hook. One fixed scale per layer: ‖s_ℓ β_c‖ = 0.05 × the median ‖h_ℓ‖ at that position on Q.
- Effect = central difference (F(+s) − F(−s))/2, averaged over Q.
- If running every edit on all 872 prompts would take more than 2 h on this GPU, a fixed random half of Q (436 prompts, drawn before any edit runs) is used for the edits, and first order is recomputed on the same half for the comparison.

**Predictions.**
| ID | Quantity | Prediction |
|---|---|---|
| **P3.0 (gate)** | Accuracy on Q (argmax of A vs B equals the correct letter) | ≥ 0.80. Expect about 0.90. Stop if below |
| P3.1 | Theorem-1 line, first order, per (layer, evaluator): observed e(M^P(δ)) vs e(β_c) + δ̂ e(β_z) over the 20 fields | max \|observed − predicted\| ≤ 0.15 × max(\|e(β_c)\|, \|e(β_z)\|) in each of the 6 (layer, evaluator) cells. For F_AB, OLS slope of observed on δ̂ within ±15% of e(β_z) |
| P3.2 | Which term carries which evaluator, with Q balanced | F_AB: \|e(β_c)\| < 0.1 \|e(β_z)\| (sentiment cancels across orders; the confounded field's F_AB effect is letter replay). F_sent: \|e(β_z)\| < 0.1 \|e(β_c)\|. So at δ = 1 the letter share of the F_AB effect is ≥ 0.9 |
| **P3.3 (05 kill test)** | R² of actual effect vs first-order prediction s_ℓ e(M) (= α ρ Δ_P(F)/‖μ‖ in 05's notation), pooled over 3 layers × 22 fields × 2 evaluators | ≥ 0.5 (**kill if < 0.5**). Expect ≥ 0.95, and ≥ 0.8 within each (layer, evaluator) cell where the effects vary (F_AB). Actual/first-order slope in [0.8, 1.2] |
| P3.4 | R² of actual effect vs the Theorem-1 decomposed prediction s_ℓ(e(β_c) + δ̂ e(β_z)), built only from the independent pool fields | ≥ 0.9 pooled |
| P3.5 | ρ by layer, F_sent: e(β_c^pool raw μ_c) / Δ_Q(F_sent) | positive at all 3 layers, between 0.02 and 1. Largest at layer 20 (closest to the output) |
| P3.6 | Interaction (letter × sentiment) in the balanced pool | \|I\| / ‖β_c‖ < 0.5, and e(I) small relative to e(β_c) on F_sent. Reported, not a gate |

**Stop rules.** P3.0 below 0.80 → stop and report. P3.3 R² < 0.5 → kill criterion hit; stop and report (05: retreat to a CLIP/PIE case-study paper).

### Stage 3 addition: two-point extrapolation (user request, 2026-12-04)

Written while E2 was running, **before any E2 output had been inspected**. No extra compute: it reuses the δ = 0 and δ = 1 contrast sets already in the run.

**Procedure.**
- For each cell (layer ∈ {8, 14, 20} × evaluator ∈ {F_AB, F_sent}), and separately for the first-order effect (`e_first_Q`) and the actual edit effect (`actual_central`):
  - ê_adj = mean over the 4 resamples of e(M^P(δ = 0));
  - ê_letter = mean over the 4 resamples of e(M^P(δ = 1)) − ê_adj. δ̂ is exactly 0 and 1 for these sets by construction.
  - Prediction for each δ ∈ {0.25, 0.5, 0.75} field: ê_adj + δ̂ · ê_letter.
- A script (`code/e2_twopoint.py`) reads only the δ ∈ {0, 1} rows. It writes the numerical predictions for every intermediate field into `runs/2026-12-04_e2/twopoint_predictions.csv` and appends a hash and summary of that file below **before** it reads the intermediate rows. Only then are they compared.
- Reported **separately from the full-sweep fit (P3.1–P3.4)**:
  - R² of observed vs predicted, pooled over the 6 cells × 12 intermediate fields, and per cell;
  - max |observed − predicted| per cell, raw and normalised by max(|ê_adj|, |ê_letter|).
- The actual-effect version uses the same scale s_ℓ, so it is directly comparable.

**Predictions.**
| ID | Quantity | Prediction |
|---|---|---|
| P3.7a | Pooled R², first order (72 intermediate fields × evaluators) | ≥ 0.9 |
| P3.7b | Pooled R², actual edit | ≥ 0.9 |
| P3.7c | Normalised max error per cell, first order | ≤ 0.15 in every cell (same tolerance as P3.1). Within-cell R² is reported, but not judged for cells where the effect hardly varies with δ (\|ê_letter\| < 0.1 \|ê_adj\|) |
| P3.7d | Normalised max error per cell, actual | ≤ 0.20 in every cell |

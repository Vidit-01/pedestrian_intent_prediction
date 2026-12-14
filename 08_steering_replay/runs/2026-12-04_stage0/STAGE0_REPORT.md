# Stage 0 on PIE: stop report (2026-12-04)

**Why this is a stop report.** All of Stage 0 ran. The S0.2 gate passed. One preregistered criterion did not: the operational version of 05's pivot rule "ρ on CLIP is wildly unstable" (P2.1s in `PREREG.md`). Across the Rashomon set, ρ has IQR/median = 0.64, above the preregistered 0.5. Under the task rules I stopped here. **E2 (LLM) and E3 have not been started.** Whether this counts as "wildly unstable" is your call (see "Decision for you").

Scope: train and val rows only. Test rows were never pooled, scored or differentiated. Fields are built on train (647 tracks); gradients and margins are measured on val (180 tracks, 9 videos). The readouts are R3's own L (`logistic_boot_1`, C = 0.01) and M (`fit_mlp`: hidden 256, α 0.1). First-order analysis is uncapped and in fp32.

## 1. Preconditions
- Start layer `encoder.layers[8:]`, ROI-mean pooling after `post_layernorm`, and per-sample ROI edit tokens all follow R3's code.
- **Reproduction:** the fp16 model with batch 4, aligned to the cache's batches, reproduces the cached final tokens and the pooled readout features **bit-exactly on all 827 train+val rows**. fp32 differs by up to 4.0e-3 in features and up to 9.2e-3 in logits.
  - My first check failed (max logit error 3.05e-3 for M). The cause was my fp16 GPU pooling, not the CLIP downstream; R3 pools with numpy. That run is kept as `repro_check_v1_gpu_fp16_pooling.json`.
- The data_audit copy of the manifest is missing. I applied the same ordering rule to the locked `revision2_manifest.csv`, and the ids match `features.npz`.
- R2's v, v_s and v_w were rebuilt from the cache. Their cosine with the R4 bank is 1.000000.

## 2. Results

**S0.2: predicting R3's steering effect without running the edit (gate: pass).** The capped first-order prediction, Σ_t min(m, 0.1‖h_t‖)⟨g_t, v⟩, gives:
- L: 0.4375 against R3's measured val effect of 0.4217 (+3.7%)
- M: 0.5452 against 0.5436 (+0.3%)

The cap shrinks the edit to 21% of its nominal size along v; uncapped, the predictions would be 2.12 (L) and 2.64 (M). The same formula predicts R3's d_context val effect: 0.350 against 0.354.

**Were R3's val effects capped, and did the prediction use the actual capped displacement? Yes to both.**
- R3's E_L = 0.4217 and E_M = 0.5436 (`revision3/artifacts/dev_val`) come from `r3_core.Engine.run`. That calls `model_utils.continue_from_block8` with its default `cap_ratio = 0.10` and magnitude m = 0.5 · token_norm = 2.0739, on the fp16 model, and measures against the cached (unedited) features. So the cap was **on**.
- The prediction uses exactly the per-token displacement that this function applies. v has unit norm (checked: ‖v‖ = 1.000000), so every ROI token t receives the vector v scaled to min(m, 0.1‖h_t‖), using the pre-edit token norm. The prediction is Σ_t min(m, 0.1‖h_t‖)⟨g_t, v⟩, computed per val sample with fp32 gradients and averaged.
- What the prediction does **not** include: second-order terms of the large capped edit, and the fp16 zero-edit offset in R3's measurement (max |error| 0.0038 L and 0.0060 M per track, per R3's `zero_edit_max_abs_error`). The +3.7% / +0.3% errors include both.

**S0.1: ρ** (train field μ_c, val gradients, val margin; 95% CI from a video bootstrap):

| | ρ | 95% CI | ρ with train margin | ρ with val field |
|---|---|---|---|---|
| L | 0.240 | [0.182, 0.368] | 0.119 | 0.168 |
| M | 0.226 | [0.173, 0.334] | 0.089 | 0.147 |

- Rashomon readouts trained by the audit script: median 0.101, range 0.060–0.151, all positive.
  - The spread follows the training data: fold-A MLPs 0.060–0.062, fold-B 0.121–0.151, whole-train 0.090–0.111.
- Box positive control: the area probe's ρ is 0.335. That is higher than the intention ρ but well below 1.
- The toy's ρ ≈ 0.2 for the native output is closer to what CLIP gives here than its ρ for shallow probes (0.6–1).

**S0.4: Theorem 1 on PIE (binary confounds, fields on train).** The decomposition is exact (residual 1e-15) and also holds through the real network: an actual edit with the cap off differs from the sum of its parts by +0.12% (L) and −0.29% (M).

| Readout | e(μ_c) raw | e(β_c) adjusted | action | box | vertical | context | confound share |
|---|---|---|---|---|---|---|---|
| L | 0.507 | 0.414 [0.381, 0.449] | −0.001 | +0.014 | +0.001 | **+0.080** | **18%** [16, 20] |
| M | 0.720 | 0.633 [0.591, 0.677] | −0.003 | +0.009 | +0.006 | **+0.076** | **12%** [10, 14] |

- δ_z (difference in confound prevalence between intention groups on train): action −0.03, box −0.25, vertical +0.26, **context +0.51**.
- **Context dominates.** It is neither action (my prediction) nor vertical position (yours):
  - Walking is almost balanced across the intention groups in train, so δ_action is about 0.
  - Vertical position is strongly imbalanced, but the vertical field barely moves the intention readouts (e_L(β_vertical) = 0.003).
- The continuous coding gives the same picture (17.5% and 11.0%, context largest). So does the audit script's Rashomon set (median 16%, range 4–19%).
- **The adjusted field still moves both readouts**, keeping 82% (L) and 88% (M) of the raw effect. The 16-cell stratified field gives the same (81% and 87%).

**Not preregistered: probe corollary on PIE.** Moving from the raw to the adjusted intention field, R3's nuisance probes change as follows:

| Probe | raw field | adjusted field |
|---|---|---|
| box | −0.77 | −0.007 |
| vertical | +0.51 | −0.02 |
| action | −0.58 | −0.19 |
| context | +0.72 | +0.24 |

So nearly all of the intention field's movement of the box and vertical probes is confound replay. This is Theorem 1 working on post-hoc probes in a real encoder.

**Interaction fields (additivity).** All four raw interaction norms exceed 30% of ‖μ_c‖ (0.75–1.40), so all four are flagged. All four sit inside a within-stratum permutation null (p = 0.31–0.82; null median about 1.0–1.7). The sampling noise alone is as large as ‖μ_c‖, so this check cannot detect interactions smaller than the field itself. The additivity evidence that does have power is the actual-edit check above (error under 0.3%).

**R2 directions** (first-order effect per unit edit, uncapped; every direction was built on all train data, so there is no disjoint-data test):

| Direction | Effect on L | Effect on M | cos with raw μ_c | cos with adjusted β_c |
|---|---|---|---|---|
| v | 1.02 | 1.27 | 0.68 | 0.83 |
| v_s | 0.99 | 1.20 | — | — |
| v_w | −0.15 | −0.47 | — | — |
| d_context_r2 | 0.82 | 1.16 | — | — |
| d_action_r2 | 0.07 | 0.37 | — | — |

- v is closer to the adjusted field than to the raw one, which is what matching on box and vertical should do.
- d_context_r2 moves the readouts nearly as much as v, consistent with context being the dominant confound.

**Secondary (audit script).** These results concern Proposition 3's power, not the 05 criteria:
- With eps 0.01, only 2 same-data readouts survive, with gradient cosine 0.96. The script raises its "KILL FLAG". The cross-fold cosine is 0.31.
- Proposition 3: class-mean field A against fold-B readouts gives p = 4e-5, or p = 0.035 when nuisance-matched. Class-mean field B gives p = 0.10.
- Calibration on random directions: KS p = 0.61. Empirical first-order R² = 0.998.

## 3. Preregistered verdicts (full table in PREREG.md)
- **Pass:** reproduction gate, S0.2, ρ range, identity, confound share range, adjusted field moves readouts, actual-edit additivity, interaction-null prediction, continuous sensitivity.
- **Fail:**
  - ρ stability: the Rashomon spread
  - theory-only S0.2 (+119% / +272%); with a consistent train margin it is +9% / +46%, but that is exploratory
  - box control ρ ≥ 0.5 (observed 0.335)
  - largest term (both priors wrong)
  - audit-script geometry

## 4. Reading
- Steering on PIE is linearly mediated to first order: actual/first-order = 0.98, and S0.2 errors are under 4%.
- Theorem 1's decomposition holds exactly, and through the network.
- What is *not* stable is ρ as a constant. It changes by a factor of 2–2.5 with the readout's training data, and by about 2 with the choice of margin. That is why the theory-only S0.2 prediction (margin × ρ, with no gradients) fails.
- This matches the 05 pivot: drop the "predict steering from margins" claim, and keep "first-order gradient effects predict steering and Theorem 1 decomposes them". The wording "not linearly mediated" in 05 does **not** fit these data.
- The PIE paragraph would read: "12–18% of the first-order intention-steering effect is replayed context imbalance (four-way intersections: δ = 0.51); the adjusted field keeps 82–88%."

## 4b. Addendum: ego-vehicle speed as a 5th confound (Stage 2b, after your decision)
Run: `runs/2026-12-04_stage0b_speed/` (CPU, train and val only, preregistered in `PREREG.md` Stage 2b).
- Speed is mean OBD speed over `[exp_start_point, anchor frame]`; binary = above the train median.
- δ_speed = −0.040: crossers' ego vehicle is slightly slower (13.9 vs 14.2 km/h on train).
- The speed term is −0.4% of e(μ_c) for L and −0.7% for M. With speed included:

| Readout | Total confound share, 4 → 5 confounds | Retention, 5 confounds | Context term |
|---|---|---|---|
| L | 18% → 17% | 0.83 | +0.082 |
| M | 12% → 9.5% | 0.91 | +0.080 |

- Speed mainly takes over part of the **box** term, because near pedestrians are passed slowly (r = −0.48).
- The full-window, anchor-frame and continuous variants give the same picture.
- So driver-reaction leakage is visible in the speed means but is not a material confound of the steering effect.

## 5. Decision (made 2026-12-04: option 1)
1. Accept the ρ instability as the pivot finding, and let me continue with E2. E2 does not depend on PIE and has its own kill test (R² < 0.5).
2. Or treat the spread (0.06–0.15, all positive, tracking the training folds) as not "wildly unstable", and continue with E2 and then E3 unchanged.

Either way, E3 (ρ across layers 4–11) should report ρ per readout family and per margin definition, not as one number.

## Files
- `config.json`: setup and the exact audit command.
- `meta.csv`: train+val rows with binary and continuous confounds.
- `log_repro.txt`, `repro_check.json`, `repro_check_v1_gpu_fp16_pooling.json`: the reproduction checks.
- `log_main.txt`, `stage0_main.json`: S0.1–S0.4, interactions, R2 directions and the actual-edit check.
- `val_grads.npz`, `fields_train.npz`, `r2_directions.npz`.
- `rashomon_audit.json`, `log_rashomon_audit.txt`, `rashomon_rho_summary.json`: the secondary audit.
- `stage0_summary.png`: the summary figure.
- Code: `code/pie_stage0.py`, and `code/rashomon_steering_audit.py` (patched for roi_mean, roi masks and test refusal; the change log is in its header).
- The train+val h8 array the audit script used is a scratch file, not saved here. It is rebuilt by `pie_stage0.load_tv()`.

# CueGraph v2 pilot (Experiments 1–3): frozen operational spec

Written 12 Dec 2026, **before any model in this folder was fitted or any test prediction was made.** The method plan is "CueGraph v2" (user brief, 12 Dec 2026; §6 = this pilot). This file fixes the choices the plan leaves open. Deviations go in `deviations_cuegraph.md` (CG-xx). CueGraph is paper 2; it reuses cached paper-1 features and does not change any paper-1 file.

## 1. Data (all cached; no new forward passes; CPU only)

| Split | Tracks | Source of boxes | Source of ENC |
|---|---|---|---|
| PIE train | 843 | `seeing_or_reasoning/outputs/samples_all/samples_train_S1.jsonl` | `probe/outputs/train/features` |
| PIE val | 239 | `samples_val_S1.jsonl` | `probe/outputs/val/features` |
| PIE test (standard S1) | 694 | `samples_test_S1.jsonl` | `probe/outputs/test/features` |
| PIE test, phase-matched (secondary) | 694 (494 new non-crosser windows) | `scr/outputs/pm/pm_windows_test.jsonl` | new windows: `scr/outputs/pm/kaggle_pass/features`; unchanged windows: S1 test ENC |
| JAAD test (PIE → JAAD transfer) | 206 | `jaad/data/kaggle_data/samples_jaad_test_S1.jsonl` | `probe/outputs/jaad_all/features` |

- **Labels:**
  - crossing label from `cues_*.csv`;
  - concepts from the PIE cue columns walking, looking, crosswalk_C, signal_S, intersection (JAAD: walking, looking, crosswalk, signal, intersection).
- **ENC:** the Qwen2.5-VL-3B patch-merger output, averaged over each temporal group's spatial tokens, giving [8, 2048] per (track, view). It is question-independent.
- **Streams:** person crop and scene crop (default), each reduced by PCA to 64 per temporal-group vector. StandardScaler and PCA are fitted on PIE train per-group vectors only. Full frame is reported as a variant (person + scene + full).
- **G6 sequence (Stage A input, speed-free):** per frame (16 frames):
  - cx/W, cy/H, w/W, h/H;
  - frame-to-frame Δcx/W and Δh/H (0 for the first frame);
  - standardised on train.
  - Per temporal group (8 groups of 2 frames), x_A tokens are the mean of the 2 frames' 6 features.
  - **No ego speed anywhere.**

**Data-validity checks (stop if any fails):**
1. Static G6 recomputed from the sample boxes equals the `cues_*.csv` G6 columns (max abs diff < 1e-3 px) on train, val and test.
2. Every track has all three views of ENC, all values finite.
3. Sample ped order and labels match the cues files.
4. Phase-matched anchors: ENC of the 10 anchor tracks from the PM kernel is compared with the stored S1 test ENC. Report max |Δ|. This is informational, not a stop, because the PM run is itself held at SC-06.

## 2. Models (PyTorch, CPU; 5 seeds each)

| Name | Input | Architecture |
|---|---|---|
| G6-LR | static G6 (6 cols) | `stageB.fit_G` (StandardScaler + LR, C by 5-fold AUC), as in paper 1 |
| G6-temporal (**Stage A**) | 16 × 6 | GRU(32) → linear → logit |
| ENC-MLP | time-mean of person+scene PCA (128) | MLP 128→64→1, dropout 0.3 |
| ENC-temporal | 8 tokens × [person64; scene64] | linear → 64, learned positions, 2-layer transformer (d 64, 4 heads, FF 128, dropout 0.2), mean-pool → logit |
| G6+ENC-temporal | 8 tokens × [x_A6; person64; scene64] | Stage C body (below) on raw projected ENC; no concept heads |
| **CG (concepts + residual)** | 8 tokens × [x_A6; c5; r16] | concept heads: linear person64→{walking, looking}, linear scene64→{signal, crosswalk, intersection}, giving per-group logits c; residual r = linear(person64; scene64)→16 with dropout 0.5. Stage C: linear → 128, 2-layer transformer (d 128, 4 heads, FF 256, dropout 0.2), mean-pool → logit. Loss = BCE(cross) + λ_c · mean over 5 concepts of BCE(group-mean concept logit, track label) |
| CG concept-only | [x_A6; c5] | CG without r |
| CG residual-only | [x_A6; r16] | CG without c and without concept loss |
| CG binarised | [x_A6; 1[c>0]; r16] | hard threshold with straight-through gradient |
| CG + full frame | as CG, residual also sees full64 | variant |

- **Training:**
  - AdamW, lr 1e-3, weight decay 1e-2, batch 64, at most 60 epochs;
  - class-balanced BCE is **not** used (plain BCE, as in paper 1).
- **CV and early stopping (clip-grouped, test never used):**
  - PIE train is split into 5 folds with `GroupKFold` by clip (rows sorted by clip, track).
  - For outer fold k, the model trains on 3 folds and early-stops (patience 10, on AUC) on the 4th inner fold (k+1 mod 5). It then predicts outer fold k (out-of-fold, OOF), val, test, PM and JAAD.
  - Per seed, the val/test/PM/JAAD prediction is the mean of the 5 fold models. The OOF prediction is honest: neither trained nor early-stopped on that fold.
- **λ_c sweep:** {0, 0.1, 0.3, 1, 3}. The **default is chosen on PIE val** (seed-mean val AUC). All λ values are reported on test.
- **Seeds:** 0–4. Reported as mean ± sd of per-seed test AUC, and the AUC [95 % clip-bootstrap CI, B = 2000, seed 0] of the seed-mean prediction.

## 3. Experiments 1–2: outputs and decision rules

- **Table 1:**
  - PIE test AUC [CI] and seed mean ± sd;
  - small-tercile AUC, where terciles are of `box_h_last` with edges from PIE train;
  - phase-matched PIE test AUC;
  - PIE → JAAD AUC.
- **References (not CBH):** CBH-3B scores do not exist (CBH was never approved past its smoke test; `cbh/stage0_report.md`). The LLM-route reference rows are paper 1's stored PIE test predictions SCR-probe-3B and R0-C2-3B (`scr/outputs/predictions_pie_test.csv`). They are references only; no rule uses them.
- **Rule E1 (stop):** if the paired clip-bootstrap CI of AUC(ENC-temporal) − AUC(G6-temporal) on PIE test lies ≤ 0 (upper CI bound ≤ 0), the result is **STOP CueGraph**. ENC-temporal here is vision-only, as in the plan. G6+ENC-temporal − G6-temporal is reported alongside. If the two disagree, it is flagged to the user, not resolved here.
- **Rule E2 (S2):** compare CG (val-selected λ_c) against G6+ENC-temporal, the comparator with the same inputs minus the concept bottleneck. If the paired CI of AUC(CG) − AUC(G6+ENC-temporal) includes or lies below 0 **and** the point difference is ≤ 0.005, concepts become interpretability only.
- **Table 2 (concept controls, on CG at selected λ_c):**
  1. permuted concepts: c shuffled across test tracks, with x_A and r kept (20 permutations), reported as the AUC drop;
  2. walking intervention: walking-concept logit set to +4 against −4 at every group, with r and x_A fixed, reported as the mean Δ crossing logit;
  3. λ_c sweep;
  4. concept AUC per concept on PIE test and JAAD.

## 4. Experiment 3: gate study

- **Stage A** = G6-temporal. **Stage AB** = the Experiment-2 model with the highest seed-mean PIE **val** AUC, among G6+ENC-temporal and the CG variants.
- **Gate training targets (train only):** Δ_i = ℓ(p_A,i) − ℓ(p_AB,i), with ℓ = log loss on the seed-mean OOF predictions.
- **Gate features (Stage A information only):**
  - p_A, its binary entropy;
  - box h, w, cy at the last frame;
  - mean |Δcx|, mean Δh, h_last/h_first.
- **VoI gate:** `GradientBoostingRegressor(n_estimators 200, max_depth 2, learning_rate 0.05, subsample 0.8, random_state 0)` fitted on all train tracks.
- **Gates compared on PIE test:**
  - entropy(p_A);
  - size-only (−h_last);
  - entropy ∪ size (mean of the two percentile ranks);
  - random (mean over 200 draws);
  - learned VoI;
  - oracle (realised test Δ; upper bound, not deployable).
- **Budgets:** 10, 20, 30, 50 and 100 % of tracks. The top-b fraction by gate score gets p_AB; the rest get p_A.
- **Metrics:**
  - AUC against activated-track rate;
  - gate regret = mean log loss(gate, b) − mean log loss(oracle, b);
  - Spearman(gate score, realised Δ);
  - small-tercile AUC;
  - Brier and 10-bin ECE of the mixed p.
  - Window rate is not computed (no multi-pedestrian data in the pilot).
  - Gains are measured on the seed-mean predictions, with paired clip-bootstrap CIs for VoI against entropy and VoI against random at 30 %.
- **Rule G1 (drop):** if VoI regret ≥ random regret at 30 %, drop the adaptive-compute claim.
- **Rule G2 (proceed):** proceed to Experiment 4 if all of these hold:
  - VoI at ≤ 30 % keeps ≥ 90 % of (AUC_AB − AUC_A);
  - its AUC exceeds both entropy and random at the same budget (point estimates; CIs reported);
  - E1 did not stop.
- **Otherwise:** narrow and report.
- The phase-matched set repeats the gate evaluation as a secondary analysis; no rule uses it.

## 5. Not done in this pilot

- The optional T4 timing benchmark: no GPU used; all Kaggle slots are on InternVL.
- The window rate.
- Experiment 4, E1 to E3.

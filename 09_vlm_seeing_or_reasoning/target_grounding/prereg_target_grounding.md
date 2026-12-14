# Pre-registration: gated feasibility study for target grounding (frozen Qwen2.5-VL-3B)

Written 14 Dec 2026 **before** any validation script, feature build, walking-predictor fit or readout in this directory was run.
Deviation log: `deviations_target.md` (prefix TG). Config: `frozen_target_grounding.json` (committed with this file).

## 0. What had been seen before writing this
Existing work, not re-opened for tuning: probe study (`probe/`, walking probe primary = Q at layer 27, static, selected on PIE val), SCR (`scr/`, held at SC-06, untouched), CueGraph, temporal-order feasibility (`temporal_order/`, NO-GO; PIE test was scored once there on VIS@9 person features, with the same 5 seeds and head family). The PIE test sets are therefore **already inspected: all results here are feasibility evidence only**. This study has not looked at any crossing or walking score on test.

## 1. Inputs (all cached; no GPU; Qwen untouched)
- Splits: PIE train 843 tracks / 23 clips, val 239 / 11, test 694 / 19. Labels and rows from `seeing_or_reasoning/cues_{split}.csv`, sorted (clip, track_id).
- **Primary evaluation:** phase-matched (PM) test, `scr/outputs/pm/pm_windows_test.jsonl` (694 windows; 494 `window_changed`, 200 unchanged; labels identical to standard). Unchanged windows reuse standard-test features; changed windows use `scr/outputs/pm/kaggle_pass/features`. **Secondary:** standard test.
- **Walking labels on PM windows** come from `scr/outputs/pm/cues/cues_test.csv` (window-specific; 76 of 494 changed windows differ from the standard label). Standard-window labels are from `cues_test.csv`. Walking labels are never inputs to a primary crossing head (oracle diagnostic excepted, §6).
- Features per track (all fp16 caches, group g = frames 2g, 2g+1, 8 groups):
  - **target** = person-view vision features (`ped|PR|*|person|YN` visual rows), mean-pooled over the 8 groups;
  - **scene** = scene-view vision features (`…|scene|YN`), mean-pooled over the 8 groups;
  - sources: ENC (vision tower + merger), VIS@L (LM hidden states at visual tokens; L ∈ {4, 9, 14, 18, 23, 27}). VIS@32 and @36 are excluded a priori because they failed V2 in the temporal-order study (TO-01).
  - **walking-predictor inputs** (person view, walking pass): Q@L static (L ∈ {4, 9, 14, 18, 23, 27}), ENC static, VIS@L static (same L's).
- No box coordinates, box trajectories or ego speed enter any readout.

## 2. Validation criteria (fixed now; applied per source, per view, before any test readout)
- **V1 provenance/IDs:** PM windows sha256 and samples sha256 equal `manifest_PM.json`; model revision 66285546…; (ped, clip, label) identical across standard / PM / cue tables; PM-cache rows exist for all 494 changed windows in each needed view and for Q(walking, person); no non-finite values.
- **V1w walking-label alignment:** for every PM window, the PM cue table's (f0, f1) equals the PM window's (f0, f1); for the 200 unchanged windows f0/f1/walking equal the standard cue table; for changed windows the cue-table window differs from the standard one exactly when `window_changed = 1`. Failure = data-validity stop (BLOCKED).
- **V2 anchor reproducibility** on the 10 unchanged anchor crossers (3_10_634, 3_10_671, 3_10_678, 3_11_714, 3_15_828, 3_15_836, 3_16_937, 3_3_308, 3_5_407, 3_5_409): PM-cache feature vs standard-test feature, **max over anchors of relative L2 ≤ 1e-2 and min cosine ≥ 0.9999**, computed on the pooled vector actually consumed (mean over groups for target/scene; Q vector for Q). A source is **eligible** iff it passes for every feature it consumes. This is the same criterion as the temporal-order study applied per source *before* use (not as an amendment). The whole cache is not claimed eligible; VIS@32/36 are not used.
- **V3 not a copy:** median relative L2 between PM and standard features over changed windows must exceed 10 × the anchor maximum.
- Crossing source eligibility: both its target and scene views must be eligible. Walking-predictor candidates: only eligible ones enter the selection; if none is eligible, or no crossing source is eligible, the study is **BLOCKED** (named dependency), standard test is not a substitute.
- If V1 or V1w fail: BLOCKED.

## 3. Walking predictor (a single-scalar, label-trained probe; no walking labels as crossing inputs)
- Model: StandardScaler → PCA(min(256, n−1)) → L2 logistic regression, C ∈ logspace(−4, 2, 13), exactly as `probe/stage4_fit.py`.
- **Source and C are selected inside the training data only:** among eligible candidates, the (source, C) with the highest mean AUC under inner clip-grouped GroupKFold; ties → smaller C, then earlier candidate in the order Q@27, Q@23, Q@18, Q@14, Q@9, Q@4, ENC, VIS@27 … VIS@4.
- **Out-of-fold scores for the crossing head's training tracks:** outer GroupKFold(5) by clip on train (rows sorted by clip, track). For each outer fold the whole pipeline above (scaler, PCA, source+C selection by inner GroupKFold(4), fit) is refitted on the other folds only and scores that fold's tracks (decision function).
- **Final predictor** for val and test: the whole pipeline refitted on all of train (same procedure), frozen (hash recorded) before any test feature is opened.
- **Calibration/scale:** a 1-D logistic (Platt) map from decision function to walking probability is fitted on the OOF train decisions vs train walking labels and applied to every split's decisions (OOF-train decisions mapped by the same map). The cue input is s = logit(p̂), clipped to p̂ ∈ [1e-4, 1 − 1e-4], then standardised with the train-OOF mean and SD. One scalar per track.
- Walking-score quality is reported on val, standard test and PM test (AUC, Brier, and AUC within changed/unchanged windows) against the window-correct walking labels.

## 4. Crossing readouts (Stage 1)
- Inputs: **baseline** x = [PCA64(target pooled) ‖ PCA64(scene pooled)] (128 d); **walking-augmented** x ‖ s (129 d). Per view and source: StandardScaler (train) → PCA(64, whiten, random_state=0) on the 843 pooled train vectors.
- Head: Linear(d_in,64) → ReLU → Dropout(p) → Linear(64,1); parameters **8,321 (baseline)** and **8,385 (augmented)** (difference = 64 first-layer weights for s). BCE loss, AdamW lr 1e-3, batch 64, ≤100 epochs, early stopping on val AUC (patience 15, best epoch restored). Same training tracks (843), same seeds.
- Seeds 0–4. Grid {wd 1e-3, 1e-2, 1e-1} × {p 0.2, 0.5}; each arm gets its own best configuration by mean val AUC over the 5 seeds (same tuning budget: 6 configs × 5 seeds).
- **Crossing source selection (train/val only):** among eligible sources, the one with the highest *baseline-arm* mean val AUC (best config); ties → earlier in ENC, VIS@4, VIS@9, … Selection looks at no walking-augmented result, so the source is not tuned toward the effect.
- Selection, the frozen walking predictor, and this config are committed before any test feature is read.

## 5. Evaluation and gate
- AUC for each arm and seed on PM test (primary) and standard test (secondary).
- **Δ_walking = mean over seeds of [AUC(augmented) − AUC(baseline)]**; 95% percentile CI from 2000 paired clip-cluster bootstrap replicates (`default_rng(0)`; same resampled clips across arms and seeds; mean of the paired seed differences inside each replicate). The walking predictor is held fixed in the bootstrap (its fitting uncertainty is not propagated; stated limit).
- **Stage 1 gate: Δ_walking(PM) ≥ +0.03 and CI lower bound > 0.** Otherwise: NO-GO for the cue-conditioned direction on the current evidence; Stage 2 is not run. If the CI includes both 0 and +0.03, the report says the point estimate is uncertain.
- Secondary: AUC among annotated walkers (PM-window walking label = 1; counts of tracks, clips, classes; report only if both classes ≥ 15 tracks); same-test Δ on standard windows.

## 6. Diagnostics (not gating)
- Oracle: replace s by the true window walking label (standardised), train and evaluate with true labels; reported separately.
- Cue-only check: AUC of s alone for crossing on PM and standard test.

## 7. Stage 2 (run only if Stage 1 passes)
Requires cached **spatial tokens** (per-token visual states with token→pixel mapping). Inventory before Stage 1: all caches (`ENC`, `VIS`, `Q`) are group-pooled over tokens; no spatial token states are stored. Therefore, if Stage 1 passes, Stage 2 is **BLOCKED** on spatial tokens (specific dependency: a Kaggle re-extraction of per-token VIS states for the cue pass, needing an authorised account), and the report says so; Stage 1 stays. Target selection, mean vs learned-query pooling, same-scene pair and contamination checks would then be defined in a separate approved protocol. The same-scene pair check is additionally known to be infeasible from annotations on these data (target_switch: 12 same-scene encounters from 4 videos).

## 8. Outputs
`results/validation.json`, `results/walking_predictor.json`, `results/selection*.json`, `results/seed_aucs.csv`, `results/scores.npz` (per-track), `results/analysis.json`, `logs/`, `target_grounding_feasibility_report.md`. Caches (`cache/*.npz`) are not committed.

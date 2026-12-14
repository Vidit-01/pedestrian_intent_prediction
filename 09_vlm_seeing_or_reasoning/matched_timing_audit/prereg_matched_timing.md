# Pre-registration: matched window-timing audit across four VLM checkpoints (PIE)

Written 14 Dec 2026 before any script in this directory ran. Deviation log: `deviations_timing.md` (prefix MT). Config: `frozen_matched_timing.json`.

## 0. Status of the data
All PIE splits (train 843 tracks / 23 clips, val 239 / 11, standard test 694 / 19, phase-matched (PM) test 694 / 19) have been inspected by earlier studies (CueGraph, SCR, temporal-order, target-grounding). Results are follow-up evidence, not confirmatory. The Qwen2.5-VL-3B visual feature caches were used in those studies; this study's readout (below) is new and none of its test scores has been seen.

## 1. Checkpoints and what must exist
Qwen2.5-VL-3B, Qwen2.5-VL-7B, InternVL3-2B, InternVL3-8B. A checkpoint is **eligible** only if frozen per-timestep visual features exist for: PIE train, val, standard test, and the PM test windows (494 re-sampled windows plus the 10 anchors), for the person and scene views, with a native temporal grouping that maps to the common grid (below), and the cache passes V1–V3. Otherwise it is `BLOCKED` with the exact missing dependency named. Qwen-3B runs first as the pipeline check; every other eligible checkpoint runs regardless of Qwen-3B's outcome.

## 2. Common temporal grid and alignment (prespecified)
- 8 steps. Step g = frames 2g and 2g+1 of the 16-frame window.
- Qwen2.5-VL (3B, 7B): native temporal patch = 2 frames, so ENC/VIS per-group vectors are already on the grid (T=8).
- InternVL3 (2B, 8B): processes frames individually (no temporal merge); per-frame visual vectors would be mean-pooled over frame pairs (2g, 2g+1) to the grid.
- Box sequence: per-frame G6 features (cx, cy, w, h, dcx, dh; image-normalised; dcx, dh are frame differences) standardised with training-frame statistics, then averaged over the two frames of each step → [8, 6]. No ego speed, no track-phase or window-position metadata anywhere.

## 3. Eligibility criteria (fixed now; applied per source and view)
- **V1 manifests:** PM windows and samples sha256 equal `manifest_PM.json`; model revision; (ped, clip, label) identical across standard, PM and cue tables. **Reconcile the count of re-sampled tracks:** the PM set has 694 windows = 197 crossers + 497 non-crossers; 494 non-crosser windows are re-sampled (`window_changed`), 3 non-crossers and all crossers keep their standard window (200 unchanged); the PM cache holds 504 rows = 494 re-sampled + 10 anchors. Any figure elsewhere that differs is reported against these.
- **V2 anchors:** the 10 unchanged anchor crossers re-extracted in the PM run vs the standard cache: **max over anchors of relative L2 ≤ 1e-2 and min cosine ≥ 0.9999** on the per-group vectors consumed (checked per view). A source passes if both views pass.
- **V3 not a copy:** median relative L2 over re-sampled windows > 10 × the anchor maximum.
- Candidate visual sources (Qwen-3B): ENC and VIS@{4, 9, 14, 18, 23, 27} (VIS@32/36 dropped, they failed V2 earlier). The same source family (ENC and relative-depth LM layers) is the candidate set for other checkpoints.

## 4. Shared readout
- **Input layout** per step: [box 6 | visual 128], visual = PCA64(person group vector) ‖ PCA64(scene group vector). Per source and view: StandardScaler and PCA(64, whiten, random_state=0) fitted on the train group vectors only (843 × 8 rows). Box-only arm: identical tensor with the 128 visual slots set to zero. Box + vision: the checkpoint's features in the slots. Same architecture and nominal parameter count; zeroed slots leave first-layer weights inactive in the box-only run, so nominal matching is not equal effective capacity.
- **Temporal head** (CueGraph's transformer): Linear(134→128) + learned positions [1,8,128] → 2 × TransformerEncoderLayer(d=128, 4 heads, ff 256, dropout p, batch_first) → mean over steps → Linear(128→1). BCE loss, AdamW lr 1e-3, batch 64, max 100 epochs, early stopping on val AUC (patience 15, best epoch restored).
- **Search (identical per arm):** weight decay {1e-3, 1e-2, 1e-1} × dropout p {0.1, 0.3}; 6 configs × seeds 0–4; per arm the configuration with the highest mean val AUC over seeds (ties → lower index). The box-only arm is selected once and reused for all checkpoints. **Source selection (per checkpoint):** among eligible sources, the box+vision arm with the best mean val AUC (ties → earlier in ENC, VIS@4 … VIS@27). Selection uses train and val only and is committed before test features are read.
- Train on standard train windows; for each arm and seed the same fitted weights score standard test and PM test (no refit). PM inputs: unchanged windows use standard features and boxes; re-sampled windows use PM-cache features and the PM window boxes.

## 5. Estimands (per checkpoint)
1. Phase-matched visual gain = AUC(box+vision, PM) − AUC(box-only, PM) **(main)**.
2. Standard visual gain = same difference on standard test.
3. Change in visual gain = (1) − (2).
Plus the box-only change PM − standard (shared). All AUCs on the 694 common tracks. Each is the mean over the 5 seeds of per-seed differences; 95% percentile CI from 2000 clip-cluster bootstrap replicates (`default_rng(0)`), the same sampled clips across arms, seeds and protocols. Raw intervals for all comparisons; Holm correction over checkpoints if checkpoint-specific significance is claimed (family = the eligible checkpoints' main contrast). Cross-checkpoint summaries use the intersection of eligible tracks.

## 6. Interpretation rules
PM changes window sampling only. A drop in box-only AUC shows sensitivity to that sampling choice. A positive paired PM gain shows added value under the matched evaluation. No claim about ego motion, timing shortcuts as a mechanism, or generalisation beyond these splits. Show all eligible checkpoints even if vision adds nothing or hurts. No adapter, cue-conditioning or new architecture.

## 7. GPU
No GPU is used here. Any missing checkpoint cache needs a GPU extraction on Kaggle with an authorised account; this is reported, not started.

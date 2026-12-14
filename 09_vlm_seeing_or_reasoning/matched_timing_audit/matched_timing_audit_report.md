# Matched window-timing audit: report

Written for: the study team (follow-up evidence on already-inspected PIE splits).

**Scope reached: 1 of 4 checkpoints.** Qwen2.5-VL-3B was scored. Qwen2.5-VL-7B, InternVL3-2B and InternVL3-8B are **BLOCKED** (no PIE hidden-state caches; see section 1). Nothing was run on a GPU. No code was pushed to GitHub. SC-06 and all prior results are untouched.

## 1. Source eligibility

| Checkpoint | Status | Evidence / exact dependency |
|---|---|---|
| Qwen2.5-VL-3B | **Eligible, scored** | Person and scene caches for train 843, val 239, standard test 694, PM cache 504 (494 re-sampled + 10 anchors). V1-V3 pass for ENC and VIS@4, 9, 14, 18, 23, 27 (`results/validation.json`). |
| Qwen2.5-VL-7B | **BLOCKED** | Only a 10-track smoke cache (d=3584). Needs Kaggle GPU extraction (7B over 2xT4) of train/val/test/PM(494+10 anchors), person and scene views, layers [3,7,11,14,18,21,25,28], with an authorised account. |
| InternVL3-2B | **BLOCKED** | No feature cache (scores and `stageB_models.pkl` only). Needs per-frame hidden-state extraction for all splits plus PM on Kaggle GPU, then frame-pair pooling (2g, 2g+1) to the 8-step grid. |
| InternVL3-8B | **BLOCKED** | Same as InternVL3-2B for the 8B model. |

`results/inventory.json` holds the full inventory. No Kaggle token was supplied for this task, so I did not switch accounts or start extraction.

**Manifest reconciliation.** The PM test set has 694 windows = 197 crossers + 497 non-crossers. Of these, 494 are re-sampled (`window_changed`) and 200 are unchanged (197 crossers + 3 non-crossers). The manifest's 504 rows = 494 re-sampled windows + 10 anchors. The "497" is the non-crosser total, not the re-sampled count; the 3-window gap is the unchanged non-crossers. V1 verified: sample/window sha256 equal the manifest, model revision equal to the probe revision, identical IDs and labels, frames differ for all 494 re-sampled windows and match for all 200 unchanged ones. V2 anchor reproducibility: max relative L2 0.0047 (person) and 0.0060 (scene); min cosine >= 0.99998; 7/10 anchors bit-identical. V3: re-sampled features are not copies (median relative L2 0.19-0.53).

## 2. Readout (identical across arms)

- Input per step (8 steps; box frames averaged in pairs, aligned to Qwen's native 2-frame groups): 6 box features (cx, cy, w, h, dcx, dh, standardised on training frames) + 128 visual slots (PCA-64 of the person group vector, PCA-64 of the scene group vector; PCA and scaling fit on train clips only). No ego speed, no track-phase metadata.
- Head: Linear(134->128) + learned position, 2 x TransformerEncoderLayer (d=128, 4 heads, ff=256), mean over steps, Linear(128->1). 283,393 parameters.
- BCE, AdamW lr 1e-3, batch 64, max 100 epochs, patience 15 on val AUC, best epoch restored. Grid: weight decay {1e-3, 1e-2, 1e-1} x dropout {0.1, 0.3}, seeds 0-4. Config chosen per arm by mean val AUC.
- Box-only arm: same box sequence, visual slots set to zero. **Caveat:** zeroed inputs leave the 128 visual input weights inactive, so equal nominal parameter count is not equal effective capacity.
- Training on standard train windows only. Each arm/seed's weights score both standard test and PM test with no refit. The single box-only fit is reused for every comparison.
- Selection (train/val only; `results/selection_grid.csv`, `selection.json`): box-only config 1 (wd 0.001, p 0.3), mean val AUC 0.907. Best box+vision source **VIS@18** (config 1), mean val AUC 0.841. Val AUC by source: ENC 0.835, VIS@4 0.825, VIS@9 0.829, VIS@14 0.818, VIS@18 0.841, VIS@23 0.801, VIS@27 0.826. Selection was committed (`7385587`) before any test scoring.

## 3. Results, Qwen2.5-VL-3B (694 tracks, 2000 paired clip-bootstrap replicates, mean over 5 seeds)

| Quantity | Estimate [95% CI] |
|---|---|
| Box-only AUC, standard | 0.935 [0.898, 0.968] |
| Box-only AUC, PM | 0.602 [0.551, 0.648] |
| Box+vision AUC, standard | 0.826 [0.778, 0.872] |
| Box+vision AUC, PM | 0.636 [0.568, 0.692] |
| **PM visual gain** (main endpoint) | **+0.034 [-0.050, +0.105]** |
| Standard visual gain | -0.109 [-0.159, -0.069] |
| Change in visual gain (PM - standard) | +0.143 [+0.097, +0.188] |
| Box-only PM - standard | -0.333 [-0.373, -0.299] |
| Box+vision PM - standard (descriptive) | -0.190 [-0.227, -0.155] |

Raw intervals; with a single scored checkpoint there is no multiplicity, so Holm correction is trivial and not applied.

Seed-level AUCs (full-test, one row per seed):

|   seed |   box_std |   box_pm |   vis_std |   vis_pm |   pm_gain |   std_gain |   gain_change |
|-------:|----------:|---------:|----------:|---------:|----------:|-----------:|--------------:|
|      0 |     0.931 |    0.575 |     0.844 |    0.658 |     0.083 |     -0.087 |         0.17  |
|      1 |     0.936 |    0.607 |     0.827 |    0.613 |     0.006 |     -0.109 |         0.115 |
|      2 |     0.939 |    0.642 |     0.809 |    0.621 |    -0.021 |     -0.13  |         0.109 |
|      3 |     0.935 |    0.631 |     0.818 |    0.622 |    -0.009 |     -0.117 |         0.107 |
|      4 |     0.936 |    0.557 |     0.834 |    0.666 |     0.109 |     -0.102 |         0.211 |

Per-seed val AUC and epochs: `results/seed_aucs.csv`.

Descriptive subgroup: re-sampled windows hold no crossers (494 non-crossers), so AUC is undefined there. On the 200 unchanged windows (197 crossers) the protocols coincide: box-only 0.991, box+vision 0.904 (not a discrimination test; 3 negatives).

## 4. Interpretation (within what these comparisons show)

- Phase matching changes the window sampling of non-crossers. The box-only head loses 0.33 AUC under it, so box-only scores are very sensitive to that sampling choice.
- On standard windows the box+vision head is **worse** than box-only (-0.109 [-0.159, -0.069]); it is also worse on validation, so source selection could not recover it. Visual features add nothing on top of box position on standard windows here.
- On PM windows the paired visual gain is +0.034 [-0.050, +0.105]: the interval includes zero, and seeds disagree in sign (-0.021 to +0.109). This does **not** establish added value under the matched evaluation; it is compatible with none. The larger "change in gain" (+0.143 [+0.097, +0.188]) is driven mostly by box-only falling, plus the box+vision head sitting lower on standard windows, so it should not be read as vision helping more.
- The box-only PM AUC (0.602) is above chance but depends on the seed (0.557-0.642); the quoted 0.571 elsewhere is a different single-model result.
- Claims about timing shortcuts, ego motion or generalisation are limited to this: the box-only head's standard score is not preserved when only the window sampling changes. The box+vision head's smaller drop partly reflects its lower starting point. One checkpoint, one source, one head architecture. The PIE splits were already inspected in earlier steps; this is follow-up evidence, not a fresh confirmatory test.

## 5. Artifacts and reproduction

Files in `matched_timing_audit/`: `prereg_matched_timing.md`, `frozen_matched_timing.json`, `deviations_timing.md` (MT-01..04), `results/` (`inventory.json`, `validation.json`, `feature_build.json`, `selection*.{json,csv}`, `scores.npz`, `seed_aucs.csv`, `seed_level.csv`, `contrasts.json`, `per_track_predictions.csv`), `src/`, `logs/`. Feature caches under `cache/` are not committed.

```
python matched_timing_audit/src/inventory.py
python matched_timing_audit/src/validate_build.py
python matched_timing_audit/src/select_sources.py   # train/val only
python matched_timing_audit/src/run_final.py
python matched_timing_audit/src/analysis.py
```
Resources: CPU only; ~30 min selection, ~1 min final scoring, ~2 min bootstrap.

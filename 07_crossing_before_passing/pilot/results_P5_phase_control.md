# Results: phase-matched control, reconciled with the temporal-validity reference

Run 2026-11-20. Code: `code/p5a_reproduce_ref.py`, `code/p5b_phase_control.py`. Tables: `results/phase_control_*.{csv,json}`. The reference repository (`arifshekhk8/pedestrian-crossing-temporal-validity`) is cloned to `ref_tv/` as read-only reference; none of its code was run, and its `meta.pkl` was loaded with an unpickler that refuses all classes and functions.

## 1. Why my earlier P-phase number (0.475) was not comparable
Two mistakes of mine, both now corrected:
1. **The reference's 0.79 is not a model AUC.** It is the AUC of the nuisance variable (frames-to-track-end) *after* matching (0.7919 overall; 0.766 / 0.801 / 0.824 train / val / test). Its trained models score 0.88-0.91 on the matched data (GRU 0.882, LR bbox+ego 0.905, LR ego-speed only 0.831). My idea/pilot notes had read the 0.79 as a performance figure, and I then expected my model AUC to land near it.
2. **The reference retrains on matched data; I evaluated a model trained on the original windows on matched windows.** That is a train/test sampling mismatch, and it is what produced 0.475.

## 2. Reproduction of the reference from its released arrays
Using its `X.npy`, `y.npy`, `meta.pkl` and its official-style split (train set01/02/04, val set05/06, test set03):

| Quantity | Mine | Reference |
|---|---|---|
| frames-to-end AUC, overall / train / val / test | 0.7919 / 0.7664 / 0.8007 / 0.8241 | 0.7919 / 0.7664 / 0.8007 / 0.8241 |
| LR bbox + ego-speed, test AUC | 0.9053 | 0.9053 |
| LR ego-speed only | 0.8309 | 0.8309 |
| LR bbox only | 0.8979 | 0.8979 |

All agree to four decimals (required: within 0.01).

## 3. Their rule applied to my pipeline (official PIE split: train set01/02/06, test set03)
Rule frozen from training positives only: floor = 82 frames, median 292. Each negative keeps its original window count; its target frames-to-end is drawn from the train-positive distribution and clipped to what its track allows; 133 negative pedestrians with tracks too short for the floor are dropped (1,166 kept); 16 consecutive frames required.

- Frames-to-end alone: original windows 1.000 / 1.000 / 1.000 (train/val/test); matched **0.759 / 0.727 / 0.823**. This mirrors the reference (0.766 / 0.801 / 0.824). The matching is incomplete in the same way, for the same reason (short negative tracks, clipping).
- Retrained-on-matched models (mean of 3 seeds; matched test; pedestrian-bootstrap 95% CI for the GRU seed-ensemble):

| Features | Train orig, test orig | Train orig, **test matched** (my old P-phase) | Train matched, test orig | **Train matched, test matched (valid control)** |
|---|---|---|---|---|
| F0 exposure proxies, GRU | 0.866 | 0.531 | 0.477 | **0.863** [0.832, 0.890] |
| F0, LR | 0.868 | 0.555 | 0.538 | 0.833 |
| F1 box only, GRU | 0.925 | 0.484 | 0.548 | **0.884** [0.858, 0.907] |
| F2 box + ego, GRU | 0.874 | 0.588 | 0.569 | **0.858** [0.827, 0.885] |
| F2, LR | 0.870 | 0.587 | 0.556 | 0.848 |

The matched-trained GRU values (0.86-0.88) and F0 LR (0.833, vs the reference's 0.831 for LR ego-speed only) agree with the reference's reported range.

## 4. Independent control that does not rely on the matching being perfect
Because frames-to-end still has residual power (0.82 on test), I also computed **AUC stratified by frames-to-end** (6 quantile strata of the matched test set, weighted by positive-negative pairs). Within strata the nuisance alone scores only 0.57.

| Matched-trained model | Stratified AUC [95% CI] |
|---|---|
| F0 exposure proxies, GRU | 0.840 [0.802, 0.874] |
| F1 box only, GRU | 0.864 [0.830, 0.893] |
| F2 box + ego, GRU | 0.826 [0.785, 0.864] |

(LR: 0.806, 0.865, 0.826.) Per-stratum AUCs stay between 0.75 and 0.95.

## 5. What this changes
- **P-phase = 0.475 is withdrawn.** It was a train/test mismatch, not a control. The "drop P-std to P-phase = 0.40" row in the G1 table of `results_P3.md` should be disregarded. G1 (a) and (b-to-landmarks) do not use it and stand as computed.
- **Phase matching does not remove the signal.** With frames-to-end matched or stratified, exposure-only features (F0) still reach 0.83-0.86 and box-only features 0.86-0.88. So the high benchmark AUC from simple features is **not explained by the frames-to-end sampling nuisance alone**. This weakens a purely "sampling artifact" reading of the 0.87 and agrees with the reference's own conclusion (the control reduces but does not eliminate it).
- **Models are sensitive to how windows are sampled even when AUC stays high.** A model trained on one sampling scheme scores 0.48-0.59 on the other (both directions). The cues that work under original sampling are not the ones that work under matched sampling.
- **Consistent with the diagnostic in `results_P4_diagnostic.md`:** the signal separates crossing from passing/waiting pedestrians; it does not separate crossing from pedestrians far from any outcome, for models trained on window protocols.

## Caveats
- Matched negatives are earlier in their tracks (median frames-to-end 190 vs 297 for positives) and come from the 1,166 pedestrians with long-enough tracks, so the matched population differs from the original negatives; some of that shift is the selection effect of dropping short tracks.
- Matching and stratification control one nuisance variable (frames-to-end). Other class-dependent differences between positives and negatives (track length before the anchor, pedestrian distance, ego state) are not controlled.
- The reference's split differs from the official split I use (set04 is train there, set06 is val). The reproduction in section 2 used its own split; section 3 uses mine.
- 3 seeds; CIs are pedestrian-bootstrap on the seed ensemble (B = 500).

> **Update (repaired typing):** P1-P3 were re-run after the G0 repair; see `results_P7_repaired_typing.md`. G0 was done by a model rater (failed on the frozen rule, passed after one repair; `results_P6_G0.md`). G1 still passes; G2 now passes its AUC/Brier criteria but still fails non-inferiority; G3 and G4 still fail. The numbers below are the OLD-typing run (kept in `old_typing/`).

> **Correction (added after `results_P5_phase_control.md`):** the P-phase figures in this file (B-std 0.475; "drop to P-phase 0.40") come from a train/test sampling mismatch and are withdrawn. The reference's 0.79 is a nuisance-variable AUC, not a model AUC. A properly retrained control gives 0.83-0.88. G1 (a) and (b, landmarks) do not use P-phase and are unchanged.

# Results: Phase 3 (gates G1-G4) and pilot decision

Run date: 2026-11-20. Test sets only for reporting (PIE set03; JAAD WACV test split). Pedestrian-clustered bootstrap, B = 1,000, 95% percentile CIs, paired across models; each model value is the mean of 3 seeds. Code: `code/p3_analysis.py` (plus `sanity.py`, `perseed.py`). Frozen config hash unchanged since P0: yes. Tables: `results/*.csv`, `results/gates.json`.

## Gate table (thresholds from `pilot_config.json`, frozen before training)

| Gate | Quantity | Result | Pass condition | Outcome |
|---|---|---|---|---|
| **G0** event typing reliable | P0b labels by a model rater (Claude), see `results_P6_G0.md` | frozen rule: 65% / kappa 0.31; repaired rule: 90% / 0.80 on a fresh PIE sample (n = 30) | agreement >= 90%, kappa >= 0.8 | **FAILED on the frozen rule; PASSED narrowly after one repair** (model-rated, not human) |
| **G1** exposure explains binary scores | (a) F0-only B-std AUC on P-std (GRU) | 0.871 [0.840, 0.901] | >= 0.80 | pass |
| | (b) B-std (GRU, F2) AUC drop, P-std to P-lm (2 s) | 0.284 [0.250, 0.318] | >= 0.05, CI > 0 | pass |
| | same drop to P-phase (reimplementation, unverified) | 0.403 [0.367, 0.442] | info only | n/a |
| **G1 overall** | (a) or (b) | | | **PASS** (with caveats below) |
| **G2** formulation viable | CR minus B-std on P-std (non-inferiority) | -0.202 [-0.248, -0.165] | >= -0.02 | **fail** |
| | CR minus B-lm, P-lm AUC at 2 s | 0.002 [-0.019, 0.023] | >= +0.02, CI > 0 | fail |
| | CR minus B-lm, IPCW Brier at 4 s | -0.003 [-0.006, -0.000] | < 0, CI excl. 0 | pass (small) |
| **G2 overall** | non-inferior AND (AUC gain OR Brier lower) | | | **FAIL** (non-inferiority fails) |
| **G3** ego speed sits in lambda_pass | GRU change in concordance when ego is added (F2 - F1): cause 1 / cause 2 | -0.039 [-0.053, -0.028] / -0.007 [-0.015, +0.000] | cause-2 loss >= 2x cause-1 loss, > 0 | **fail** |
| **G4** censoring matters in JAAD | Aalen-Johansen minus naive crossing incidence at 3 s (all JAAD peds, entry origin) | 0.80 pp [0.65, 0.99] | >= 3 pp, CI > 0 | **fail** |

(Negative means adding the ego features did not help. Both changes are negative here, clearly so for cause 1; so the "loss from removing ego" that G3 needs is zero or negative for both causes.)

## Decision (pilot.md section 3)
G0 passed narrowly after one repair (model-rated): G1 passes, G2 fails, G3 fails, G4 fails.
- "G0 and G1 pass, G2 fails" gives the **measurement paper** outcome (audit + exposure decomposition + landmark protocol; the formulation reported as a tool, not as a better model).
- "G3 fails": drop H3 from the headline.
- "G4 fails": JAAD becomes secondary; the censoring claim narrows to typed outcomes.
- The stop rule (G1, G2 and G4 all fail) is **not** triggered, because G1 passes.

**G0 is provisional.** It was done by a model rater, not by you, and it passed only on a re-check after repairing the typing rule (it failed once, not twice, so the stop rule is not triggered). A human pass is still advisable. The tables below are the OLD-typing run; the repaired-typing re-run is in `results_P7_repaired_typing.md`.

## What the numbers do and do not support

**G1 (supported, but narrower than the headline).**
- Exposure-type features alone (ego speed/acceleration + box height/growth) give AUC 0.87 on the benchmark windows, about as high as the full-feature model (0.88). On landmarks the same B-std models give 0.48 (F0), 0.55 (F1), 0.59 (F2): they do not transfer to an unanchored sampling scheme. So benchmark-window AUC is strongly shaped by the window construction. This holds across all 3 seeds.
- It does **not** show that the signal is "time until the car passes". F0 includes box height and growth, which carry pedestrian-distance information; I ran no speed-only model and no mediation test (E2b partial R2 not run). The drop from P-std to P-lm also mixes in a train/test mismatch (B-std was trained on event-anchored windows only), so the drop is not purely an exposure effect.
- Exposure proxies still carry signal on landmarks: B-lm with F0 only reaches 0.70 AUC at 2 s (CR F0: 0.73), against 0.78 for F1.
- P-phase: B-std falls to 0.475 [0.431, 0.520], below chance. That is far lower than the 0.79 the temporal-validity write-up reports for its control. My control is a reimplementation I could not check against that repository, so I do not rely on it.

**G2 (fails, with unstable seeds).**
- CR scored by its 4 s crossing probability gets 0.676 [0.636, 0.711] on benchmark windows vs 0.878 [0.848, 0.908] for B-std. Per seed, CR (GRU, F2) gives 0.479, 0.786, 0.762 (seed 0 stopped early at epoch 20 with a worse validation NLL), so the seed mean is unreliable; even the two good seeds are about 0.1 below B-std. The pre-registered rule uses the mean, and it fails.
- On landmarks, CR and the binary landmark baseline are statistically indistinguishable on AUC at 2 s (0.002 [-0.019, 0.023]); against the stricter 2-second binary baseline CR is slightly lower (-0.017 [-0.038, 0.005], CI includes 0). Only the 4 s Brier score favours CR (-0.0034). The pilot gives no evidence that the competing-risks head ranks crossing better than a binary landmark classifier. Its remaining advantage is a full time-to-event distribution, which these metrics do not reward.
- Per-model numbers for S-cens, F0/F1/F2 and both encoders are in `results/pie_all_models.csv` and `results/pie_gru_per_seed.csv`.

**G3 (fails).** Adding ego speed/acceleration to the box features lowered cause-1 concordance (0.757 to 0.718, CI of the change excludes 0) and left cause 2 unchanged within noise (0.917 to 0.911). At face value this argues against H3 in this setup. Caveat: the PIE train split (set01/02/06) is much smaller than the test set (set03), so ego speed may simply not generalise across sets; F2 models also vary more between seeds.

**G4 (fails at the pre-registered horizon).** Over all of JAAD, 16% of tracks are censored before 3 s, but the effect on crossing incidence at 3 s is only about +0.8 pp (Aalen-Johansen 7.7% vs naive 6.9%), because the population is dominated by extra pedestrians who almost never cross. In the behaviour-annotated subset (n = 412 with a landmark) no track is censored before 3 s, so the difference is zero. A secondary landmark-pooled check (sanity.py) gives about +1.0 pp, with 28% of landmarks censored before 3 s. The JAAD model check below is also close to null.

JAAD test landmarks (F1 features, mean of 3 seeds, no CIs):

| head | enc | AUC@2s | Brier@4s | mean pred @4s | IPCW observed @4s |
|---|---|---|---|---|---|
| cr | LR | 0.632 | 0.131 | 0.314 | 0.080 |
| cr | GRU | 0.852 | 0.063 | 0.085 | 0.080 |
| naive | LR | 0.653 | 0.123 | 0.301 | 0.080 |
| naive | GRU | 0.848 | 0.062 | 0.071 | 0.080 |
| blm | LR | 0.785 | 0.213 | 0.454 | 0.080 |
| blm | GRU | 0.856 | 0.069 | 0.075 | 0.080 |

For the GRU rows, CR, Naive-cens and B-lm have the same discrimination (0.85-0.86). Calibration-in-the-large at 4 s: observed 0.080 (IPCW); CR 0.085, Naive-cens 0.071, B-lm 0.075. The direction matches H4 (Naive-cens under-predicts) but the gaps are small and have no uncertainty estimate. LR hazard rows are under-trained; ignore them.

## Deviations and limitations (full list in `deviations.md`)
- G0 done by a model rater only (see `results_P6_G0.md`); the typing rule used in the tables below is the one that FAILED G0 and was later repaired.
- B = 1,000 bootstrap resamples (the pilot spec is silent; the full study says 2,000-10,000). Only 3 seeds; CR F2 shows seed instability.
- E-LR hazard models hit the 80-epoch cap and are under-trained; gates use E-GRU, as set in the frozen config. The LR and GRU conclusions differ, so the encoder choice matters.
- The G2 Brier criterion is at 4 s (B-lm's horizon), not integrated, because binary models give one horizon only. I added a 2-second binary baseline (B-lm-2s) that is not in the frozen config; it is reported as an extra and changes no gate.
- Concordance is an unweighted Wolbers-type version (no IPCW) at tau = 4 s on landmarks of the same pedestrians (the clustered bootstrap handles the dependence).
- JAAD G4 uses an entry-time origin on all JAAD pedestrians; this choice affects the effect size and was varied only by the beh-only and landmark-pooled checks.
- Annotation features only: nothing here speaks to visual models.
- All training ran on the local RTX 3050 6GB (about 6 minutes); analysis (bootstrap) ran on CPU plus GPU for concordance.

## Suggested next steps
1. **Optional human G0 pass:** review `p0b_labels_model_rater.csv` (it shows my labels, so it is not blind) or label `p0b_sample.csv` fresh. G0 was already done once by a model rater (`results_P6_G0.md`).
2. If continuing: train the LR hazard models longer, use 5 seeds, and run a speed-only B-std to separate ego speed from the box-height cues in F0.
3. Check the phase-matched control against the temporal-validity repository's own numbers.

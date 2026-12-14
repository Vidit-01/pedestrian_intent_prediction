import hashlib, json, os
import pandas as pd
ROOT = r"C:\Users\Siddhesh\OneDrive\Desktop\Sweden\Final\pilot"
os.chdir(ROOT)
ok = hashlib.sha256(open('pilot_config.json', 'rb').read()).hexdigest() == open('pilot_config.sha256').read().strip()
g1 = pd.read_csv('results/g1_exposure.csv').set_index('name'); g2 = pd.read_csv('results/g2_formulation.csv').set_index('name')
g3 = pd.read_csv('results/g3_ego_by_cause.csv'); g4 = pd.read_csv('results/g4_jaad_censoring.csv', index_col=0)
jm = pd.read_csv('results/jaad_models.csv')


def f(r):
    return f"{r.est:.3f} [{r.lo:.3f}, {r.hi:.3f}]"


def md(df):
    s = '| ' + ' | '.join(df.columns) + ' |\n|' + '---|' * len(df.columns) + '\n'
    for _, r in df.iterrows():
        s += '| ' + ' | '.join(f'{x:.3f}' if isinstance(x, float) else str(x) for x in r.values) + ' |\n'
    return s


g3r = g3[g3.enc == 'GRU']
c1 = g3r[g3r.cause == 1].iloc[0]; c2 = g3r[g3r.cause == 2].iloc[0]
a4 = g4.loc['all']
jm2 = jm.rename(columns={'auc_2s': 'AUC@2s', 'brier_4s': 'Brier@4s', 'mean_pred_4s': 'mean pred @4s', 'ipcw_observed_4s': 'IPCW observed @4s'})

txt = f"""# Results: Phase 3 (gates G1-G4) and pilot decision

Run date: 2026-11-20. Test sets only for reporting (PIE set03; JAAD WACV test split). Pedestrian-clustered bootstrap, B = 1,000, 95% percentile CIs, paired across models; each model value is the mean of 3 seeds. Code: `code/p3_analysis.py` (plus `sanity.py`, `perseed.py`). Frozen config hash unchanged since P0: {'yes' if ok else 'NO'}. Tables: `results/*.csv`, `results/gates.json`.

## Gate table (thresholds from `pilot_config.json`, frozen before training)

| Gate | Quantity | Result | Pass condition | Outcome |
|---|---|---|---|---|
| **G0** event typing reliable | manual P0b labels | not run | agreement >= 90%, kappa >= 0.8 | **NOT RUN** (needs human labels and PIE videos) |
| **G1** exposure explains binary scores | (a) F0-only B-std AUC on P-std (GRU) | {f(g1.loc['a_F0_Bstd_AUCstd_GRU'])} | >= 0.80 | pass |
| | (b) B-std (GRU, F2) AUC drop, P-std to P-lm (2 s) | {f(g1.loc['drop_Pstd_to_Plm2s'])} | >= 0.05, CI > 0 | pass |
| | same drop to P-phase (reimplementation, unverified) | {f(g1.loc['drop_Pstd_to_Pphase'])} | info only | n/a |
| **G1 overall** | (a) or (b) | | | **PASS** (with caveats below) |
| **G2** formulation viable | CR minus B-std on P-std (non-inferiority) | {f(g2.loc['CR_minus_Bstd_AUCstd'])} | >= -0.02 | **fail** |
| | CR minus B-lm, P-lm AUC at 2 s | {f(g2.loc['CR_minus_Blm_AUClm2s'])} | >= +0.02, CI > 0 | fail |
| | CR minus B-lm, IPCW Brier at 4 s | {f(g2.loc['CR_minus_Blm_Brier4s'])} | < 0, CI excl. 0 | pass (small) |
| **G2 overall** | non-inferior AND (AUC gain OR Brier lower) | | | **FAIL** (non-inferiority fails) |
| **G3** ego speed sits in lambda_pass | GRU change in concordance when ego is added (F2 - F1): cause 1 / cause 2 | {c1.loss:+.3f} [{c1.lo:+.3f}, {c1.hi:+.3f}] / {c2.loss:+.3f} [{c2.lo:+.3f}, {c2.hi:+.3f}] | cause-2 loss >= 2x cause-1 loss, > 0 | **fail** |
| **G4** censoring matters in JAAD | Aalen-Johansen minus naive crossing incidence at 3 s (all JAAD peds, entry origin) | {a4.diff_pp:.2f} pp [{a4.lo_pp:.2f}, {a4.hi_pp:.2f}] | >= 3 pp, CI > 0 | **fail** |

(Negative means adding the ego features did not help. Both changes are negative here, clearly so for cause 1; so the "loss from removing ego" that G3 needs is zero or negative for both causes.)

## Decision (pilot.md section 3)
With G0 treated as pending: G1 passes, G2 fails, G3 fails, G4 fails.
- "G0 and G1 pass, G2 fails" gives the **measurement paper** outcome (audit + exposure decomposition + landmark protocol; the formulation reported as a tool, not as a better model).
- "G3 fails": drop H3 from the headline.
- "G4 fails": JAAD becomes secondary; the censoring claim narrows to typed outcomes.
- The stop rule (G1, G2 and G4 all fail) is **not** triggered, because G1 passes.

**This decision is provisional on G0.** If G0 fails twice, the table says to stop the competing-risks framing entirely. G0 is the one check I could not do.

## What the numbers do and do not support

**G1 (supported, but narrower than the headline).**
- Exposure-type features alone (ego speed/acceleration + box height/growth) give AUC 0.87 on the benchmark windows, about as high as the full-feature model (0.88). On landmarks the same B-std models give 0.48 (F0), 0.55 (F1), 0.59 (F2): they do not transfer to an unanchored sampling scheme. So benchmark-window AUC is strongly shaped by the window construction. This holds across all 3 seeds.
- It does **not** show that the signal is "time until the car passes". F0 includes box height and growth, which carry pedestrian-distance information; I ran no speed-only model and no mediation test (E2b partial R2 not run). The drop from P-std to P-lm also mixes in a train/test mismatch (B-std was trained on event-anchored windows only), so the drop is not purely an exposure effect.
- Exposure proxies still carry signal on landmarks: B-lm with F0 only reaches 0.70 AUC at 2 s (CR F0: 0.73), against 0.78 for F1.
- P-phase: B-std falls to {f(g1.loc['Bstd_F2_GRU_AUCphase'])}, below chance. That is far lower than the 0.79 the temporal-validity write-up reports for its control. My control is a reimplementation I could not check against that repository, so I do not rely on it.

**G2 (fails, with unstable seeds).**
- CR scored by its 4 s crossing probability gets {f(g2.loc['CR_AUCstd'])} on benchmark windows vs {f(g1.loc['Bstd_F2_GRU_AUCstd'])} for B-std. Per seed, CR (GRU, F2) gives 0.479, 0.786, 0.762 (seed 0 stopped early at epoch 20 with a worse validation NLL), so the seed mean is unreliable; even the two good seeds are about 0.1 below B-std. The pre-registered rule uses the mean, and it fails.
- On landmarks, CR and the binary landmark baseline are statistically indistinguishable on AUC at 2 s ({f(g2.loc['CR_minus_Blm_AUClm2s'])}); against the stricter 2-second binary baseline CR is slightly lower ({f(g2.loc['CR_minus_Blm2s_AUClm2s'])}, CI includes 0). Only the 4 s Brier score favours CR ({g2.loc['CR_minus_Blm_Brier4s'].est:+.4f}). The pilot gives no evidence that the competing-risks head ranks crossing better than a binary landmark classifier. Its remaining advantage is a full time-to-event distribution, which these metrics do not reward.
- Per-model numbers for S-cens, F0/F1/F2 and both encoders are in `results/pie_all_models.csv` and `results/pie_gru_per_seed.csv`.

**G3 (fails).** Adding ego speed/acceleration to the box features lowered cause-1 concordance ({c1.C_F1:.3f} to {c1.C_F2:.3f}, CI of the change excludes 0) and left cause 2 unchanged within noise ({c2.C_F1:.3f} to {c2.C_F2:.3f}). At face value this argues against H3 in this setup. Caveat: the PIE train split (set01/02/06) is much smaller than the test set (set03), so ego speed may simply not generalise across sets; F2 models also vary more between seeds.

**G4 (fails at the pre-registered horizon).** Over all of JAAD, {100*a4.frac_censored_before_3s:.0f}% of tracks are censored before 3 s, but the effect on crossing incidence at 3 s is only about +0.8 pp (Aalen-Johansen {100*a4.AJ_CIF_cross_3s:.1f}% vs naive {100*a4.naive_prop_3s:.1f}%), because the population is dominated by extra pedestrians who almost never cross. In the behaviour-annotated subset (n = 412 with a landmark) no track is censored before 3 s, so the difference is zero. A secondary landmark-pooled check (sanity.py) gives about +1.0 pp, with 28% of landmarks censored before 3 s. The JAAD model check below is also close to null.

JAAD test landmarks (F1 features, mean of 3 seeds, no CIs):

{md(jm2)}
For the GRU rows, CR, Naive-cens and B-lm have the same discrimination (0.85-0.86). Calibration-in-the-large at 4 s: observed 0.080 (IPCW); CR 0.085, Naive-cens 0.071, B-lm 0.075. The direction matches H4 (Naive-cens under-predicts) but the gaps are small and have no uncertainty estimate. LR hazard rows are under-trained; ignore them.

## Deviations and limitations (full list in `deviations.md`)
- G0 unrun (see above); typing is provisional.
- B = 1,000 bootstrap resamples (the pilot spec is silent; the full study says 2,000-10,000). Only 3 seeds; CR F2 shows seed instability.
- E-LR hazard models hit the 80-epoch cap and are under-trained; gates use E-GRU, as set in the frozen config. The LR and GRU conclusions differ, so the encoder choice matters.
- The G2 Brier criterion is at 4 s (B-lm's horizon), not integrated, because binary models give one horizon only. I added a 2-second binary baseline (B-lm-2s) that is not in the frozen config; it is reported as an extra and changes no gate.
- Concordance is an unweighted Wolbers-type version (no IPCW) at tau = 4 s on landmarks of the same pedestrians (the clustered bootstrap handles the dependence).
- JAAD G4 uses an entry-time origin on all JAAD pedestrians; this choice affects the effect size and was varied only by the beh-only and landmark-pooled checks.
- Annotation features only: nothing here speaks to visual models.
- All training ran on the local RTX 3050 6GB (about 6 minutes); analysis (bootstrap) ran on CPU plus GPU for concordance.

## Suggested next steps
1. **Do G0 (P0b) first:** label `p0b_sample.csv` (JAAD strips are ready in `p0b_jaad_strips/`; the 30 PIE videos need downloading). Everything above is conditional on it.
2. If continuing: train the LR hazard models longer, use 5 seeds, and run a speed-only B-std to separate ego speed from the box-height cues in F0.
3. Check the phase-matched control against the temporal-validity repository's own numbers.
"""
open('results_P3.md', 'w', encoding='utf-8').write(txt); open('pilot_results.md', 'w', encoding='utf-8').write(txt)
open('deviations.md', 'a', encoding='utf-8').write("""- D5: Bootstrap B=1000, 3 seeds. Extra baseline B-lm-2s added (not in frozen config). G2 Brier criterion evaluated at 4 s.
- D6: E-LR hazard heads hit the 80-epoch cap (under-trained); gates evaluated on E-GRU as pre-specified in config.
- D7: P-phase control is my reimplementation and was not verified against the temporal-validity repository.
- D8: WACV windows built without WACV's extra filters; counts differ from published window counts.
- D9: Concordance is unweighted Wolbers-type at tau=H; JAAD G4 uses entry-time origin on all JAAD pedestrians.
""")
print("ok", ok)

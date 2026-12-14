# Agent prompt: Cue-Bottleneck Head (CBH): multi-domain heads and 7B

## What CBH is (fixed design)

```
video → frozen VLM → hidden state at a fixed (location, layer) per cue → linear cue head → cue probability (soft)
      → CBH reader: L2 logistic regression on the 5 cue logits → P(cross)
```

- **Cues:** walking, signal, crosswalk, looking, intersection.
- **Heads:** the probe-study pipeline (scaler → PCA 256 → L2 logistic regression). They are trained on **cue labels only**.
- **Reader:** trained on crossing labels, using **cross-fitted** head probabilities on its training set.
- **Nothing is binarised. The VLM never reads cue sentences.** No speed input anywhere.
- **CBH-3B-PIE = the existing SCR-probe-all-3B** (PIE-only heads). It's the reference.

## Ground rules

- Models: Qwen2.5-VL-3B (rev 6628554) and 7B (rev cc594898), frozen; the frozen views and prompts from the main study; fp16 with the fp32 output layer (D14) and NaN retry.
- Work in `cbh/`. Log deviations as CB-01, CB-02, ….
- Every learned component (heads, readers) uses clip-grouped cross-fitting on its training data.
- **Order:**
  1. Stage 0 smoke test and costing, then **stop for my approval**.
  2. Commit `cbh/prereg_cbh.md` and `cbh/frozen_cbh.json` **before any PIE-test or JAAD-test CBH score** from the new heads or 7B.
  3. Run the extraction and analysis.
  4. Report and stop.
- **Already seen (descriptive only):** CBH-3B-PIE on PIE test and JAAD test (§21.6, SCR). The new confirmatory tests are H5–H7.

---

## Stage 0 — smoke test and costing (Kaggle, small)

1. **JAAD train and val:** confirm frames and crops exist for JAAD-beh train and val with the same S1 window rule (build them if not, same code as the JAAD study). Report the counts (tracks, crossers, clips).
2. **3B feature extraction smoke** on 10 JAAD train tracks, reusing the probe-study extraction code unchanged:
   - **Passes:** walking (person crop), signal (scene crop), crosswalk (full frame), looking (person crop), intersection (full frame).
   - **Locations:** the frozen primary (location, layer) per cue from `../probe/frozen_probe.json` only.
   - **Checks:** hook equality against the unhooked score (≤ 0.02 given the GPU-card effect), no NaN.
3. **7B feature extraction smoke** on 10 PIE val tracks:
   - all 26 location/layer/feature combinations, as in the probe study, mapped to 7B's layer count (record the indices);
   - the same checks.
4. **Cost:** seconds per pass, then projected GPU-hours for:
   - (a) 3B on JAAD train + val;
   - (b) 7B on PIE train + val + test, all combinations;
   - (c) 7B on JAAD test, frozen-location features only.

**Stage 0 report, then stop.**

---

## Stage 1 — multi-domain heads (3B)

**Extraction:** 3B features for JAAD-beh train and val at the frozen probe locations, all 5 passes.

**Heads:**
- **CBH-3B-MD:** heads trained on **PIE train + JAAD train pooled**, at the **frozen PIE locations** (no re-selection, so it stays comparable). C is chosen by clip-grouped CV on the pooled training set.
- **CBH-3B-JAAD (secondary, leave-one-dataset-out):** heads trained on JAAD train only.

**Reader:**
- The CBH reader is trained on PIE train + JAAD train pooled, with cross-fitted head probabilities. **No dataset indicator** (it wouldn't exist at deployment).
- Variant: with a per-dataset intercept (secondary). It doesn't change AUC within a dataset; report it for calibration only.

**Evaluation:**
- PIE test and JAAD test: AUC with clip-bootstrap CI.
- Per-cue head AUC and yes-rate against prevalence.
- CBH-3B-JAAD: report it on PIE test (LODO).

## Stage 2 — CBH at 7B

- **Extraction:** 7B features for PIE train, val and test at all location/layer/feature combinations. Also extract 7B on JAAD train + val + test at the selected locations, after selection (below).
- **Selection:** choose the primary (location, layer, feature set) per cue on **PIE val** by AUC, exactly as the probe study did. **Freeze** it in `frozen_cbh.json` before any test feature is used.
- **CBH-7B-PIE:** heads on PIE train; reader on PIE train (cross-fitted).
- **CBH-7B-MD** (if the JAAD 7B extraction fits the budget): as in Stage 1.

## Stage 3 — hypotheses (pre-registered)

**Family F1 (Holm):**
- **H5, transfer:** CBH-3B-MD − CBH-3B-PIE > 0 on **JAAD test**.
- **H6, transfer beats direct:** CBH-3B-MD − R0-C2-3B > 0 on **JAAD test** (R0-C2-3B on JAAD = 0.630).
- **H7, 7B:** CBH-7B-PIE − R0-C2-7B > 0 on **PIE test** (R0-C2-7B = 0.708).

**Non-inferiority (separate):**
- **H5b:** CBH-3B-MD − CBH-3B-PIE on **PIE test** has its lower 95 % bound > −0.02. Pooling with JAAD must not damage PIE.

**Secondary, descriptive:**
- CBH-7B-PIE − SCR-native-7B.
- CBH-7B against R1 (closure).
- CBH-7B-MD on JAAD test.
- CBH-3B-JAAD on PIE test (LODO).
- By size tercile.

## Stage 4 — the ablation table (CPU, from existing and new outputs)

One table, PIE test and JAAD test columns, 3B and 7B where available, rows grouped by design choice:

| Group | Rows |
|---|---|
| Cue source | native yes/no score vs head on hidden state |
| Interface | binary vs soft |
| Reader | frozen R1 (fitted on binary truth) vs learned CBH reader vs VLM reading cue sentences (R4) vs text route (walk pilot T-est) |
| Write vs read | activation write (inert) vs head readout |
| Training domain | PIE-only vs multi-domain heads |

**References:** R0-C2, R0-C1 (flagged leakage-prone), G, **G6 (speed-free box geometry)**, R1 (oracle ceiling). Add phase-matched rows from the SCR-PM run when it's in.

**Also:** the CBH reader coefficients per model, and one figure, AUC by route for 3B and 7B on PIE and JAAD.

## Stage 5 — report and stop

`cbh/results_cbh.md` with:
- Stages 0–4;
- F1 with Holm-adjusted p, and H5b;
- the decision row below;
- deviations;
- GPU-hours used.

| Result | Paper claim |
|---|---|
| H5 and H6 hold, H5b holds | CBH transfers when its heads see both domains, and beats the direct VLM on JAAD |
| H7 holds | CBH works at two scales, and fixes 7B's readout failure |
| H5 fails | Linear cue heads don't transfer even with mixed training. Report it as the method's main limitation |
| H7 fails | CBH's benefit is 3B-specific; the 7B direct answer already uses what its heads would add |

**Budget:** if Stage 0 projects more than 12 GPU-hours in total, give me the split and wait. Priority: 3B JAAD train/val first, then 7B PIE, then 7B JAAD.

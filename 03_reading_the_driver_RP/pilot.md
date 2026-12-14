# Pilot: Experimental Requirements

**Question the pilot answers:** does a pedestrian-intent model's reliance on vehicle-side signals (ego speed, box dynamics) jump when the observation window crosses the driver's deceleration onset $t_r$, after the known confounds are controlled?

- **Go:** a clear, confound-robust jump. Build the full leakage paper, with bottleneck fusion as its mechanism section.
- **No-go:** drop the bottleneck section, or the leakage thesis entirely if the E0 gates fail.

Two Kaggle notebooks, run in strict order:

| Notebook | Purpose | Est. compute | Output |
|---|---|---|---|
| **N1** `pilot_1_features` | Onsets, E0 gates, window index, frozen features | CPU part ~1–2 h; GPU ~3–5 h (1×T4) | Kaggle dataset: features, window index, gates, config |
| **N2** `pilot_2_bottleneck` | Bottleneck fusion grid, modality attribution, go/no-go | ~6–9 GPU-h (2×T4, seeds in parallel) | Results tables, plots, decision JSON |

A local step (**N0**) comes first: crop extraction on the RTX 3050. Decoding PIE video on Kaggle is not viable.

---

## 0. Prerequisites

### 0.1 Data
| Item | Source | Notes |
|---|---|---|
| PIE annotations | `aras62/PIE` (XML → `pie_database.pkl` via `pie_data.py`) | Use the official loader. It truncates at `crossing_point`. |
| PIE OBD / vehicle data | PIE `annotations_vehicle` | `OBD_speed` per frame (km/h), plus GPS speed and accelerations |
| PIE attributes | PIE `annotations_attributes` | crossing label, intersection, signalized, traffic direction, etc. |
| PIE traffic annotations | PIE `annotations` (traffic lights, vehicles) | Needed to exclude signal or lead-vehicle braking and to build placebo onsets |
| PIE videos | ~74 GB, sets 01–06 | **Local only (N0)** |
| WACV'21 benchmark code | `ykotseruba/PedestrianActionBenchmark` | Reference only. Reproduce its window protocol: `time_to_event: [30, 60]`, 16-frame obs, overlap 0.6 on PIE |

### 0.2 Software
- **Python 3.10+**
- **Core libraries:** PyTorch ≥ 2.1, `timm` or the official DINOv3 loader, numpy, pandas, pyarrow, scipy, scikit-learn, statsmodels (likelihood-ratio test), opencv-python, tqdm.
- **Attention backend:** PyTorch SDPA (memory-efficient kernel). **No FlashAttention-2 and no bf16 on T4; use fp16 AMP throughout.**

### 0.3 Hardware
| Stage | Hardware |
|---|---|
| N0 crop extraction | Local RTX 3050 + CPU (video decode) |
| N1 CPU part | Kaggle CPU (or the same GPU session) |
| N1 feature extraction | Kaggle 1×T4 |
| N2 training/attribution | Kaggle 2×T4: one seed per GPU, via two background processes or `CUDA_VISIBLE_DEVICES` |

### 0.4 Global config (written by N1 to `config.json`, read by N2; never redefined in N2)
```json
{
  "seed": 42,
  "fps": 30,
  "obs_len": 16,
  "tte_range_frames": [30, 60],
  "overlap_pie": 0.6,
  "onset": {
    "smoother": "savgol",
    "savgol_window_s": 0.5,
    "savgol_order": 2,
    "a_th_default": 0.7,
    "a_th_sweep": [0.3, 0.5, 0.7, 1.0],
    "T_min_default_s": 0.3,
    "T_min_sweep_s": [0.2, 0.3, 0.5],
    "delta_s": 0.2
  },
  "features": {
    "encoder": "dinov3_vitl16",
    "input_res": 224,
    "tokens_per_frame": "cls+8pooled",
    "dtype": "float16"
  },
  "matching": {
    "tte_bin_s": 0.25,
    "box_height_bins_px": [0, 40, 60, 90, 140, 10000],
    "max_reuse_per_negative": 2
  }
}
```

---

## N0 — Local crop extraction (RTX 3050)

**Goal:** **scale-normalised** pedestrian crops for every annotated frame of every PIE pedestrian track that appears in any window.

> **Terminology.** These crops are pedestrian-centred with a fixed scale per track. They are **not** background-motion-stabilised, so background parallax and ego-motion cues survive in the margin pixels, and DINOv3 can encode them. True camera stabilisation (background homography) is a separate variant in the full study.

1. Decode each video once with OpenCV, and keep only the frames that some pedestrian track needs.
2. **Crop:**
   - Expand the bounding box by 1.5× in height and 2× in width (context margin), clipped to the image.
   - Pad to square and resize to 224×224.
   - Normalise scale by centring on the box centre and fixing the crop scale per track. Keep the scale constant within each track, using its median box height, so ego-motion zoom doesn't leak through crop scale. Store the per-frame scale factor separately.
3. **Save:** JPEG quality 92, sharded per track, under `crops/{set}/{video}/{ped_id}/{frame:05d}.jpg`. Also save `crops_index.parquet` with columns (ped_id, frame, set, video, bbox, crop_scale, occlusion).
4. **Upload:** the crops dataset to Kaggle. Expect ~4–6 GB.

**Acceptance checks:**
- Spot-check 50 random crops by eye.
- 100% of the frames referenced in the window index must exist.

---

## N1 — Onsets, gates, window index, features

### N1.1 Track table
For each PIE pedestrian, build a per-frame table with:
- frame, bbox, occlusion, `cross` action label, `crossing_point`, and track start and end;
- OBD speed (km/h → m/s), heading/acceleration if available;
- the traffic-light state for the ego lane, and a lead-vehicle-present flag.

The label is the WACV'21 crossing **action** label, not the intention probability.

### N1.2 Deceleration onset $t_r$
Per track, over the interval $[t_{\text{appear}},\ t_{\text{event}}]$, where $t_{\text{event}}$ is `crossing_point`, or the track end for non-crossers:

1. Smooth $v(t)$ with Savitzky–Golay (0.5 s window, order 2) and differentiate to get $a(t)$.
2. $t_r$ = the first frame where $a(t) < -a_{\text{th}}$ holds for at least $T_{\min}$, with the speed at onset ≥ 1 m/s.
3. **Exclusions:**
   - If an ego-lane red or amber light is active at onset, or a lead vehicle is within the annotated near zone, mark the onset **non-pedestrian**. It is excluded from $t_r$ and kept as a **placebo onset**.
4. **Strata:**
   - *reacting*: valid pedestrian $t_r$;
   - *non-reacting*: moving with no onset;
   - *stationary*: speed < 0.5 m/s at appearance.
5. **Sweep:** compute $t_r$ for every $(a_{\text{th}}, T_{\min})$ in the config. Per track, set $[t_r^-, t_r^+]$ = the min and max of $t_r$ over the sweep, widened by the validated median timing error once N1.3 is done.
6. **Causal (online) detector:** repeat steps 1–2 with a **one-sided** filter (causal Savitzky–Golay or EMA, no future frames). Store `t_r_online` and the detection delay `t_r_online − t_r_default`. The pilot itself uses the oracle onset; the online onset is stored for the full study's oracle-vs-online comparison.
7. **Output:** `onsets.parquet` (ped_id, stratum, t_r per sweep cell, t_r_default, t_r_lo, t_r_hi, t_r_online, attribution label (after N1.3), placebo_onsets list).

> **Variable name.** Until attribution is done, $t_r$ is an **ego deceleration onset**, not yet a "reaction to the pedestrian".

### N1.3 Onset validation (manual; can be done offline in parallel)
- **Sample:** 100 reacting tracks plus 20 non-reacting tracks, stratified across sets.
- **Two annotators**, each watching the video independently, mark the frame where the car visibly starts slowing (pitch, scene flow).
- **Report:**
  - inter-annotator agreement: median absolute difference (frames), and ICC(2,1);
  - detector vs. consensus: precision and recall of onset existence, plus median absolute timing error;
  - OBD–video lag, estimated by cross-correlating OBD acceleration with visual scene-flow magnitude on 10 clips. Apply a global shift if |lag| > 3 frames.
- **Pedestrian attribution (mandatory).** For **every detected onset in the test split**, plus a stratified sample of 150 train onsets, two annotators independently view −2 s to +1 s around the onset and label it:
  1. **pedestrian-responsive**: no other plausible cause, and the target pedestrian is near or approaching the road;
  2. **non-pedestrian**: cut-in, speed bump, turn or intersection approach, other obstacle, or general slowing;
  3. **ambiguous**.
- **Attribution report:**
  - Cohen's κ;
  - the share in each class;
  - detector precision for "pedestrian-responsive".
- **Downstream use:**
  - The **high-confidence subset** (both annotators say pedestrian-responsive) is used for the primary analysis.
  - All detector onsets are analysed in parallel and labelled "ego deceleration onset".
  - Non-pedestrian onsets join the **placebo** set.
- **Output:** `onset_validation.json`, `onset_attribution.parquet`.

### N1.4 Window index
Generate windows with the WACV'21 protocol: 16-frame observation, end frame 30–60 frames before $t_{\text{event}}$, overlap 0.6. Then tag every window:

| Field | Definition |
|---|---|
| `window_id`, `ped_id`, `start`, `end`, `label` | standard |
| `tte` | $t_{\text{event}} - \text{end}$ (frames) |
| `time_to_track_end` | track end − end (frames) |
| `delta` | $t_r - \text{end}$ (s), computed for default, lo and hi onsets; NaN if no $t_r$ |
| `regime` | `pre` if end ≤ $t_r^{-} - \delta$; `straddle` if start < $t_r$ ≤ end; `post` if start ≥ $t_r$; `none` if non-reacting; `stationary` |
| `box_h_end` | box height at the end frame |
| `occl_end`, `signalized`, `crosswalk`, `ped_motion_end` | covariates |
| `pseudo_onset` | for negatives: an onset drawn from the positives' $t_r$-relative distribution. Used for truncation, mask and length matching, **and for computing G2's post-onset features**, so that whether a track has an onset never encodes the label |
| `attribution` | `ped_hi` / `ped_any` / `nonped` / `ambiguous` / `none` |
| `tte_bin` | TTE in 0.25 s bins (for the matched-TTE primary comparison) |
| `placebo_delta` | time to the nearest placebo onset, if any |

**Matched index:**
- Re-sample negatives within cells of TTE (0.25 s) × time-to-track-end quantile × box-height bin. Exact cell matching, reuse capped at 2. **Positives are never dropped.**
- Write `matched` flags. Report the matched vs. unmatched composition: class balance, speed, box height and scene types.

**Splits:** use the PIE official train/val/test set split, at **track level** with no track in two splits. Evaluate the pilot on **test**. Use **val** only for early stopping.

**Output:** `windows.parquet`.

### N1.5 E0 gates (CPU) — **stop here on failure**
| Gate | Test | Pass condition |
|---|---|---|
| G0 Contamination | $\rho = \Pr[\text{end} > t_r]$ over standard test windows, crossing class | $\rho \ge 0.10$ |
| G1 Coverage/validity | Share of crossing tracks with a valid **high-confidence pedestrian-responsive** $t_r$; validation metrics; attribution κ | ≥ 30% coverage on `ped_hi` (report `ped_any` too), median timing error ≤ 0.3 s, ICC ≥ 0.7, attribution κ ≥ 0.6 |
| G2 Incremental signal | Nested logistic regression on matched windows.<br>• Base model: TTE + time-to-track-end + box height + scene covariates.<br>• Full model: + post-onset deceleration features (mean $a$ over the window frames after the onset; box-height growth rate after the onset). Positives use $t_r$; **negatives use their pseudo-onset**.<br>• **Track-clustered inference:** a cluster bootstrap (2,000 pedestrian resamples) of the log-likelihood improvement, *or* GEE with an exchangeable correlation clustered by track, plus a paired track-bootstrap ΔAUC.<br>• Leak check: a probe on "has real onset vs. pseudo-onset" alone must be at chance (AUC 0.45–0.55) | Clustered improvement CI excludes 0 (or GEE Wald p < 0.01) **and** ΔAUC CI excludes 0. Run on `ped_hi`; report `ped_any` |
| G3 Power | Count independent crossing **tracks** in the matched pre-reaction and straddle test sets. Simulate the minimum detectable paired ΔAUC (track-clustered bootstrap on G2 probe predictions) | MDE smaller than the G2 effect size |
| G4 Discontinuity (cheap) | Speed-only and box-only logistic models: AUC vs. $\Delta$ in 0.5 s bins over [−2, +3] s, at default, lo and hi onsets, and at placebo onsets | Step at $\Delta=0$ present across the sweep for ≥ 2 models; magnitude at pedestrian onsets vs. placebo onsets reported |

- **Output:** `gates.json`, containing all values, pass/fail, and plots (`g4_leakage_curves.png`).
- **If any of G0–G3 fails:** stop and write a one-page memo. G4 is reported, not gating, but it decides how the claim is framed (generic deceleration vs. driver judgement).

### N1.6 Frozen feature extraction (GPU, only if gates pass)
- **Encoder:** DINOv3 ViT-L/16, frozen, `eval()`, fp16 autocast.
- **fp16 sanity check:** run 50 random crops in fp32 and in fp16. Require mean cosine ≥ 0.999 on CLS and pooled tokens. If it fails, run in fp32 for the affected layers or blocks.
- **Per frame:** the CLS token, plus patch tokens adaptive-average-pooled to a 2×4 grid (8 tokens). That gives 9 tokens × 1024 dims.
- **Per window:** stack the 16 frames into an array of shape `(16, 9, 1024)` fp16.
- **Storage:** `features/{split}.npy` as a memory-mapped array, plus `feature_index.parquet` mapping window_id to row. Budget ~5–8 GB.
- **Throughput target:** ≥ 150 crops/s at batch 128. Log the measured number.
- **Determinism:** fixed seed, no data augmentation.

**Box and speed tracks** (stored in `windows.parquet` as arrays):
- **Box:** per-frame $(c_x, c_y, w, h)$ normalised by image size, plus per-frame deltas.
- **Speed:** per-frame OBD speed (m/s).
- **Truncated speed:** $\tilde v(t) = v(\min(t, t_r - \delta))$. For negatives, the same operation with `pseudo_onset`. For non-reacting tracks, unchanged. **No mask indicator is stored.**

### N1.7 N1 outputs (Kaggle dataset `pilot1-out`)
```
config.json
onsets.parquet
onset_validation.json
windows.parquet
gates.json
g4_leakage_curves.png
features/train.npy, val.npy, test.npy
feature_index.parquet
n1_log.txt   (versions, throughput, fp16 check, timings)
```

---

## N2 — Bottleneck fusion and modality attribution

### N2.1 Model
**Modality encoders:**
| Modality | Input | Encoder |
|---|---|---|
| Visual | `(16, 9, 1024)` DINOv3 tokens | Linear 1024→256, plus learned temporal position embeddings |
| Box | `(16, 8)` | MLP 8→256 per frame |
| Speed | `(16, 1)`, full **or** truncated | MLP 1→256 per frame |

**Fusion (MBT-style):**
- $L = 4$ layers, $d = 256$, 4 heads, dropout 0.1.
- Each modality runs self-attention within itself.
- Cross-modal exchange happens **only** through $B$ shared bottleneck tokens, starting at fusion layer $L_f = 2$.
- **Readout:** mean of the bottleneck tokens → MLP → logit.

**Modality dropout:**
- During training, each modality is independently replaced by a learned **null token sequence**, with $p = 0.3$.
- At least one modality is always kept.
- The same null tokens are used at attribution time.

**Required baselines** (same encoders, same training budget):
1. **Late fusion:** per-modality pooled vectors concatenated → MLP.
2. **Pairwise cross-attention fusion:** full cross-attention between all modalities, no bottleneck.

### N2.2 Training
- **Optimiser:** AdamW, lr 3e-4, wd 0.05, cosine decay, 30 epochs, batch 256, fp16 AMP.
- **Loss:** BCE with class weights (inverse frequency).
- **Early stopping:** on val AUC (patience 5). **No test-set selection.**
- **Training windows:** the standard train split, **unmatched**, to mirror common practice. Run the matched-train variant only if time remains.

### N2.3 Run grid
| Factor | Levels |
|---|---|
| Bottleneck width $B$ | 2, 16 |
| Speed input | full, truncated |
| Seed | 0, 1, 2 |
| Baselines | late fusion, pairwise cross-attention (speed full and truncated; 3 seeds each) |

That is 12 bottleneck runs plus 12 baseline runs = 24 runs. At ~10–20 min each on cached features, the total is ~6–8 GPU-h on 2×T4.

### N2.4 Evaluation sets (test split)
| Set | Definition |
|---|---|
| Standard | All WACV'21 test windows |
| Pre-reaction (matched) | `regime=pre` ∪ `regime=none`, matched negatives |
| Straddle (matched) | `regime=straddle`, matched negatives |
| Post (descriptive) | `regime=post` |
| Placebo | Windows straddling a placebo onset |

Report every metric on each set, **and** at the default, lo and hi onsets. Run each on the `ped_hi` attribution subset (primary) and on all onsets (secondary).

**Pre vs. straddle construction (critical).** Track-level resampling handles dependence between windows. It does **not** make the pre and straddle populations comparable. Two constructions:
- **Primary: matched-TTE across tracks.** Within each 0.25 s TTE bin, compare pre-reaction windows (from tracks whose $t_r$ falls later relative to the event) with straddling windows (from tracks whose $t_r$ falls within the window). Match or adjust for box height, pedestrian motion, occlusion and scene. Reason: within a single track, the pre window is always earlier (larger TTE) than the straddle window, so a pure within-track contrast is perfectly confounded with TTE.
- **Secondary: within-track.** For each reacting pedestrian with both a pre and a straddling window, take the paired difference, with TTE as a covariate in a mixed model (random intercept per track).

Report both. Base the decision (N2.7) on the primary construction, and require the secondary to agree in sign.

### N2.5 Metrics
- **Performance:** AUC (primary), F1, accuracy, balanced accuracy.
- **Uncertainty:** track-clustered bootstrap with 2,000 resamples, resampling pedestrians rather than windows.
- **Comparisons:** all comparisons **paired** on the same tracks (paired track bootstrap), Holm-corrected within each table.
- **Seeds:** report mean ± sd over 3 seeds, alongside the bootstrap CI of the seed-averaged predictions.

### N2.6 Modality attribution
- **Shapley values** over 3 modalities = $2^3 = 8$ subsets per window. A "removed" modality is replaced by its null tokens.
  - **Value function:** the **true-class logit margin** $f(x) = z_y(x) - z_{\neg y}(x)$ (for a single-logit binary head, $f = (2y-1)\cdot z$). This gives a consistent scale across positive and negative windows.
  - Values are averaged per set under the matched-TTE construction above.
  - Report $\phi_{\text{speed}}, \phi_{\text{box}}, \phi_{\text{visual}}$ per evaluation set, per $B$, per speed arm.
- **Leakage-shift statistic:**
$$\Delta\phi_m = \phi_m^{\text{straddle}} - \phi_m^{\text{pre}}$$
  with a paired track-bootstrap CI, for $m \in \{\text{speed}, \text{box}, \text{visual}\}$.
- **Ego-decodability probe (per modality):** a linear probe from each modality's encoder output to whether the ego is decelerating in the window (OBD-derived). Report probe AUC per set. This measures leakage per modality independently of the classifier.
- **Attention flow:** bottleneck attention mass per modality, **descriptive only** and never used as attribution.
- **Placebo comparison:** compute $\Delta\phi$ around placebo onsets as well.

### N2.7 Go / no-go decision (written to `decision.json`)

**Pre-specified primary comparison (pilot):** $\Delta\phi_{\text{speed}}$ and $\Delta\phi_{\text{box}}$, pre vs. straddle, under the **default onset**, on the **`ped_hi`** subset, with the **matched-TTE across tracks** construction, full-speed arm. Everything else is robustness: the lo/hi onsets, the placebo onsets, the within-track contrast, individual Δ bins, and all onsets.

> For the *paper*, the primary endpoint is different: E1's pre-vs-straddle AUC drop for established models (see `experimental_setup.md`). Δφ is primary only for this bottleneck go/no-go.

**GO** (proceed to the full leakage paper, with bottleneck fusion as the mechanism section) if **all** of the following hold:
1. On the primary comparison, $\Delta\phi_{\text{speed}} > 0$ **or** $\Delta\phi_{\text{box}} > 0$, with the CI excluding 0, at **both** $B=2$ and $B=16$. The within-track secondary must agree in sign.
2. The direction is stable across the default, lo and hi onsets.
3. With truncated speed, $\Delta\phi_{\text{speed}}$ is reduced, with the CI of the difference excluding 0.
4. The bottleneck model's AUC on the standard set is within the CI of the better baseline. Otherwise the instrument is measuring a weaker model.

**NARROW** (claim "generic deceleration", not "driver judgement") if 1–4 hold but the placebo $\Delta\phi$ is of similar size.

**NO-GO** (drop the bottleneck section and keep the leakage paper's simpler truncation design) if criterion 1 fails, or if the contributions flip sign between $B=2$ and $B=16$.

### N2.8 N2 outputs
```
results/runs.csv                 (one row per run × eval set × onset variant)
results/shapley.csv              (per run × set × modality)
results/delta_phi.csv            (with paired CIs)
results/ego_probe.csv
results/attention_flow.csv       (descriptive)
plots/auc_by_set.png
plots/shapley_pre_vs_straddle.png
plots/leakage_curve_bottleneck.png   (AUC vs Δ for the bottleneck arms)
decision.json
n2_log.txt
```

---

## Reproducibility and hygiene checklist
- [ ] A single `config.json` is the source of all hyperparameters. N2 asserts its hash matches N1's.
- [ ] Track-level splits. No pedestrian in more than one split.
- [ ] No test-set model selection.
- [ ] Mask-leak probe: a logistic model on truncation length or pattern alone has test AUC within [0.45, 0.55].
- [ ] Has-onset probe (real vs. pseudo-onset) at chance.
- [ ] Primary comparison and thresholds frozen in `config.json` before any test-set evaluation; deviations logged in `deviations.md`.
- [ ] Attribution labels completed before unblinding the test results.
- [ ] fp16 vs fp32 feature cosine ≥ 0.999 is logged.
- [ ] All seeds are fixed and logged: `torch`, `numpy`, `random`, and `torch.backends.cudnn.deterministic=True` where feasible.
- [ ] Library versions and GPU model are logged.
- [ ] Every number in the go/no-go decision traces to a CSV row.

## Risks specific to the pilot
| Risk | Mitigation |
|---|---|
| Too few straddle-window tracks after matching | G3 power check; pool lo and hi onsets for descriptive use only |
| Crop scale leaks ego motion | Fixed per-track crop scale in N0; scale factor stored, never fed to the model |
| Box deltas carry ego motion | Expected, and measured by the ego-decodability probe. Not removed in the pilot |
| Onsets not caused by the pedestrian | Attribution labels; primary analysis on `ped_hi` |
| Pre and straddle populations differ | Matched-TTE across-tracks primary; within-track secondary |
| Crop margins carry parallax / ego motion | Named "scale-normalised"; ego-decodability probe on visual tokens |
| Non-independent windows in G2 | Cluster bootstrap / GEE |
| Onset existence leaks the label | Pseudo-onsets for negatives in G2 features and truncation; has-onset probe at chance |
| DINOv3 checkpoint access or licence | Fallback: DINOv2-L (same pipeline); record which one was used |
| Kaggle 20 GB output limit | 9 tokens/frame in fp16. If over the limit, drop to CLS + 4 pooled tokens |
| 12 h session limit | N1 GPU stage < 5 h. N2 runs are independent and resumable from `runs.csv` |

## Timeline
| Day | Work |
|---|---|
| 1–2 | N0 crops (local); start manual onset validation |
| 3 | N1.1–N1.5 (CPU): gates. **Decision point.** |
| 4 | N1.6 feature extraction |
| 5–6 | N2 grid and attribution |
| 7 | Decision memo |
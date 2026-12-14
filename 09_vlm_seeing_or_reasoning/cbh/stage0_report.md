# CBH Stage 0 report: smoke tests and costing (11 Dec 2026)

Brief: `AGENT_PROMPT.md`. Deviations: `deviations_cbh.md` (CB-01 to CB-04). No CBH score has been computed on any
split; `prereg_cbh.md` and `frozen_cbh.json` are not yet written (they follow approval).

## 1. JAAD train and val data

Frames and crops for all 456 JAAD-beh tracks already exist (`jaad/data/kaggle_data`, built for the JAAD study; Kaggle
`sumeetnadkarni/pid-vlm-jaad-data`). The validity report is clean: 6,234 of 6,234 frames, 0 crop or frame failures.

| JAAD-beh (S1 window rule) | Tracks | Crossers | Clips |
|---|---|---|---|
| Train | 223 | 185 (83 %) | 117 |
| Val | 27 | 20 | 16 |

Train cue prevalences: walking 0.80, signal 0.215, crosswalk 0.70, looking 0.32, intersection 0.84. Only 38 train
tracks are non-crossers, so JAAD adds little crossing-label information to a pooled reader; it mostly adds cue-label
variety for the heads.

## 2. 3B smoke: 10 JAAD train tracks (`sumeetnadkarni/pid-vlm-cbh-s0-j3b`)

The probe-study kernel ran unchanged, at the probe layers [4, 9, 14, 18, 23, 27, 32, 36] with the frozen 3B views.

| Check | Result |
|---|---|
| Passes | 50 / 50; 0 missing, 0 OOM |
| NaN logits / fp32 retries / non-finite features | 0 / 0 / 0 |
| Hook equality, max abs(s_hooked − s_unhooked) | **0.0** (limit 0.02; the probe study's own check was ≤ 1e-6) |
| Against the JAAD study's cached native scores, max abs(Δs) | 0.045 (full 0.031, person 0.030, scene 0.045). This is a different session on a different card: the known GPU-card effect, not a hook effect |
| Determinism, 2 tracks re-run (Q, ENC, VIS features and s) | 0.0 everywhere |
| Video features independent of the question (same view, different cue) | 0.0 |
| Seconds per pass | full 6.09, person 0.75, scene 5.49 |
| Feature size | 0.33 MB per pass with VIS stored |

## 3. 7B smoke: 10 PIE val tracks, all 26 combinations (`rushabh26/pid-vlm-cbh-s0-p7b`, v2)

Layer map (CB-02): the 3B probe layers at the same relative depth on 7B's 28 decoder layers, **[3, 7, 11, 14, 18, 21,
25, 28]**. The 26 combinations are unchanged: ENC static/temporal, VIS × 8 layers × static/temporal, Q × 8 layers.

v1 crashed on its first pass. With the model split over two GPUs, layers on cuda:1 received a video-token index that
sat on cuda:0. Fix CB-04 moves the index to the layer's device; no values change. v2 results:

| Check | Result |
|---|---|
| Passes | 50 / 50 |
| NaN logits / fp32 retries / non-finite features | 0 / 0 / 0 |
| Hook equality, max abs(s_hooked − s_unhooked) | **0.0** |
| Against the cached 7B val scores (V7_D3), max abs(Δs) | **0.0** (same card type, exact) |
| Determinism, 2 tracks (Q, ENC, VIS and s) | 0.0 everywhere |
| Device map | 13 modules on GPU 0, 20 on GPU 1; peak 8.75 GB / 11.44 GB |
| Seconds per pass, hooked (unhooked) | full 7.57 (7.60), person 0.95 (0.91). Hooks cost nothing measurable |
| Feature size | 0.57 MB per pass (d = 3,584) |

## 4. Cost projection

Five passes per track (one per cue, at the frozen view):
- **3B** (JAAD views): 2 person + 2 full + 1 scene = **19.2 s per track**. The probe kernel runs two model copies in
  parallel, so a kernel-hour covers about 2 pass-hours.
- **7B** (frozen 7B views): 3 full + 2 person = **24.6 s per track**. There is one model across both GPUs, so there
  is no parallelism.

The figures below are Kaggle quota hours (session wall-clock), each with about 0.25 h per kernel for loading and
data extraction.

| Run | Tracks | Passes | Pass-hours | **Quota hours** |
|---|---|---|---|---|
| (a) 3B, JAAD train + val | 250 | 1,250 | 1.33 | **≈ 0.8** |
| (b) 7B, PIE train / val / test, all 26 combinations | 843 / 239 / 694 = 1,776 | 8,880 | 5.76 + 1.63 + 4.74 = 12.1 | **≈ 12.9** (3 kernels) |
| (c) 7B, JAAD test, frozen locations only | 206 | 1,030 | 1.41 | **≈ 1.7** |
| **Total** | | | | **≈ 15.4** |

Storage: (b) is about 5.1 GB of features (0.57 MB × 8,880). That is under Kaggle's 20 GB output cap but makes a slow
download; the train kernel alone is about 2.4 GB.

**The total is over the 12 GPU-h limit, so per the brief I am waiting.**

Split by your priority (3B JAAD, then 7B PIE, then 7B JAAD):

| Option | Contents | Quota h | What it leaves out |
|---|---|---|---|
| **A (recommended)** | (a) + (b) + (c), spread over three accounts (all quotas refresh tonight) | ≈ 15.4; about 6 h wall if run in parallel | Nothing |
| B | (a) + (b) | ≈ 13.7 | CBH-7B-MD and the 7B JAAD rows. H7 (PIE test) is unaffected |
| C | (a) + (b) with 7B heads trained on half of PIE train (422 tracks) | ≈ 10.8 | 7B JAAD. The 7B heads also see half the training data the 3B heads saw, which weakens the 3B-vs-7B comparison |

(b) cannot drop PIE train, because the 7B heads are trained on it. It also cannot drop combinations to save passes:
all 26 come from the same 5 passes.

Proposed account plan for A:
- rushabh26: 7B PIE train (≈ 6.0 h).
- yashdave12: 7B PIE val, then test (≈ 6.9 h); it holds the val and test data.
- sumeetnadkarni: 3B JAAD train + val, then 7B JAAD test (≈ 2.5 h); it holds the JAAD data.

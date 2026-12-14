# Results: Phase 2, published open-weight models on S1-S4 (BLOCKED, no scores obtained)

Run 2026-11-20. **No external-model number is reported in this file, and none has been substituted.** Everything below is what I verified and what blocked each model. Repos are cloned read-only in `ext_repos/` (not modified; none of their code was executed). There is no conda on this machine, so isolated environments would be `python -m venv`; only a small `gdown` venv was created (`venvs/gd`).

## What was verified
| Check | Result |
|---|---|
| All checkpoints load with `torch.load(weights_only=True)` | **Yes**, for Pedestrian Graph+ `pie-23-h2d`, `pie-23-VF`, `pie-23-VS`, `pie-23-IVFT-h2d` (72-108 tensors each) and Yao `all_relation_original_PIE.pth` (39 tensors). No full unpickling is needed for any of them. |
| Yao SF-GRU weights | Not touched (per the rules). |
| PIEPredict intention model | `data/pie/intention/context_loc_pretrained/model.h5` is a Keras 2.2.1 / TF-backend ConvLSTM: 15 observed frames of VGG16 context features + box, trained on the annotated `intention_binary` target (`seq_type: intention`). Readable with h5py; running it needs a rebuilt architecture or a legacy TF 1.x environment. |
| PG+ Google Drive "pre-processed data" | 22,083 files. The PIE part has 5,500 frames in `PIE/data` and 5,500 in `PIE/imgs`, covering **set01 and set02 only. There is no set03.** All are pickle files (restricted unpickling would be needed). |

## Why each model is blocked
**Common blocker: no set03 imagery or keypoints on this machine.**
- Every external model needs per-frame inputs derived from the PIE images (VGG16 context features for PIEPredict and Yao; pose keypoints for Pedestrian Graph+). The PIE videos are 1.3-1.7 GB files on the York server; the 19 set03 videos total about **27 GB**. Measured download speed from this machine: **2.9 MB/s**, so roughly **2.6 hours** on one stream. Free disk is **23 GB**, so videos would have to be downloaded, processed and deleted one at a time.
- Landmark scoring needs a 15- or 32-frame history ending at each of about 14,900 set03 landmarks, so extraction covers essentially all pedestrian-visible set03 frames. HTTP frame seeking (about 10 s per frame) is far too slow for that.

**Pedestrian Graph+ (`pie-23-h2d`, then VF / VS / IVFT-h2d)**
- Its own-window reproduction needs their benchmark-window data for **set03**. Their Drive sample has set01/set02 only, which are *training* sets in the official split, so it cannot be used for scoring or for the "all test IDs are set03" check.
- The keypoints in their pickles are **3D** (x, y, depth, confidence; 19 joints) from a pose pipeline whose code is not in the repo. The `h2d` checkpoints use the 2D channels, but "regenerating keypoints in their exact format" means reproducing an unreleased estimator and joint ordering. The F (forecast), V, S and I variants additionally need forecast keypoints, ego speed, segmentation maps and image crops.
- Their test script also needs the `pcpa_*` result pickles from the same Drive folder.
- Under your rule (windows must reproduce within 0.02 before landmark results are trusted), this model cannot get past the reproduction step with what is available.

**PIEPredict intention model (the control)**
- Needs VGG16 context-pad-resize features for every frame in each 15-frame history (set03 imagery, above), plus either a legacy-TF environment or a weight conversion verified to give identical outputs on 100 samples.

**Yao et al. (`all_relation_original_PIE.pth`)**
- The dataset class loads VGG16 context features (`saved_output/.../features_context_pad_resize/vgg16_none`), local box patches and traffic features (crosswalks, lights, signs). Traffic features are derivable from annotations I have; the VGG16 features again need set03 images.

**Yang et al. 2022 (optional)**: not attempted (the plan makes it conditional on items 1-3).

## What it would take to proceed (needs your decision)
1. Download the 19 set03 videos one by one (about 2.6 hours of transfer), extract the pedestrian context crops / keypoints needed, and delete each video afterward. This is the only practical route to set03 imagery.
2. Port PIEPredict's context pipeline (pad-resize crops, Keras VGG16 features) and the h5 weights; run Yao through its own repo code in a venv with an adapter in `code/ext/`.
3. Pedestrian Graph+: either locate the exact keypoint pipeline that produced their data, or accept it cannot be reproduced and drop it. I would not substitute a different pose estimator and call the result "Pedestrian Graph+".

I have not started the download: it is a multi-hour, about 27 GB transfer onto a disk with 23 GB free, and the payoff (some of the planned external models) depends on the porting steps above.

## Consequence for the decision
The external question ("do published window-trained models collapse on S3?") is **unanswered**, so decision branch (ii) vs (iii) cannot be chosen. Branch (iv) is what the pre-registered Gate A rule produces (see `results_P8_S1S4_5seeds.md`); this phase neither supports nor contradicts it.

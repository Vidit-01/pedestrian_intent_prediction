# Siddhesh: local-only research, structured by idea

Staged copy of everything that exists on this machine but not on the three GitHub branches
(`main`, `Siddhesh`, `yash` of Vidit-01/pedestrian_intent_prediction). **Nothing was committed, pushed
or moved.** Every source folder is untouched; this folder is a copy.

Checked against `origin/main` (a1f1938), `origin/Siddhesh` (68bafc4) and `origin/yash` (d994897), fetched read-only.

## What is already on GitHub (so not repeated here)

| Branch | Content |
|---|---|
| `main` | GRU baseline, ACIT code, JAAD data builders, docs |
| `Siddhesh` | `Siddhesh/` with Dense/Routed ViT (`routed_vit`), Pedestrian Graph+ and GTransPDM v1/v2 (`pedgraph`), kaggle A-C, results |
| `yash` | VLFM replication notebooks (Qwen2.5-VL / Gemma 3), CLIP baselines |

`routed_vit/` differs from the pushed copy only in line endings, so it has no folder here (no `02_`).

## Folders

| Folder | Research idea | Source on this machine | Note |
|---|---|---|---|
| `00_overview` | All ideas and results, report PDF | `Sweden/IDEAS_AND_RESULTS.md`, `Pedestrian_Intent_Detection.pdf` | Start here |
| `01_paper_reimplementations` | VIT-Ped faithful reimplementation, GTransPDM paper-literal v3 and ablation, kaggle D and E, round-2 results | `Sweden/Siddhesh/` (delta only), `draft.tex/pdf` | Only files absent from, or changed since, `origin/Siddhesh`. Six changed files are full copies: `build_notebooks.py`, `kaggle/C` notebook, `pedgraph/{fastdata,gtranspdm,net,run_gtrans}.py` |
| `03_reading_the_driver_RP` | Does ego-vehicle behaviour leak the crossing label? | `Sweden/RP/` | |
| `04_lia_jepa` | LIA-JEPA pilot on PIE | `Sweden/Satoru_Gojo/` | |
| `05_rf_jepa_and_rs_diagnostic` | RF-JEPA, simulator pilots, responsiveness-vs-stochasticity diagnostic | `Sweden/Sukuna/` | |
| `06_ice_prism` | Response signature across hypothetical vehicle behaviours | `Sweden/ICE/` | |
| `07_crossing_before_passing` | "Crossed before the car passed" label study | `Sweden/Final/` | Data, venvs, third-party repos and `ref_tv` excluded |
| `08_steering_replay` | Steering-replay Stage 0 | `Sweden/Steer/steering_replay_project/` | `Sukuna/steering_replay_project.zip` and `Steer/...zip` are the same size, so only the folder is kept |
| `09_vlm_seeing_or_reasoning` | "Seeing or Reasoning?": Qwen2.5-VL and InternVL3 audit, 7B scale-up, probes, soft-cue repair, SCR, CBH, cue graph, mechanistic pilot, temporal order, target grounding, matched timing audit | `Sweden/VLM/PID_vlm_audit/pilot/` | Keeps its own sub-study layout. The `jaad/` dataset clone is excluded. Its git history stays in the original folder (branch `sor-study`) |
| `10_retrieval_jepa_jaad` | Retrieval-JEPA on JAAD | `Sweden/VLM/PID_vlm_audit/retrieval_jepa_jaad/` | Model outputs excluded |
| `11_jepa_variants_jaad` | JEPA variants on JAAD | `Sweden/VLM/PID_vlm_audit/jepa_variants_jaad/` | Model outputs excluded |

## Exclusion rules (full list in `EXCLUDED_FILES.csv`, 567 files, about 18 GB)

- Feature and model binaries: `.npy .npz .pt .pth .pkl .h5 .parquet .tar`, videos (`.mp4`).
- Any other file over 5 MB (code, notebooks, reports and CSV/JSON up to 25 MB are kept).
- Folders: `.git`, `__pycache__`, `venvs`, `data_pie`, `ext_repos`, `ref_tv`, `jaad`, `cache`, `features`.
- `Sweden/Siddhesh/data` (13 GB, the upstream JAAD clone and caches) is not copied.

Excluded items are regenerable from code or datasets. Anything you want kept as a binary must
stay in its original folder or be re-added deliberately.

`COPIED_FILES.csv` maps every staged file back to its original path. A scan of the staged tree
found no `KGAT_` tokens.

## Before replacing the branch

1. The original folders are the only copy of the excluded binaries. Do not delete them.
2. `VLM/PID_vlm_audit/pilot/.git` holds the `sor-study` history (not copied). Keep it, or export it with `git bundle`.
3. `Sweden/Siddhesh/data` is needed to re-run the JAAD reimplementations.

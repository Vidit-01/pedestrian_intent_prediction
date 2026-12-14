# Reproducing the mechanistic pilot

Everything GPU-side runs as private Kaggle notebooks (2 × T4). Analysis runs on CPU (locally or as a Kaggle CPU notebook).
Credentials are never stored in this directory: set `KAGGLE_API_TOKEN` in your shell for the account that owns the
datasets, and call the CLI as `python -m kaggle`.

## Inputs

| Kaggle dataset | Content |
|---|---|
| `walk-pilot-s1`, `walk-pilot-s1v`, `walk-pilot-test` | PIE train / val / test samples (`samples_*_S1.jsonl`) and 16-frame clips at 672 px (built by `walk_pilot/`) |
| `mech-pilot-meta` | `kaggle_meta/mech_meta.json`: frozen prompt texts, B1 sentences, sample sha256 (data gate), track and pair lists, frozen test sites, C site and directions |
| `mech-pilot-labels` | `cues_{train,val,test}.csv` from `seeing_or_reasoning/` (labels; used only by the CPU analysis) |

Model: `Qwen/Qwen2.5-VL-3B-Instruct` at revision `66285546d2b821cf421d4f5eb2576359d3770cd3`, transformers 4.51.3 (installed by the notebook).

## Steps

```bash
cd VLM/PID_vlm_audit/pilot
python mech_pilot/build.py meta                       # writes kaggle_meta/ (checks the B1 minimal pairs with the tokenizer)
python -m kaggle datasets create -p mech_pilot/kaggle_meta      # or: datasets version -p ... -m "..."

# 1. smoke gate (V1-V6, timings); later stages only if gate.json passes
python mech_pilot/build.py kernel SMOKE && python -m kaggle kernels push -p mech_pilot/kernels/mech-pilot-smoke
# 2. Experiment A extraction (train + val) and B1 + B2 on val
python mech_pilot/build.py kernel A      && python -m kaggle kernels push -p mech_pilot/kernels/mech-pilot-a
python mech_pilot/build.py kernel B1+B2  && python -m kaggle kernels push -p mech_pilot/kernels/mech-pilot-b1-b2
# 3. A probes (CPU notebook reading the A kernel's output)
python mech_pilot/build.py cpu mech-pilot-a-probes a_probes.py mech-pilot-a
python -m kaggle kernels push -p mech_pilot/kernels/mech-pilot-a-probes
# 4. B val analysis -> results/frozen_sites.json; copy the sites into mech_meta.json
#    (frozen_b1_sites = union of the B1 lists, frozen_b2_sites = union of the B2 lists), new dataset version
python mech_pilot/analysis/b_analysis.py val <downloaded b1-b2 output dir>
# 5. confirmation on test with the frozen sites
python mech_pilot/build.py kernel B1+B2 'B1_SPLIT = "test"' 'B2_SPLIT = "test"'
python -m kaggle kernels push -p mech_pilot/kernels/mech-pilot-b1-b2-test
python mech_pilot/analysis/b_analysis.py test <downloaded b1-b2-test output dir>
# 6. (only if a site is confirmed) steering: add META["c"] = {site, dirs{md, lr}} from results/a_directions_train.npz
python mech_pilot/build.py kernel C && python -m kaggle kernels push -p mech_pilot/kernels/mech-pilot-c
python mech_pilot/analysis/c_analysis.py <downloaded c output dir> alpha2      # first run (alpha fell back to 2, MP-05)
#    MP-05: alpha* recomputed on the finite val tracks (results/c_alpha_val.json) = 0.5; test re-run at that alpha
python mech_pilot/build.py kernel C 'C_ALPHA_FIXED = 0.5' && python -m kaggle kernels push -p mech_pilot/kernels/mech-pilot-c-fixed
python mech_pilot/analysis/c_analysis.py <downloaded c-fixed output dir>           # primary C result -> results/c_test.json
# 7. tables, coincidence, figures, GPU accounting
python mech_pilot/analysis/a_tables.py
python mech_pilot/analysis/coincidence.py
python mech_pilot/analysis/figures.py
python mech_pilot/analysis/gpu_usage.py
```

Each GPU notebook writes `run_log.txt`, `gpu_log.csv` (nvidia-smi every 30 s) and `run_summary.json` (wall hours, GPU-hours).
Determinism: CUBLAS workspace `:4096:8`, deterministic cuDNN, TF32 off; the A stage re-extracts 3 tracks per GPU and
stores the differences in `a_det_g*.json`.

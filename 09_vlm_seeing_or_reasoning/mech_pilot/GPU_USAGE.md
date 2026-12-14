# GPU usage

All GPU work ran as private Kaggle notebooks on one Kaggle account (2 × Tesla T4 per notebook). GPU-hours are
notebook wall time × number of GPUs (both GPUs are held for the whole notebook, including model download and set-up).
Utilisation is the mean `nvidia-smi` utilisation over samples where the GPU had memory allocated.

| Notebook | Work | GPUs | Wall h | GPU-h | Mean util % | Peak mem GB |
|---|---|---|---|---|---|---|
| mech-pilot-smoke | validation gate V1-V6 + timings | 2 × T4 | 0.10 | 0.20 | 83 | 11.8 |
| mech-pilot-a | Experiment A extraction (843 train + 239 val tracks) | 2 × T4 | 1.37 | 2.74 | 76 | 11.4 |
| mech-pilot-b1-b2 | B1 (48 val tracks) + B2 (40 val pairs), site discovery | 2 × T4 | 1.87 | 3.74 | 78 | 10.6 |
| mech-pilot-b1-b2-test | B1 (40 test tracks) + B2 (30 test pairs), frozen-site confirmation | 2 × T4 | 0.35 | 0.71 | 67 | 11.7 |
| mech-pilot-c | Experiment C steering: alpha selection on 60 val + 80 test tracks at alpha = 2 (NaN fallback, MP-05) | 2 × T4 | 0.71 | 1.42 | 90 | 10.5 |
| mech-pilot-c-fixed | Experiment C re-run on 80 test tracks at alpha* = 0.5 (MP-05) | 2 × T4 | 0.41 | 0.82 | 87 | 10.5 |

**Total: 9.63 GPU-h** (authorised budget 10–20 GPU-h; hard cap 20).

CPU-only work (not counted): the A probe grid ran as a Kaggle CPU notebook (`mech-pilot-a-probes`, about 74 min);
B/C analyses and figures ran locally.

**Account and hardware verification.** Every notebook is owned by the single account authorised for this pilot
(`siddheshnadkarni242`; the credential was supplied through the `KAGGLE_API_TOKEN` environment variable and is not
stored anywhere in this directory). Each notebook's `run_log.txt` records `nvidia-smi -L`: 2 × Tesla T4 in every run.
Each run_summary.json records torch 2.11.0+cu130 and transformers 4.51.3. No other account's quota was used.

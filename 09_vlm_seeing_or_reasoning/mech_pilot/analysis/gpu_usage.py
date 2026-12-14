"""GPU_USAGE.md from each kernel's run_summary.json and gpu_log.csv (nvidia-smi every 30 s). No credentials involved.
  python mech_pilot/analysis/gpu_usage.py"""
import json, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MP = os.path.join(HERE, "..")
RUNS = [("smoke", "mech-pilot-smoke", "validation gate V1-V6 + timings"),
        ("a", "mech-pilot-a", "Experiment A extraction (843 train + 239 val tracks)"),
        ("b1b2", "mech-pilot-b1-b2", "B1 (48 val tracks) + B2 (40 val pairs), site discovery"),
        ("b1b2_test", "mech-pilot-b1-b2-test", "B1 (40 test tracks) + B2 (30 test pairs), frozen-site confirmation"),
        ("c", "mech-pilot-c", "Experiment C steering: alpha selection on 60 val + 80 test tracks at alpha = 2 (NaN fallback, MP-05)"),
        ("c_fixed", "mech-pilot-c-fixed", "Experiment C re-run on 80 test tracks at alpha* = 0.5 (MP-05)")]


def main():
    rows, tot = [], 0.0
    for d, slug, what in RUNS:
        p = os.path.join(MP, "outputs", d)
        if not os.path.exists(os.path.join(p, "run_summary.json")):
            continue
        s = json.load(open(os.path.join(p, "run_summary.json")))
        g = pd.read_csv(os.path.join(p, "gpu_log.csv"), skipinitialspace=True)
        for c in ("util_gpu_pct", "mem_used_mib"):
            g[c] = pd.to_numeric(g[c], errors="coerce")
        busy = g[g.mem_used_mib > 0]
        rows.append(f"| {slug} | {what} | {s['ngpu']} × T4 | {s['kernel_hours']:.2f} | {s['gpu_hours']:.2f} | "
                    f"{busy.util_gpu_pct.mean():.0f} | {g.mem_used_mib.max() / 1024:.1f} |")
        tot += s["gpu_hours"]
    txt = ["# GPU usage", "",
           "All GPU work ran as private Kaggle notebooks on one Kaggle account (2 × Tesla T4 per notebook). GPU-hours are",
           "notebook wall time × number of GPUs (both GPUs are held for the whole notebook, including model download and set-up).",
           "Utilisation is the mean `nvidia-smi` utilisation over samples where the GPU had memory allocated.", "",
           "| Notebook | Work | GPUs | Wall h | GPU-h | Mean util % | Peak mem GB |", "|---|---|---|---|---|---|---|", *rows, "",
           f"**Total: {tot:.2f} GPU-h** (authorised budget 10–20 GPU-h; hard cap 20).", "",
           "CPU-only work (not counted): the A probe grid ran as a Kaggle CPU notebook (`mech-pilot-a-probes`, about 74 min);",
           "B/C analyses and figures ran locally.", "",
           "**Account and hardware verification.** Every notebook is owned by the single account authorised for this pilot",
           "(`siddheshnadkarni242`; the credential was supplied through the `KAGGLE_API_TOKEN` environment variable and is not",
           "stored anywhere in this directory). Each notebook's `run_log.txt` records `nvidia-smi -L`: 2 × Tesla T4 in every run.",
           "Each run_summary.json records torch 2.11.0+cu130 and transformers 4.51.3. No other account's quota was used."]
    open(os.path.join(MP, "GPU_USAGE.md"), "w", encoding="utf-8").write("\n".join(txt) + "\n")
    print("\n".join(rows), "\ntotal", round(tot, 2))


if __name__ == "__main__":
    main()

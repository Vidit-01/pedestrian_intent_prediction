"""One command from Kaggle result zips to pilot_report.md.
Usage: python ingest.py [zip ...]     (default: every outputs/pid_vlm_results_*.zip)
Each zip -> outputs/<run_tag>/ ; analysis -> outputs/<run_tag>/analysis/ ; then pilot_report.md.
Full runs are ordered main run first (qwen @672), then remediations in the order they were finished."""
import glob, json, os, subprocess, sys, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")
DATA = os.path.join(OUT, "data", "pie_val")
LABEL = {"qwen": "Qwen2.5-VL-3B", "internvl": "InternVL3-2B"}


def run(cmd):
    print(">", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


zips = sys.argv[1:] or sorted(glob.glob(os.path.join(OUT, "pid_vlm_results_*.zip")))
if not zips:
    sys.exit("no pid_vlm_results_*.zip in outputs/")
tags = []
for zp in zips:
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        tag = names[0].split("/")[0]
        bad = [n for n in names if n.startswith("/") or ".." in n.split("/") or not n.startswith(tag + "/")]
        if bad:
            sys.exit(f"{zp}: unexpected paths {bad[:3]}")
        z.extractall(OUT)
    print(f"{zp} -> outputs/{tag}/ ({len(names)} files)")
    tags.append(tag)

smoke_summary = os.path.join(OUT, "smoke", "g0_summary_smoke.json")     # Qwen @672 smoke (kernel run)
full_dirs, smoke_dirs = [], []
for tag in tags:
    mode, fam, w = tag.split("-")
    d = os.path.join(OUT, tag)
    scores = os.path.join(d, f"scores_{mode}.parquet")
    adir = os.path.join(d, "analysis")
    cmd = [sys.executable, os.path.join(HERE, "src", "analysis.py"), "--data", DATA, "--scores", scores, "--out", adir,
           "--label", f"{LABEL[fam]}, {w[1:]} px" + (" (smoke subset)" if mode == "smoke" else "")]
    if os.path.exists(smoke_summary) and fam == "qwen" and w == "w672":
        cmd += ["--smoke_summary", smoke_summary]
    own_smoke = os.path.join(d, "g0_summary_smoke.json")
    if mode == "smoke":
        cmd += ["--smoke_summary", own_smoke]
    else:
        cmd += ["--full_summary", os.path.join(d, f"g0_summary_{mode}.json")]
    run(cmd)
    (full_dirs if mode == "full" else smoke_dirs).append((tag, adir))

# main run first, then remediations by file time
full_dirs.sort(key=lambda t: (t[0] != "full-qwen-w672", os.path.getmtime(t[1])))
existing_full = [(os.path.basename(os.path.dirname(p)), os.path.dirname(p) + "/analysis")
                 for p in glob.glob(os.path.join(OUT, "full-*", "g0_summary_full.json"))]
for t in existing_full:                      # include runs ingested earlier
    if t[0] not in [x[0] for x in full_dirs] and os.path.exists(os.path.join(t[1], "pilot_results.json")):
        full_dirs.append(t)
full_dirs.sort(key=lambda t: (t[0] != "full-qwen-w672", os.path.getmtime(t[1])))
existing_smoke = [os.path.join(os.path.dirname(p), "analysis") for p in glob.glob(os.path.join(OUT, "smoke-*", "g0_summary_smoke.json"))]
smoke_all = sorted({a for _, a in smoke_dirs} | {a for a in existing_smoke if os.path.exists(os.path.join(a, "pilot_results.json"))})

if not full_dirs:
    print("no full run yet: report not written (smoke analyses are in outputs/<tag>/analysis/)")
    sys.exit(0)
cmd = [sys.executable, os.path.join(HERE, "src", "make_report.py"), "--out", os.path.join(HERE, "pilot_report.md"),
       "--deviations", os.path.join(HERE, "deviations.md"),
       "--render_checks", os.path.join(OUT, "qa_review", "render_checks.json")]
for _, a in full_dirs:
    cmd += ["--run", a]
for a in smoke_all:
    cmd += ["--smoke", a]
run(cmd)

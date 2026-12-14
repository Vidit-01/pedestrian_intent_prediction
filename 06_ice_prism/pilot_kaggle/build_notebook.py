"""Builds the Kaggle notebook for the ICE-PRISM computational pilot.   python build_notebook.py --out PATH"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
MODULES = ["ice_sim.py", "ice_models.py", "ice_gate1b.py", "ice_obs.py", "ice_obs_models.py", "ice_analyze.py"]


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(keepends=True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(keepends=True)}


def build():
    cfg_text = open(os.path.join(HERE, "config", "pilot_config.json"), encoding="utf-8").read()
    c = [md("""
# ICE-PRISM pilot: computational gates (0, 1, 1b)
Implements the parts of `ICE/pilot.md` that can be run from data: the dataset audit, observational feasibility on PIE and JAAD with structured features, and the synthetic ground-truth check.
Gate 2 (human VR study) and Gate 3 on human data are not run here: they need ethics approval, participants and human double annotation.
""")]
    c.append(code("""
import os, sys, json, time, glob, hashlib, subprocess
WORK = "/kaggle/working"; SRC = f"{WORK}/src"; OUT = f"{WORK}/ice"; TMP = "/tmp/ice"
os.makedirs(SRC, exist_ok=True); os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
T0 = time.time()
print("CUDA:", __import__("torch").cuda.is_available(), "CPUs:", os.cpu_count())
"""))
    for m in MODULES:
        with open(os.path.join(SRC, m), encoding="utf-8") as f:
            c.append(code(f"%%writefile /kaggle/working/src/{m}\n" + f.read()))
    c.append(code(f"""
sys.path.insert(0, SRC)
import numpy as np, pandas as pd, torch
import ice_obs as O, ice_obs_models as OM
CFG_TEXT = {cfg_text!r}
open(f"{{OUT}}/pilot_config.json", "w").write(CFG_TEXT)
print("pilot_config sha256", hashlib.sha256(CFG_TEXT.encode()).hexdigest())
CFG = json.loads(CFG_TEXT)
"""))
    c.append(md("## Gate 0: data audit and Gate 1 datasets"))
    c.append(code("""
subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", "JAAD_2.0", "https://github.com/ykotseruba/JAAD.git", f"{TMP}/JAAD"], check=True)
PIE_ROOT = sorted(glob.glob("/kaggle/input/**/annotations_vehicle", recursive=True), key=len)[0].rsplit("/", 1)[0]
pie = O.load_pie(PIE_ROOT, 4); jaad, labels = O.load_jaad(f"{TMP}/JAAD", 4)
AUDIT = {}
GD = f"{OUT}/gate1"; os.makedirs(GD, exist_ok=True); os.makedirs(f"{TMP}/d", exist_ok=True)
for ds, v in (("pie", pie), ("jaad", jaad)):
    D, a = O.build_windows(v, ds)
    np.savez(f"{TMP}/d/{ds}.npz", **D)
    json.dump(OM.markov_baselines(D), open(f"{GD}/{ds}_markov.json", "w"))
    sp = {s: dict(windows=int((D["split"] == s).sum()), positive_rate=float(D["y"][D["split"] == s].mean()), pedestrians=len(set(D["pid"][D["split"] == s])), videos=len(set(D["video"][D["split"] == s]))) for s in ("train", "val", "test")}
    ec = dict(zip(["unknown"] + list(O.EVENT_NAMES), [int(x) for x in a["ev_counts"]]))
    fut = D["fut_ev"][D["fut_ev"] >= 0]
    AUDIT[ds] = dict(tracks=a["tracks"], peds_with_behaviour_attrs=a["peds_with_attrs"], frames_used=a["frames"], event_frames=ec, future_step_event_counts=np.bincount(fut, minlength=5).tolist(), splits=sp, ego_signal="GPS speed + derived acceleration" if ds == "pie" else ("categorical: " + ", ".join(labels)))
AUDIT["identifiers"] = "Pedestrian ids are per-track; no participant identity across videos in either dataset. Participant-grouped splits are not possible; splits are by video (PIE: official set split, JAAD: official default split)."
AUDIT["event_labels"] = "Neither dataset has event-state labels. Proxy states are derived by rule from per-frame action, look and cross annotations; they are not independent annotations."
AUDIT["pie_intention_prob"] = "PIE provides a per-pedestrian intention estimate averaged across annotators (intention_prob); it is not event-level."
json.dump(AUDIT, open(f"{OUT}/gate0_audit.json", "w"), indent=1); print(json.dumps(AUDIT, indent=1)[:3000], (time.time() - T0) / 60, "min")
"""))
    c.append(md("## Gate 1: baselines B0-B3 on PIE and JAAD (3 seeds, video-level splits)"))
    c.append(code("""
json.dump(CFG["gate1"], open(f"{OUT}/g1_cfg.json", "w"))
BASE = lambda ds, seed, g: [sys.executable, "-u", f"{SRC}/ice_obs_models.py", "--data", f"{TMP}/d/{ds}.npz", "--ds", ds, "--cfg", f"{OUT}/g1_cfg.json", "--out", GD, "--seed", str(seed), "--gpu", str(g)]
def parallel(cmds):
    procs = [subprocess.Popen(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=SRC) for c in cmds]
    outs = [p.communicate()[0] for p in procs]
    for p, o in zip(procs, outs):
        print(o[-1500:], flush=True); assert p.returncode == 0
parallel([BASE("pie", 0, 0), BASE("jaad", 0, 1)])
for s in CFG["gate1"]["seeds"][1:]:
    parallel([BASE("pie", s, 0), BASE("jaad", s, 1)])
print("Gate 1 done", (time.time() - T0) / 60, "min")
"""))
    c.append(md("## Gate 1b: synthetic ground truth (fresh populations; primary endpoint, contrast recovery, power)"))
    c.append(code("""
G = CFG["gate1b"]
base = dict(steps=G["steps"], batch=G["batch"], lr=G["lr"], lambda_resp=G["lambda_resp"], trials_train=G["trials_train"], trials_test=G["trials_test"], n_test_participants=G["n_test_participants"], mc_draws=G["mc_draws"])
json.dump(dict(base, models=G["models"]), open(f"{OUT}/g1b_full.json", "w")); json.dump(dict(base, models=G["power_models"]), open(f"{OUT}/g1b_power.json", "w"))
D1B = f"{OUT}/gate1b"; os.makedirs(D1B, exist_ok=True)
GB = lambda cfg, jobs, g: [sys.executable, "-u", f"{SRC}/ice_gate1b.py", "--cfg", f"{OUT}/{cfg}", "--out", D1B, "--jobs", ",".join(jobs), "--gpu", str(g)]
reps = list(range(G["replicates"]))
full = [f"{G['n_full_models_at']}:{r}" for r in reps]
power = [f"{n}:{r}" for n in G["n_participants"] if n != G["n_full_models_at"] for r in reps]
parallel([GB("g1b_full.json", full[::2], 0), GB("g1b_full.json", full[1::2], 1)])
parallel([GB("g1b_power.json", power[::2], 0), GB("g1b_power.json", power[1::2], 1)])
print("Gate 1b done", (time.time() - T0) / 3600, "h")
"""))
    c.append(md("## Analysis"))
    c.append(code("""
r = subprocess.run([sys.executable, f"{SRC}/ice_analyze.py", "--out", OUT, "--data", f"{TMP}/d", "--cfg", f"{OUT}/pilot_config.json"], capture_output=True, text=True, cwd=SRC)
print(r.stdout[-3500:]); print(r.stderr[-2500:]); assert r.returncode == 0
for f in ("gate1_pie_models.csv", "gate1_pie_comparisons.csv", "gate1_jaad_models.csv", "gate1_jaad_comparisons.csv", "gate1b_summary_N30.csv", "gate1b_power.csv"):
    print("--", f); print(pd.read_csv(f"{OUT}/{f}").round(4).to_string())
print(json.dumps(dict(hours=(time.time() - T0) / 3600)))
"""))
    for i, x in enumerate(c):
        x["id"] = f"cell-{i:02d}"
    return {"cells": c, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    json.dump(build(), open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", a.out)

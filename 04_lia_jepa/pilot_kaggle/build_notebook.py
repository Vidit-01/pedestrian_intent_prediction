"""Builds the Kaggle notebook (2x T4) from the tested modules in src/.

python build_notebook.py [--smoke] [--out PATH]
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
MODULES = ["common.py", "pie_data.py", "extract.py", "lia.py", "gates.py", "pipeline.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def build(smoke):
    cells = []
    cells.append(md(r"""
# LIA-JEPA minimum pilot: is LIA-JEPA worth pursuing?

This notebook runs everything `pilot.md` asks for, end to end, on **Kaggle 2× T4**:

| pilot.md step | Notebook section |
|---|---|
| §1 fixed choices; thresholds fixed in `pilot_config.json` before Day 2 | **0. Config** (hashed) |
| Day 0–1: crops (fixed per-track scale, 2× margin, 224²), background stabilisation (ORB + RANSAC, pedestrian boxes masked, failure rate logged, >15% fallback), segments (16 f, stride 8), V-JEPA 2.1 ViT-L feature cache (N, 8, 1024) fp16 with an fp32 cosine check on 50 clips, WACV'21 windows + phase-matched negatives | **1–3** |
| GPS timing validation before Step 1 (road-plane homography speed cross-correlation, 30 clips) | **4** |
| Day 2: Stage 1 (adapter + EMA target, ego-free posterior, 4-layer FiLM predictor, WTA + posterior CE + diversity KL), variants M-full / M-add / M-K1 / M-noego × 3 seeds | **5** (both GPUs in parallel) |
| Day 3: G1 world model, G3 emergent intent (+ kNN clustering control) | **6–7** |
| Day 4: G2 readouts (100% / 10% labels), G4 ego channel, G5 response heterogeneity | **8–10** |
| §3 decision rules → `decision_pilot.md`, `deviations.md` | **11** |

All outputs land in `/kaggle/working/pilot/`, laid out as in pilot.md §5.

**Inputs:** the Kaggle dataset `trnhuminhtr/pedestrian-intention-estimation-pie` (PIE videos + annotations) and internet access (to fetch the official V-JEPA 2.1 code and checkpoint).
"""))
    cells.append(code(f"""
# ---- run settings -------------------------------------------------------------------------
SMOKE = {bool(smoke)}   # True = quick end-to-end check on 4 videos, 1 seed, 6 epochs (NOT pilot results)
WORK = "/kaggle/working"
OUT = f"{{WORK}}/pilot"
SRC = f"{{WORK}}/src"
CKPT_DIR = "/tmp/vjepa"
import os, sys, subprocess, time, json
os.makedirs(SRC, exist_ok=True); os.makedirs(OUT, exist_ok=True); os.makedirs(CKPT_DIR, exist_ok=True)
T_START = time.time()
print(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv"], capture_output=True, text=True).stdout)
print("CPUs:", os.cpu_count())
"""))
    cells.append(code("""
# einops is the only extra dependency of the V-JEPA 2.1 encoder; tabulate is used for markdown tables
import importlib.util
missing = [p for p in ("einops", "timm", "tabulate", "pyarrow") if importlib.util.find_spec(p) is None]
if missing:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + missing, check=True)
print("deps ok", missing)
"""))
    cells.append(md("## Source modules\nThe pipeline code is written to `/kaggle/working/src` so the heavy steps can run as subprocesses: one producer process per CPU for the video pass, and one Stage-1 trainer per GPU."))
    for m in MODULES:
        with open(os.path.join(SRC, m), encoding="utf-8") as f:
            body = f.read()
        cells.append(code(f"%%writefile {{SRC}}/{m}\n".replace("{SRC}", "/kaggle/working/src") + body))
    cells.append(code("""
sys.path.insert(0, SRC)
import numpy as np, pandas as pd, torch
import pie_data as P, pipeline as PL, gates
N_GPU = torch.cuda.device_count(); N_CPU = os.cpu_count()
print("GPUs:", N_GPU, [torch.cuda.get_device_name(i) for i in range(N_GPU)])
"""))
    cells.append(md("## V-JEPA 2.1 ViT-L (frozen backbone)\nThe official torch.hub entry hard-codes a localhost URL, so the encoder is built from the repo module and loaded from the official checkpoint. Only the `ema_encoder` weights are kept."))
    cells.append(code("""
REPO = f"{CKPT_DIR}/vjepa2"
if not os.path.exists(REPO):
    subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/facebookresearch/vjepa2.git", REPO], check=True)
ENC = f"{CKPT_DIR}/vjepa2_1_vitl_enc.pt"
if not os.path.exists(ENC):
    full = f"{CKPT_DIR}/vjepa2_1_vitl_dist_vitG_384.pt"
    subprocess.run(["wget", "-q", "-O", full, "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt"], check=True)
    sd = torch.load(full, map_location="cpu", weights_only=True)
    print("checkpoint keys:", list(sd.keys()))
    torch.save({"ema_encoder": sd["ema_encoder"]}, ENC)
    del sd; os.remove(full)
print("encoder weights:", ENC, os.path.getsize(ENC) / 1e9, "GB")
"""))
    cells.append(md("## 0. Config: thresholds and seeds fixed before Day 2\n`pilot_config.json` is written and hashed **before** any model is trained. Every gate reads its thresholds from it."))
    cells.append(code("""
CFG, CFG_HASH = PL.make_config(OUT, smoke=SMOKE)
print("pilot_config.json sha256:", CFG_HASH)
print(json.dumps(CFG["thresholds"], indent=1))
"""))
    cells.append(md("## 1. PIE annotations → segments and evaluation windows\nAll pedestrian tracks are cut into segments (16 frames, stride 8). WACV'21 windows: 16-frame observations ending 30–60 frames before the crossing event, overlap 0.6, minimum track length 76. Each window maps to its last segment (the present) plus T_p − 1 = 1 predecessor. Phase-matched negatives are added as the secondary test set."))
    cells.append(code("""
ROOT = P.find_pie_root("/kaggle/input")
VIDEOS = P.list_videos(ROOT)
if SMOKE:
    keep = {("set01", "video_0004"), ("set02", "video_0003"), ("set06", "video_0003"), ("set03", "video_0019")}
    VIDEOS = [v for v in VIDEOS if v in keep]
print("PIE root:", ROOT, "| videos:", len(VIDEOS))
frames, peds, gps, nfr, segs, seg_boxes, win, pm, win_obs, win_fut = PL.prepare_data(ROOT, VIDEOS, OUT, CFG, workers=N_CPU)
print("pedestrians by split:", peds.groupby("split").size().to_dict())
print("crossing-labelled pedestrians by split:", peds[peds.crossing >= 0].groupby(["split", "crossing"]).size().to_dict())
print("windows with padded past segment:", int(win.pad_past.sum()))
"""))
    cells.append(md("## 2. GPS clips and stabilisation pre-check\nThe 30 GPS validation clips are chosen now, and their road-plane speed proxy is computed during the video pass. A sampled pre-check estimates the homography failure rate: above 15%, the pilot falls back to scale-normalised crops only."))
    cells.append(code("""
GPS_CLIPS = PL.select_gps_clips(gps, nfr, segs, n=CFG["gps"]["n_clips"], L=CFG["gps"]["clip_len"])
jobs_path, jobs, fb_all = PL.build_jobs(ROOT, VIDEOS, frames, segs, seg_boxes, nfr, GPS_CLIPS, OUT)
STAB = PL.stab_precheck(ROOT, segs, fb_all, CFG, n_videos=10, n_pos=5, workers=N_CPU)
print("stabilisation pre-check:", STAB)
json.dump(STAB, open(f"{OUT}/stabilisation_precheck.json", "w"), indent=1)
"""))
    cells.append(md("## 3. Feature cache: stabilised crops → V-JEPA 2.1 ViT-L pooled tokens (N, 8, 1024) fp16\nCPU producers (one video each) decode, stabilise and crop. Clips stream to one frozen V-JEPA copy per GPU. The first 50 clips run in both fp16 and fp32; if the mean cosine is below 0.999, the encoder switches to fp32."))
    cells.append(code("""
if not os.path.exists(f"{OUT}/seg_done.npy"):
    PL.run_extract(jobs_path, OUT, REPO, ENC, STAB["stabilise"], workers=N_CPU, gpu_batch=16)
EXT = json.load(open(f"{OUT}/extract_summary.json"))
print({k: v for k, v in EXT.items() if k != "per_video"})
assert EXT["n_encoded"] == EXT["n_segments"], "some segments were not encoded (see extract.log)"
"""))
    cells.append(md("## 4. GPS timing validation (before Stage 1)\nIf the lag is measurable and consistently beyond ±3 frames, a measured global shift is applied. If the IQR exceeds 6 frames, or the lag isn't measurable, this is noted and G4 becomes directional only."))
    cells.append(code("""
GPS_RES, gps_df = PL.gps_validation(OUT, gps, GPS_CLIPS, CFG)
print(GPS_RES)
print(open(f"{OUT}/gps_validation.md").read()[:3000])
"""))
    cells.append(md("## 5. Stage 1: self-supervised LIA-JEPA (no intent labels)\nFour variants × seeds, AdamW 3e-4, batch 256, fp16 AMP, 20 epochs. Plan dropout is 0.25 with a learned null plan, and the WTA winner is always chosen under the logged plan. Training runs on both GPUs in parallel."))
    cells.append(code("""
ARR, SEQ = PL.build_side(OUT, segs, gps, CFG, GPS_RES["shift_applied"])
t = time.time()
PL.run_stage1(OUT, CFG, N_GPU)
print(f"Stage 1 done in {(time.time()-t)/60:.1f} min")
S1 = PL.stage1_summary(OUT, CFG)
display(S1.round(4))
"""))
    cells.append(code("""
CTX = PL.build_ctx(OUT, CFG, segs, seg_boxes, win, pm, win_obs, win_fut, ARR, SEQ, "cuda:0")
import gates as Gm
G = {}
"""))
    cells.append(md("## 6. G1: does the world model learn something?\nmin_k L1 error of predicted future latents vs copy-last and constant-velocity, per horizon step (test split, pedestrian-clustered bootstrap). The linear-probe sanity check asks whether predicted futures beat the present latent at decoding future walking/standing."))
    cells.append(code("""
g1, g1p, G["G1"] = Gm.gate_g1(CTX)
g1.to_csv(f"{OUT}/g1_worldmodel.csv", index=False); g1p.to_csv(f"{OUT}/g1_probes.csv", index=False)
print("G1", "PASS" if G["G1"]["pass_"] else "FAIL", G["G1"])
display(g1[g1.method.isin(["model_null", "model_logged", "copy_last", "cv_spec", "cv_h"])].round(4))
"""))
    cells.append(md("## 7. G3: does intent emerge without intent labels?\nCrossing AUROC on the WACV test windows from the best single mode probability (chosen on val) and from a logistic map on π fitted with 1% of train pedestrians (3 subsets). The control is UnPIE-style weighted kNN (k = 20, cosine) on the present frozen V-JEPA tokens."))
    cells.append(code("""
g3, g3u, g3k, G["G3"] = Gm.gate_g3(CTX)
g3.to_csv(f"{OUT}/g3_emergent.csv", index=False); g3u.to_csv(f"{OUT}/g3_mode_usage.csv", index=False); g3k.to_csv(f"{OUT}/g3_knn_control.csv", index=False)
print("G3", G["G3"]["status"], {k: v for k, v in G["G3"].items() if k != "pass_"})
display(g3u.round(3))
"""))
    cells.append(md("## 8. G2: does imagination help crossing prediction?\nReadouts are R-present-lin, R-present-head (parameter-matched to adapter + posterior + κ), R-present-head+speed, R-MTP, LIA-κ (evaluated under the null plan), LIA-κ-ft and LIA-K1-κ, at 100% and 10% (3 subsets) of train pedestrians × seeds. Standard WACV windows are primary; phase-matched windows are secondary."))
    cells.append(code("""
g2, G["G2"] = Gm.gate_g2(CTX, print)
g2.to_csv(f"{OUT}/g2_readouts.csv", index=False)
print("G2", "PASS" if G["G2"]["pass_"] else "FAIL", G["G2"])
display(g2[g2.seed == "mean"].drop(columns=["subset", "seed", "val_auc", "test_auc_phase_matched"], errors="ignore").round(4))
"""))
    cells.append(md("## 9. G4: does the ego channel behave as designed?\nThe checks are: (1) logged vs shuffled plan and vs M-noego; (2) counterfactual yield (−3 m/s² to a stop) vs maintain; (3) a probe from posterior features to past ego deceleration; (4) plan explanatory gain G_a."))
    cells.append(code("""
ego, cf, pr, gain, G["G4"] = Gm.gate_g4(CTX)
ego.to_csv(f"{OUT}/g4_ego_channel.csv", index=False); cf.to_csv(f"{OUT}/g4_counterfactual.csv", index=False)
pr.to_csv(f"{OUT}/g4_posterior_probe.csv", index=False); gain.to_csv(f"{OUT}/g4_plan_gain.csv", index=False)
print("G4", "PASS" if G["G4"]["pass_"] else "FAIL", G["G4"])
display(ego.round(5)); display(cf.round(4)); display(pr.round(4))
"""))
    cells.append(md("## 10. G5: do response types differ in how they respond to the plan?\nPer-type response curves ρ_k(a) over decelerations {0, 1, 2, 3} m/s². The statistic is the SD of slopes across active types. The null is 200 refits of κ with plans permuted across tracks."))
    cells.append(code("""
curves, het, G["G5"] = Gm.gate_g5(CTX, print)
curves.to_csv(f"{OUT}/g5_response_curves.csv", index=False); het.to_csv(f"{OUT}/g5_heterogeneity.csv", index=False)
print("G5", "PASS" if G["G5"]["pass_"] else "FAIL", G["G5"])
display(het)
"""))
    cells.append(md("## 11. Decision rules → `decision_pilot.md`"))
    cells.append(code("""
from common import save_json
save_json(G, f"{OUT}/gates_summary.json")
DEC, LINES = Gm.decide(G)
extra = dict(n_segments=len(segs), win_counts=win.groupby(["split", "label"]).size().to_dict(), n_pad=int(win["pad_past"].sum()), stage1=S1)
dyn = []
if not STAB["stabilise"]:
    dyn.append(f"**Stabilisation fallback:** the pre-check failure rate was {STAB['rate']:.3f} (> 0.15), so all crops are scale-normalised only.")
if not EXT["fp16"]:
    dyn.append(f"**fp16 check failed** ({EXT['cos_check']}): the encoder ran in fp32.")
if GPS_RES["shift_applied"]:
    dyn.append(f"**GPS lag:** a global shift of {GPS_RES['shift_applied']} frames was applied to GPS speed before building ego plans.")
if GPS_RES["g4_directional_only"]:
    dyn.append("**GPS timing** is not precise enough (lag not measurable, or IQR > 6 frames), so G4 is interpreted as directional only.")
if SMOKE:
    dyn.insert(0, "**SMOKE TEST:** 4 videos, 1 seed, 6 epochs, reduced bootstrap and permutation counts. Not pilot results.")
PL.write_memo(OUT, CFG, CFG_HASH, G, DEC, LINES, EXT, GPS_RES, STAB, dyn + PL.STATIC_DEVIATIONS, extra)
from IPython.display import Markdown
display(Markdown(open(f"{OUT}/decision_pilot.md", encoding="utf-8").read()))
"""))
    cells.append(code("""
# tidy: remove large intermediates that are not pilot outputs
for f in ("extract_jobs.pkl",):
    p = f"{OUT}/{f}"
    if os.path.exists(p): os.remove(p)
print(f"total runtime {(time.time()-T_START)/3600:.2f} h")
for f in sorted(os.listdir(OUT)):
    print(f"{os.path.getsize(f'{OUT}/{f}')/1e6:10.1f} MB  {f}")
"""))
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i:02d}"
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    return nb


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "lia_jepa_pilot.ipynb"))
    a = ap.parse_args()
    nb = build(a.smoke)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print("wrote", a.out, len(nb["cells"]), "cells")

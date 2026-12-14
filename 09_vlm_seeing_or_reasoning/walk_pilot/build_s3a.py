"""Stage 3a (stage3a_prereg.md): select 100 train+val tracks (1,082 tracks, 34 clips; WP-15), attach their out-of-fold
frozen Site A direction, build dataset siddheshnadkarni242/walk-pilot-s3a and kernel walk-pilot-s3a-run (also attaches
walk-pilot-s1 and walk-pilot-s1v for frames). Reads only track_id, walking from cues_train.csv and cues_val.csv."""
import hashlib, json, os, random
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
SOR = os.path.join(HERE, "..", "seeing_or_reasoning")
USER, SLUG, DSN = "siddheshnadkarni242", "walk-pilot-s3a-run", "walk-pilot-s3a"
fz = json.load(open(os.path.join(HERE, "frozen_walk_pilot.json")))
folds = json.load(open(os.path.join(HERE, fz["fold_file"])))["track_fold"]
cues = pd.concat([pd.read_csv(os.path.join(SOR, f"cues_{sp}.csv"), usecols=["track_id", "walking"]) for sp in ("train", "val")])
assert cues.track_id.is_unique and len(cues) == 1082, len(cues)
walk = dict(zip(cues.track_id, cues.walking.astype(int)))
rng = random.Random(0)
pos, neg = sorted(t for t, w in walk.items() if w == 1), sorted(t for t, w in walk.items() if w == 0)
n_pos = round(100 * len(pos) / len(walk))
sel = rng.sample(pos, n_pos) + rng.sample(neg, 100 - n_pos)
assert fz["n_tracks"] == 1082 and all(t in folds for t in walk), "frozen directions must come from the 34-clip run"
A = {r["fold"]: r for r in fz["folds"]["A"]}
tracks = [dict(ped=t, walking=walk[t], fold=folds[t], layer=A[folds[t]]["layer"], w=A[folds[t]]["w"],
               mu_plus=A[folds[t]]["mu_plus"], mu_minus=A[folds[t]]["mu_minus"]) for t in sorted(sel)]
DS = os.path.join(HERE, "kaggle_ds_s3a")
os.makedirs(DS, exist_ok=True)
doc = dict(n_pool=len(walk), n_pool_pos=len(pos), n_pos=n_pos, n_neg=100 - n_pos, seed=0, frozen_sha256=hashlib.sha256(open(os.path.join(HERE, "frozen_walk_pilot.json"), "rb").read()).hexdigest(), tracks=tracks)
json.dump(doc, open(os.path.join(DS, "s3a_tracks.json"), "w"))
json.dump({k: v for k, v in doc.items() if k != "tracks"} | {"peds": [t["ped"] for t in tracks]},
          open(os.path.join(HERE, "data", "s3a_tracks_index.json"), "w"), indent=1)
json.dump(dict(title=DSN, id=f"{USER}/{DSN}", licenses=[{"name": "other"}]), open(os.path.join(DS, "dataset-metadata.json"), "w"))

src = open(os.path.join(HERE, "src", "walk_s1_kernel.py"), encoding="utf-8").read().splitlines(True)
i0 = next(i for i, l in enumerate(src) if l.startswith("# ------------------------------------------------------------------ frozen scorer pieces"))
i1 = next(i for i, l in enumerate(src) if l.startswith("def frames_tr("))
v0 = next(i for i, l in enumerate(src) if l.startswith("def vec("))
header = "".join(src[:next(i for i, l in enumerate(src) if l.startswith("DS = os.path.dirname"))])
header += 'NGPU = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines())\n'
body = header + "".join(src[i0:i1]) + "".join(src[v0:v0 + 3]) + "\n" + open(os.path.join(HERE, "src", "walk_s3a_main.py"), encoding="utf-8").read()
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
      "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown", "metadata": {}, "source": ["# Walking-evidence pilot, Stage 3a response check\n"]},
                code(open(os.path.join(HERE, "..", "src", "pidvlm.py"), encoding="utf-8").read()), code(body)]}
kd = os.path.join(HERE, "kernels", SLUG)
os.makedirs(kd, exist_ok=True)
json.dump(nb, open(os.path.join(kd, f"{SLUG}.ipynb"), "w", encoding="utf-8"), indent=1)
json.dump({"id": f"{USER}/{SLUG}", "title": SLUG, "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [f"{USER}/{DSN}", f"{USER}/walk-pilot-s1", f"{USER}/walk-pilot-s1v"],
           "kernel_sources": [], "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"},
          open(os.path.join(kd, "kernel-metadata.json"), "w"), indent=1)
compile(open(os.path.join(HERE, "..", "src", "pidvlm.py"), encoding="utf-8").read() + "\n" + body, "s3a", "exec")
print("ok pool", len(walk), len(pos), "| sel", sum(t in set(pd.read_csv(os.path.join(SOR, "cues_val.csv")).track_id) for t in sel), "val |", n_pos, 100 - n_pos, sorted({t["fold"] for t in tracks}), {L: sum(t["layer"] == L for t in tracks) for L in {t["layer"] for t in tracks}})

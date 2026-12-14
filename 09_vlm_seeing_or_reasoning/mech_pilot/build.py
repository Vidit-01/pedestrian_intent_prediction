"""Mechanistic pilot builder (local CPU).
  python mech_pilot/build.py meta            -> mech_pilot/kaggle_meta/ (mech_meta.json + dataset-metadata.json)
  python mech_pilot/build.py kernel STAGE [extra python config lines...]
Pair / track selection uses only walking labels, clips and box sizes; no crossing label and no model output."""
import hashlib, json, math, os, random, sys
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT = os.path.join(HERE, "..")
SOR = os.path.join(PILOT, "seeing_or_reasoning")
WALK = os.path.join(PILOT, "walk_pilot")
sys.path.insert(0, os.path.join(SOR, "src"))
from prompts import perception_prompt  # noqa: E402
sys.path.insert(0, os.path.join(PILOT, "src"))
from pidvlm import user_text  # noqa: E402

USER = "siddheshnadkarni242"
DSN = "mech-pilot-meta"
DATASETS = [f"{USER}/walk-pilot-s1", f"{USER}/walk-pilot-s1v", f"{USER}/walk-pilot-test", f"{USER}/{DSN}"]
SAMPLES = {"train": os.path.join(WALK, "kaggle_ds", "samples_train_S1.jsonl"),
           "val": os.path.join(WALK, "kaggle_ds_v", "samples_val_S1.jsonl"),
           "test": os.path.join(WALK, "kaggle_ds_test", "samples_test_S1.jsonl")}
CUES5 = ["walking", "looking", "crosswalk", "signal", "intersection"]
B1_SENT = {"walking": ("The pedestrian is walking.", "The pedestrian is standing."),
           "looking": ("The pedestrian is watching the car.", "The pedestrian is ignoring the car."),
           "crosswalk": ("There is a marked crosswalk here.", "There is no marked crosswalk here."),
           "signal": ("There is a traffic light here.", "There is no traffic light here."),
           "intersection": ("There is an intersection here.", "There is no intersection here.")}
H_MIN = 90.0              # recipient median box height (1920-px frame) for B2
RATIO = (1 / 1.5, 1.5)    # donor / recipient median box-height ratio


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def rows(split):
    return {json.loads(l)["ped"]: json.loads(l) for l in open(SAMPLES[split])}


def med_h(r):
    return float(np.median([b[3] - b[1] for b in r["boxes"]]))


def round_robin(by_clip, n, seed):
    rng = random.Random(seed)
    clips = sorted(by_clip)
    rng.shuffle(clips)
    pools = {c: sorted(by_clip[c]) for c in clips}
    for c in clips:
        rng.shuffle(pools[c])
    out = []
    while len(out) < n and any(pools.values()):
        for c in clips:
            if pools[c] and len(out) < n:
                out.append(pools[c].pop())
    return out


def pairs_for(split, n, seed):
    cues = pd.read_csv(os.path.join(SOR, f"cues_{split}.csv"), usecols=["track_id", "clip", "walking"])
    R = rows(split)
    h = {p: med_h(R[p]) for p in R}
    walk = dict(zip(cues.track_id, cues.walking))
    clip = dict(zip(cues.track_id, cues["clip"]))
    by = defaultdict(list)
    for p in R:
        by[clip[p]].append(p)
    cand = {}
    for p in sorted(R):
        if h[p] < H_MIN:
            continue

        def best(same):
            pool = [q for q in by[clip[p]] if q != p and (walk[q] == walk[p]) == same and RATIO[0] <= h[q] / h[p] <= RATIO[1]]
            return min(pool, key=lambda q: (abs(math.log(h[q] / h[p])), q)) if pool else None
        d, c = best(False), best(True)
        if d and c:
            cand[p] = dict(rec=p, don=d, ctrl=c, clip=clip[p], rec_walking=int(walk[p]), don_walking=int(walk[d]),
                           h_rec=round(h[p], 1), h_don=round(h[d], 1), h_ctrl=round(h[c], 1), split=split)
    out = []
    for w in (1, 0):
        byc = defaultdict(list)
        for p, c in cand.items():
            if c["rec_walking"] == w:
                byc[c["clip"]].append(p)
        out += [cand[p] for p in round_robin(byc, n // 2, seed + w)]
    for i, c in enumerate(out):
        c["idx"] = i
    return out, len(cand)


def tracks_for(split, n, seed):
    cues = pd.read_csv(os.path.join(SOR, f"cues_{split}.csv"), usecols=["track_id", "clip"])
    by = defaultdict(list)
    for p, c in zip(cues.track_id, cues["clip"]):
        by[c].append(p)
    return sorted(round_robin(by, n, seed))


def check_tokens():
    from transformers import AutoTokenizer
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    tk = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct", revision="66285546d2b821cf421d4f5eb2576359d3770cd3")
    q = "\nWill this pedestrian"
    for o in ("YN", "NY"):
        base = user_text(False, o)
        for cue, (a, b) in B1_SENT.items():
            ta = tk.encode(base.replace(q, "\n" + a + q, 1), add_special_tokens=False)
            tb = tk.encode(base.replace(q, "\n" + b + q, 1), add_special_tokens=False)
            nd = sum(x != y for x, y in zip(ta, tb))
            assert len(ta) == len(tb) and nd == 1, (cue, o, len(ta), len(tb), nd)
    print("B1 minimal pairs: equal length, exactly one differing token, both orders")


def meta():
    check_tokens()
    texts = {f"cross_{o}": user_text(False, o) for o in ("YN", "NY")}
    for c in CUES5:
        for o in ("YN", "NY"):
            texts[f"{c}_{o}"] = perception_prompt(c, o)
    frozen_c2 = {json.loads(l)["key"]: json.loads(l)["text"] for l in open(os.path.join(SOR, "jobs", "jobs_R0_test.jsonl"))}
    assert any(v == texts["cross_YN"] for v in frozen_c2.values()), "R0-C2 text differs from the frozen job text"
    b2_val, nv = pairs_for("val", 40, 11)
    b2_test, nt = pairs_for("test", 30, 22)
    smoke = sorted(random.Random(5).sample(sorted(rows("val")), 8))
    m = dict(texts=texts, b1_sent=B1_SENT, samples_sha256={s: sha(p) for s, p in SAMPLES.items()},
             cached_val_c2=json.load(open(os.path.join(WALK, "kaggle_ds_v", "r0v_cached_c2_all.json"))),
             smoke_val=smoke, b1_val=tracks_for("val", 48, 3), b1_test=tracks_for("test", 40, 4),
             b2_val=b2_val, b2_test=b2_test,
             selection=dict(H_MIN=H_MIN, RATIO=RATIO, eligible_val=nv, eligible_test=nt))
    d = os.path.join(HERE, "kaggle_meta")
    os.makedirs(d, exist_ok=True)
    json.dump(m, open(os.path.join(d, "mech_meta.json"), "w"), indent=1)
    json.dump(dict(title=DSN, id=f"{USER}/{DSN}", licenses=[{"name": "other"}]), open(os.path.join(d, "dataset-metadata.json"), "w"))
    print("meta: b2_val", len(b2_val), "of", nv, "eligible | b2_test", len(b2_test), "of", nt,
          "| clips val", len({p['clip'] for p in b2_val}), "test", len({p['clip'] for p in b2_test}))


def kernel(stage, extra):
    slug = f"mech-pilot-{stage.lower().replace('+', '-')}"
    if any("test" in e for e in extra):
        slug += "-test"
    if any("C_ALPHA_FIXED" in e for e in extra):
        slug += "-fixed"
    cfg = "\n".join([f'STAGE = "{stage}"', "MAX_H = 10.5", "A_ONLY = None", 'B1_SPLIT = "val"', 'B2_SPLIT = "val"',
                     "C_ALPHA_FIXED = None"] + extra) + "\n"
    rd = lambda p: open(p, encoding="utf-8").read()
    code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}},
          "cells": [{"cell_type": "markdown", "metadata": {}, "source": [f"# Mechanistic pilot, stage {stage}\n"]},
                    code(rd(os.path.join(PILOT, "src", "pidvlm.py"))), code(cfg),
                    code(rd(os.path.join(HERE, "src", "mech_core.py")) + "\n" + rd(os.path.join(HERE, "src", "mech_main.py")))]}
    compile("".join("".join(c["source"]) + "\n" for c in nb["cells"][1:]), slug, "exec")
    kd = os.path.join(HERE, "kernels", slug)
    os.makedirs(kd, exist_ok=True)
    json.dump(nb, open(os.path.join(kd, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
    json.dump({"id": f"{USER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
               "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
               "dataset_sources": DATASETS, "kernel_sources": [], "competition_sources": [], "model_sources": [],
               "machine_shape": "NvidiaTeslaT4"}, open(os.path.join(kd, "kernel-metadata.json"), "w"), indent=1)
    print("kernel", kd)


def cpu_kernel(slug, script, src_kernel):
    """CPU-only Kaggle kernel that runs analysis/<script> on the outputs of GPU kernel <src_kernel> (no GPU)."""
    rd = lambda p: open(p, encoding="utf-8").read()
    head = ("import os, sys, glob\n"
            "os.environ['MP_SOR'] = os.path.dirname(glob.glob('/kaggle/input/**/cues_val.csv', recursive=True)[0])\n"
            "os.environ['MP_RES'] = '/kaggle/working/results'\nos.environ['MP_CACHE'] = '/kaggle/temp_A_all'\n"
            "os.environ['MP_JOBS'] = '4'\n"
            "DATA = os.path.dirname(sorted(glob.glob('/kaggle/input/**/A_g*_*.npz', recursive=True))[0])\n"
            "print('data dir', DATA, 'labels', os.environ['MP_SOR'])\n")
    body = rd(os.path.join(HERE, "analysis", script)).replace('if __name__ == "__main__":\n    main(sys.argv[1])', "main(DATA)")
    assert "main(DATA)" in body
    code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.splitlines(True)}
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}},
          "cells": [code(head), code(body.replace("HERE = os.path.dirname(os.path.abspath(__file__))", "HERE = '/kaggle/working'"))]}
    kd = os.path.join(HERE, "kernels", slug)
    os.makedirs(kd, exist_ok=True)
    json.dump(nb, open(os.path.join(kd, f"{slug}.ipynb"), "w", encoding="utf-8"), indent=1)
    json.dump({"id": f"{USER}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
               "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_internet": True,
               "dataset_sources": [f"{USER}/mech-pilot-labels"], "kernel_sources": [f"{USER}/{src_kernel}"],
               "competition_sources": [], "model_sources": []}, open(os.path.join(kd, "kernel-metadata.json"), "w"), indent=1)
    print("cpu kernel", kd)


if __name__ == "__main__":
    if sys.argv[1] == "meta":
        meta()
    elif sys.argv[1] == "cpu":
        cpu_kernel(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        kernel(sys.argv[2], sys.argv[3:])

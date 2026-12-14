"""Prompts for the "Seeing or Reasoning?" study. Frozen at Stage F (prereg.md); everything here is val-tuned only in the
sense of being written before any score was seen.

Text conditions (R2, R4, cue-flip): one fixed template = cue sentences (+ optional pilot speed sentence) + the pilot's
crossing question + the pilot's options line. No image: the image/video tokens are omitted.
Perception (RQ1): one question per cue, matched to the PIE annotation meaning (cue_definitions.md), same system prompt,
same options line, video input (16 frames) in the view given by the job.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from pidvlm import QUESTION, SPEED_TMPL, SYSTEM, user_text  # noqa: E402  (pilot wording, unchanged)

# ---------------------------------------------------------------- R2 / R4 cue text (D18)
WALK = {1: "The pedestrian is walking.", 0: "The pedestrian is standing still."}
LOOK = {1: "At some point the pedestrian looks towards the car.", 0: "The pedestrian does not look towards the car."}
INTER = {1: "The pedestrian is at a road intersection.",
         0: "The pedestrian is in the middle of a block, not at an intersection."}
CTRL = {0: ("There is no marked crosswalk or pedestrian-crossing sign here.",
            "The crossing is not controlled by a traffic light or a stop sign."),
        1: ("There is a marked crosswalk or pedestrian-crossing sign here.",
            "The crossing is not controlled by a traffic light or a stop sign."),
        2: ("There is a marked crosswalk or pedestrian-crossing sign here.",
            "The crossing is controlled by a traffic light or a stop sign.")}
INTRO = "A pedestrian is visible from the car's front camera. What is known about the pedestrian and the place:"


def cue_text(c):
    """c: dict walking, looking, intersection (0/1), control (0/1/2). Fixed sentence order."""
    s = [WALK[int(c["walking"])], LOOK[int(c["looking"])], INTER[int(c["intersection"])], *CTRL[int(c["control"])]]
    return INTRO + "\n" + " ".join(s)


def options(order):
    a, b = ("Yes", "No") if order == "YN" else ("No", "Yes")
    return f"Options: {a} / {b}. Answer with one word."


def text_prompt(c, speed, order, v0=None, v1=None):
    lines = [cue_text(c)]
    if speed:
        lines.append(SPEED_TMPL.format(v0=v0, v1=v1))
    lines += [QUESTION, options(order)]
    return "\n".join(lines)


# ---------------------------------------------------------------- perception questions (RQ1, D16, D18)
PERCEPTION_Q = {
    "walking": "Is the person in the red box walking (rather than standing still)?",
    "looking": "At any point in this video, does the person in the red box look towards the camera car?",
    "crosswalk": "Is there a marked crosswalk or a pedestrian-crossing sign where the person in the red box is?",
    "signal": "Is the crossing where the person in the red box is controlled by a traffic light or a stop sign?",
    "intersection": "Is the person in the red box at a road intersection (rather than in the middle of a block)?",
}
PERSON_CUES, SCENE_CUES = ("walking", "looking"), ("crosswalk", "signal", "intersection")
VIEWS = {c: ("full", "person") for c in PERSON_CUES} | {c: ("full", "scene") for c in SCENE_CUES}


def perception_prompt(cue, order):
    return "\n".join([PERCEPTION_Q[cue], options(order)])


# fixed rule (cue_definitions.md A2b): perceived control level from the two perceived probabilities
def perceived_control(p_signal, p_crosswalk):
    return 2 if p_signal > 0.5 else (1 if p_crosswalk > 0.5 else 0)


def flips(c):
    """Cue-flip variants: each binary cue flipped alone; control moved to each other level (both sentences)."""
    out = []
    for k in ("walking", "looking", "intersection"):
        d = dict(c); d[k] = 1 - int(c[k]); out.append((f"flip_{k}", d))
    for lvl in (0, 1, 2):
        if lvl != int(c["control"]):
            d = dict(c); d["control"] = lvl; out.append((f"control_to_{lvl}", d))
    return out


def stage_c_jobs(cues_csv, samples_jsonl):
    import pandas as pd
    cues = pd.read_csv(cues_csv, keep_default_na=False).set_index("track_id")
    rows = {json.loads(l)["ped"]: json.loads(l) for l in open(samples_jsonl)}
    jobs = []
    for pid, r in rows.items():
        c = cues.loc[pid, ["walking", "looking", "intersection", "control"]].to_dict()
        variants = [("oracle", c)] + flips(c)
        for var, cc in variants:
            for speed in (True, False):
                for order in ("YN", "NY"):
                    jobs.append(dict(key=f"{pid}|R2|{var}|sp{int(speed)}|{order}", ped=pid, cond="R2", variant=var,
                                     speed=speed, order=order, kind="text", view=None, cues=cc,
                                     text=text_prompt(cc, speed, order, r["v0"], r["v1"])))
    return jobs


def d2_subset(cues_csv, n=80, seed=0):
    """80 val tracks stratified by label x walking x looking (proportional allocation, seed 0)."""
    import numpy as np
    import pandas as pd
    df = pd.read_csv(cues_csv, keep_default_na=False)
    df["stratum"] = df.label.astype(str) + df.walking.astype(str) + df.looking.astype(str)
    rng = np.random.default_rng(seed)
    alloc = (df.stratum.value_counts() / len(df) * n).round().astype(int)
    while alloc.sum() != n:
        k = alloc.idxmax() if alloc.sum() > n else (df.stratum.value_counts() - alloc).idxmax()
        alloc[k] += -1 if alloc.sum() > n else 1
    pick = []
    for st, k in alloc.items():
        ids = sorted(df[df.stratum == st].track_id)
        pick += list(rng.choice(ids, min(k, len(ids)), replace=False))
    return sorted(pick)


def stage_d_jobs(cues_csv, samples_jsonl):
    """D3 grid: every val S1 track x {walking, looking} x {full, person} + {crosswalk, signal, intersection} x
    {full, scene} x 2 orders. The D2 subset is a subset of these passes."""
    rows = [json.loads(l) for l in open(samples_jsonl)]
    jobs = []
    for r in rows:
        for cue, views in VIEWS.items():
            for view in views:
                for order in ("YN", "NY"):
                    jobs.append(dict(key=f"{r['ped']}|P|{cue}|{view}|{order}", ped=r["ped"], cond="P", cue=cue,
                                     view=view, order=order, kind="video", text=perception_prompt(cue, order)))
    return jobs


def r0_jobs(samples_jsonl):
    """R0 = pilot end-to-end condition C1 (full view, red box, 16 frames, pilot prompt with speed sentence) and C2
    (same, no speed sentence), re-scored with the D14 fp32 head and the D24 determinism settings (D26)."""
    rows = [json.loads(l) for l in open(samples_jsonl)]
    jobs = []
    for r in rows:
        for cond, speed in (("C1", True), ("C2", False)):
            for order in ("YN", "NY"):
                jobs.append(dict(key=f"{r['ped']}|R0|{cond}|full|{order}", ped=r["ped"], cond="R0", variant=cond,
                                 speed=speed, view="full", order=order, kind="video",
                                 text=user_text(speed, order, r["v0"], r["v1"])))
    return jobs


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["C", "D", "R0"], required=True)
    ap.add_argument("--cues", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = (stage_c_jobs(a.cues, a.samples) if a.stage == "C" else
            stage_d_jobs(a.cues, a.samples) if a.stage == "D" else r0_jobs(a.samples))
    if a.stage == "D" and "val" in os.path.basename(a.samples):
        json.dump(d2_subset(a.cues), open(os.path.join(os.path.dirname(os.path.abspath(a.out)), "d2_subset.json"), "w"))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(len(jobs), "jobs ->", a.out)
    print("--- example ---\n" + jobs[0]["text"])

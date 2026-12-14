"""Phase 2b Step 3: control-2 sensitivity (prereg_2b.md §4). Tag: diagnostic on frozen test scores.
Traffic control collapsed to 2 levels: none (0) vs any (marked crossing and/or signal / stop control; levels 1, 2).

  python phase2b/src/control2.py jobs  --d3 <TD3a/b/c parquets>                  -> jobs/jobs_C2L_test.jsonl
  python phase2b/src/control2.py final --split test --d3 <parquets> [--c2l <scores_TC2L_qwen.parquet>]
  python phase2b/src/control2.py final --split val  --d3 <parquet>             (CPU part only)

CPU part: R1-2L = the R1-cues procedure (stageB.fit_lr_grouped, train only) on [walking, looking, intersection,
control_any]; R3-2L = R1-2L on the perceived inputs (as R3; perceived control_any = frozen-rule level > 0);
S1-2L = R1-2L − R3-2L. Data direction of control_any from the R1-GBT procedure (partial dependence on train).
GPU part (Qwen, test, 2-level template only): R2-2L (oracle cues), R4-2L (frozen perceived cues, method a), and
cue-flip of each cue (walking, looking, intersection, control_any) on the oracle row; speed on/off; both orders.
P1-2L = R2-2L − R4-2L (speed on); oracle-to-VLM gap-2L = R1-2L − R2-2L (speed off).
"""
import argparse, json, os, pickle, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ST = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ST, "src"))
from analysis import base_table, clip_boot, order_mean, perceived  # noqa: E402
from prompts import INTER, INTRO, LOOK, QUESTION, SPEED_TMPL, WALK, options  # noqa: E402
from sor_stats import auc_ci, diff_ci, fmt  # noqa: E402
from stageB import fit_gbt_grouped, fit_lr_grouped  # noqa: E402

CTRL2 = {0: "There is no marked crosswalk, pedestrian-crossing sign, traffic light or stop sign here.",
         1: "There is a marked crosswalk, pedestrian-crossing sign, traffic light or stop sign here."}
COLS2 = ["walking", "looking", "intersection", "control_any"]


def text2(c, speed, order, v0, v1):
    s = [WALK[int(c["walking"])], LOOK[int(c["looking"])], INTER[int(c["intersection"])], CTRL2[int(c["control_any"])]]
    lines = [INTRO + "\n" + " ".join(s)]
    if speed:
        lines.append(SPEED_TMPL.format(v0=v0, v1=v1))
    lines += [QUESTION, options(order)]
    return "\n".join(lines)


def tables(split, d3):
    fr = json.load(open(os.path.join(ST, "frozen.json")))
    cues = base_table(ST, split, fr)
    _, pc = perceived(cues, d3, fr["best_view"])
    W = cues.set_index("track_id").loc[pc.index].copy()
    W["control_any"] = (W.control > 0).astype(int)
    pc["control_any_hat"] = (pc.control_hat > 0).astype(int)
    return W, pc


def cmd_jobs(a):
    W, pc = tables("test", a.d3)
    rows = {json.loads(l)["ped"]: json.loads(l) for l in open(os.path.join(a.samples, "samples_test_S1.jsonl"))}
    jobs = []
    for pid in W.index:
        o = {k: int(W.loc[pid, k]) for k in COLS2}
        p = dict(walking=int(pc.loc[pid, "walking_hat"]), looking=int(pc.loc[pid, "looking_hat"]),
                 intersection=int(pc.loc[pid, "intersection_hat"]), control_any=int(pc.loc[pid, "control_any_hat"]))
        var = [("oracle2", o), ("perceived2", p)] + [(f"flip2_{k}", {**o, k: 1 - o[k]}) for k in COLS2]
        for name, c in var:
            for speed in (True, False):
                for order in ("YN", "NY"):
                    jobs.append(dict(key=f"{pid}|C2L|{name}|sp{int(speed)}|{order}", ped=pid, cond="C2L", variant=name,
                                     speed=speed, order=order, kind="text", view=None, cues=c,
                                     text=text2(c, speed, order, rows[pid]["v0"], rows[pid]["v1"])))
    out = os.path.join(ST, "jobs", "jobs_C2L_test.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(len(jobs), "jobs ->", out)


def gbt_dir(tr, cols, key, lv):
    gb, _ = fit_gbt_grouped(tr[cols].values, tr.label.values, tr["clip"].values)
    b = tr[cols].copy()
    out = {}
    for name, setter in lv.items():
        bb = b.copy(); setter(bb)
        out[name] = float(gb.predict_proba(bb.values)[:, 1].mean())
    return out


def cmd_final(a):
    tr = pd.read_csv(os.path.join(ST, "cues_train.csv"), keep_default_na=False)
    tr["control_any"] = (tr.control > 0).astype(int)
    m2, info = fit_lr_grouped(tr[COLS2].values.astype(float), tr.label.values, tr["clip"].values)
    W, pc = tables(a.split, a.d3)
    y, cl = W.label.values, W["clip"].values
    Xo = W[COLS2].values.astype(float)
    Xp = np.column_stack([pc.p_walking, pc.p_looking, pc.p_intersection, pc.control_any_hat]).astype(float)
    W["R1_2L"] = m2.predict_proba(Xo)[:, 1]
    W["R3_2L"] = m2.predict_proba(Xp)[:, 1]
    R = dict(split=a.split, n=int(len(y)), pos=int(y.sum()), clips=int(len(np.unique(cl))), R1_2L_fit=info,
             control_any_counts=dict(true=int(W.control_any.sum()), perceived=int(pc.control_any_hat.sum())),
             control_any_perception=dict(accuracy=float((W.control_any.values == pc.control_any_hat.values).mean()),
                                         confusion=pd.crosstab(W.control_any, pc.control_any_hat).to_dict()),
             level_counts={int(k): dict(n=int(v), cross_rate=float(W.label[W.control == k].mean()))
                           for k, v in W.control.value_counts().sort_index().items()},
             auc=dict(R1_2L=auc_ci(y, W.R1_2L, cl), R3_2L=auc_ci(y, W.R3_2L, cl),
                      R1_3L=auc_ci(y, W.R1_cues, cl)),
             diff=dict(S1_2L=diff_ci(y, W.R1_2L, W.R3_2L, cl), R1_3L_minus_R1_2L=diff_ci(y, W.R1_cues, W.R1_2L, cl)))
    R["data_direction_train"] = gbt_dir(tr, COLS2, "control_any",
                                        {"control_any=0": lambda b: b.__setitem__("control_any", 0),
                                         "control_any=1": lambda b: b.__setitem__("control_any", 1)})
    R["data_direction_train"]["any_minus_none"] = R["data_direction_train"]["control_any=1"] - R["data_direction_train"]["control_any=0"]
    if a.c2l:
        _, P = order_mean([a.c2l], ["ped", "variant", "speed"])
        S = {(v, bool(sp)): g.set_index("ped").s.reindex(W.index).values for (v, sp), g in P.groupby(["variant", "speed"])}
        for sp in (True, False):
            W[f"R2_2L_sp{int(sp)}"] = S[("oracle2", sp)]
            W[f"R4_2L_sp{int(sp)}"] = S[("perceived2", sp)]
            R["auc"][f"R2_2L_sp{int(sp)}"] = auc_ci(y, W[f"R2_2L_sp{int(sp)}"], cl)
            R["auc"][f"R4_2L_sp{int(sp)}"] = auc_ci(y, W[f"R4_2L_sp{int(sp)}"], cl)
        R["diff"]["P1_2L_R2_minus_R4_sp1"] = diff_ci(y, W.R2_2L_sp1, W.R4_2L_sp1, cl)
        R["diff"]["P1_2L_R2_minus_R4_sp0"] = diff_ci(y, W.R2_2L_sp0, W.R4_2L_sp0, cl)
        R["diff"]["gap_2L_R1_minus_R2_sp0"] = diff_ci(y, W.R1_2L, W.R2_2L_sp0, cl)
        # cue-flip: Δs = s(cue stated present) − s(cue stated absent), same track, oracle row
        gb = json.load(open(os.path.join(ST, "stageB_results.json")))["gbt_cue_effects_train_pd"]
        ddir = dict(walking=gb["walking"], looking=gb["looking"], intersection=gb["intersection"],
                    control_any=R["data_direction_train"]["any_minus_none"])
        R["cue_flip"] = {}
        for sp in (True, False):
            res = {}
            for k in COLS2:
                so, sf = S[("oracle2", sp)], S[(f"flip2_{k}", sp)]
                d = np.where(W[k].values == 1, so - sf, sf - so)
                res[k] = dict(delta=float(np.nanmean(d)), ci_clip=clip_boot(lambda i: np.nanmean(d[i]), cl),
                              data_dir=float(ddir[k]), sign_agrees=bool(np.sign(np.nanmean(d)) == np.sign(ddir[k])))
            R["cue_flip"][f"sp{int(sp)}"] = res
        R["ties"] = {f"{v}_sp{int(sp)}": int(len(x) - len(np.unique(x))) for (v, sp), x in S.items() if v in ("oracle2", "perceived2")}
        T = json.load(open(os.path.join(ST, f"analysis_{a.split}.json")))["slices"]["all"]
        R["frozen_3L_reference"] = dict(P1=T["diff"]["P1_R2_minus_R4_sp1"], S1=T["diff"]["S1_R1_minus_R3"],
                                        gap=T["diff"]["oracle_to_VLM_gap_R1_minus_R2_sp0"],
                                        R2_sp1=T["auc"]["R2_sp1"], R4_sp1=T["auc"]["R4_sp1"])
    W[["clip", "label", "control", "control_any", "R1_cues", "R1_2L", "R3_2L"]
      + [c for c in W.columns if c.startswith(("R2_2L", "R4_2L"))]].to_csv(
        os.path.join(ST, "phase2b", f"control2_{a.split}{a.tag}_predictions.csv"))
    out = os.path.join(ST, "phase2b", f"control2_{a.split}{a.tag}.json")
    json.dump(R, open(out, "w"), indent=1, default=str)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["jobs", "final"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--d3", nargs="+", required=True)
    ap.add_argument("--samples", default=os.path.join(ST, "outputs", "samples_all"))
    ap.add_argument("--c2l", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    {"jobs": cmd_jobs, "final": cmd_final}[a.cmd](a)

import json, hashlib, collections, os
import numpy as np, pandas as pd, cv2
from common import *

JAAD_CLIPS = r"C:\Users\Siddhesh\OneDrive\Desktop\Sweden\Siddhesh\data\JAAD\JAAD_clips"

cfg = {
 "frozen_on": "2026-11-20", "note": "Frozen before any P2 model is trained. Changes go to deviations.md.",
 "time": {"bin_frames": BIN, "horizon_bins": H, "obs_frames": OBS, "landmark_stride_frames": LM_STRIDE, "fps": FPS},
 "event_rules": {"border_margin": 0.03, "border_edges": "all four image edges", "pie_ego_speed_pass_kmh": 5.0,
                 "censored": "clip end (<=2 frames from last), full occlusion over last 3 frames, interior disappearance",
                 "irrelevant": "K=2 at track end (main); excluded in sensitivity", "variants": ["main", "2b", "2c"], "margins": [0.02, 0.03, 0.05],
                 "jaad_onset": "crossing_point for attribute-crossers (per-frame cross label only if missing); attribute non-crossers stay non-crossers"},
 "splits": {"pie": {"train": ["set01", "set02", "set06"], "val": ["set04", "set05"], "test": ["set03"]},
            "jaad": "WACV default split (split_ids/default)"},
 "features": {"F0": ["ego_speed", "ego_acc", "box_h", "box_h_growth"], "F1": ["cx", "cy", "w", "h", "dcx", "dcy", "dh/h"],
              "F2": "F1 + ego_speed + ego_acc (PIE only)", "jaad": "F1 only"},
 "models": {"encoders": ["E-LR", "E-GRU(128)"], "heads": ["B-std", "B-lm", "B-lm-2s (extra)", "S-cens", "CR", "Naive-cens (JAAD)"],
            "seeds": 3, "optimiser": "AdamW", "early_stop": "val NLL (hazard heads) / val AUC (binary)"},
 "eval": {"AUC_horizon_s": 2.0, "controls": "event-free or cause-2 within t (primary); event-free only (secondary)",
          "ipcw": "Kaplan-Meier of censoring on landmark time", "bootstrap": "pedestrian-clustered, B=1000", "ci": 0.95},
 "gates": {
  "G0": {"agreement_pass_vs_censored": 0.90, "kappa": 0.80},
  "G1": {"a_F0_Bstd_AUC_Pstd_min": 0.80, "b_drop_Pstd_to_Plm_min": 0.05, "b_ci_excludes_0": True, "primary_encoder_features": "E-GRU,F2"},
  "G2": {"noninferior_margin_vs_Bstd_Pstd": 0.02, "gain_vs_Blm_Plm_auc2s_min": 0.02, "or_brier_lower_ci_excl_0": True, "primary_encoder_features": "E-GRU,F2"},
  "G3": {"cause2_loss_over_cause1_loss_min": 2.0, "primary_encoder": "E-GRU", "metric": "Wolbers-type competing-risks concordance at tau=H"},
  "G4": {"jaad_cif_diff_pp_min": 3.0, "ci_excludes_0": True, "horizon_s": 3.0}}}
p = os.path.join(ROOT, "pilot_config.json")
if not os.path.exists(p):
    json.dump(cfg, open(p, "w"), indent=1)
    open(os.path.join(ROOT, "pilot_config.sha256"), "w").write(hashlib.sha256(open(p, "rb").read()).hexdigest())

d = load_tracks()
rows = []
for ds in ["pie", "jaad"]:
    for t in d[ds]:
        r = dict(ds=ds, set=t["set"], video=t["video"], pid=t["pid"], crossing=t["crossing"], beh=t.get("beh", True), n_frames=len(t["frames"]),
                 first=int(t["frames"][0]), last=int(t["frames"][-1]), end_reason=end_reason(t),
                 ego_end=ego_speed_at(t, int(t["frames"][-1])))
        for v in ["main", "2b", "2c"]:
            K, f = type_track(t, v); r["K_" + v] = K; r["f_" + v] = f
        for m in [0.02, 0.05]:
            K, f = type_track(t, "main", m=m); r[f"K_m{m}"] = K
        if ds == "pie":
            r["ego_onset"] = ego_speed_at(t, r["f_main"]) if r["K_main"] == 1 else np.nan
        rows.append(r)
df = pd.DataFrame(rows)
os.makedirs(os.path.join(ROOT, "audit"), exist_ok=True)
for ds in ["pie", "jaad"]:
    df[df.ds == ds].to_csv(os.path.join(ROOT, "audit", f"audit_tracks_{ds}.csv"), index=False)


def md(df_):
    cols = [str(c) for c in df_.columns]
    out = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df_.iterrows():
        out += "| " + " | ".join(f"{x:.3g}" if isinstance(x, (float, np.floating)) else str(x) for x in r.values) + " |\n"
    return out


L = []
pie = df[df.ds == "pie"]
t1 = []
for k, name in [(1, "crossers"), (0, "non-crossers"), (-1, "irrelevant")]:
    s = pie[pie.crossing == k]
    t1.append(dict(group=name, n=len(s), border=int((s.end_reason == "border").sum()), border_pct=100 * (s.end_reason == "border").mean(),
                   occluded=int((s.end_reason == "occluded").sum()), clip_end=int((s.end_reason == "clip_end").sum()), interior=int((s.end_reason == "interior").sum()),
                   ego_end_median=s.ego_end.median(), ego_end_q25=s.ego_end.quantile(.25), ego_end_q75=s.ego_end.quantile(.75), ego_gt5_pct=100 * (s.ego_end > 5).mean()))
L.append("### PIE end-reason audit (reproduced from raw annotations)\n" + md(pd.DataFrame(t1)))
cr = pie[pie.crossing == 1]
L.append(f"Crossers: ego speed at crossing onset median {cr.ego_onset.median():.2f} km/h (IQR {cr.ego_onset.quantile(.25):.2f}-{cr.ego_onset.quantile(.75):.2f}).\n")
L.append("### PIE typed outcomes, main rule (K: 1 cross, 2 pass, 0 censored)\n" + md(pie.groupby(["crossing", "K_main"]).size().reset_index(name="n")))
jd = df[df.ds == "jaad"]
t3 = []
for name, s in [("JAAD_beh crossers", jd[(jd.beh) & (jd.crossing == 1)]), ("JAAD_beh non-crossers", jd[(jd.beh) & (jd.crossing == 0)]),
                ("JAAD_beh irrelevant", jd[(jd.beh) & (jd.crossing == -1)]), ("JAAD_all extras", jd[~jd.beh])]:
    c = s.end_reason.value_counts()
    t3.append(dict(group=name, n=len(s), **{k: int(c.get(k, 0)) for k in ["border", "clip_end", "occluded", "interior"]},
                   clip_end_pct=100 * c.get("clip_end", 0) / len(s), K_pass=int((s.K_main == 2).sum()), K_cens=int((s.K_main == 0).sum()), K_cross=int((s.K_main == 1).sum())))
L.append("### JAAD end-reason audit and typed outcomes\n" + md(pd.DataFrame(t3)))


def agree(a, b, s):
    s = s[(s[a] != 1) & (s[b] != 1)]
    return (s[a] == s[b]).mean(), len(s)


t4 = []
for ds_name, s in [("PIE", pie), ("JAAD", jd)]:
    for a, b in [("K_main", "K_2b"), ("K_main", "K_2c"), ("K_main", "K_m0.02"), ("K_main", "K_m0.05")]:
        ag, n = agree(a, b, s); t4.append(dict(dataset=ds_name, comparison=f"{a} vs {b}", agreement_pass_vs_cens_pct=100 * ag, n=n))
L.append("### Sensitivity of event typing (agreement of pass-vs-censored label on non-crossing tracks)\n" + md(pd.DataFrame(t4)))
jb = [t for t in d["jaad"] if t["beh"] and t["crossing"] == 1]
dif = []
for t in jb:
    idx = np.where(t["cross_f"] == 1)[0]
    if len(idx):
        dif.append(int(t["crossing_point"] - t["frames"][idx[0]]))
c = collections.Counter(dif)
L.append(f"JAAD beh crossers: crossing_point minus first per-frame crossing frame: 0 -> {c[0]}, -1 -> {c[-1]}, other -> {len(dif)-c[0]-c[-1]} (n={len(dif)}).")
nc = [t for t in d["jaad"] if t["beh"] and t["crossing"] != 1]
L.append(f"JAAD beh non-crossers/irrelevant that still carry per-frame cross==1 labels: {sum((t['cross_f']==1).any() for t in nc)} of {len(nc)} (kept as non-crossers in the main typing).\n")
open(os.path.join(WORK, "p0_tables.md"), "w").write("\n".join(L)); print("\n".join(L))


def strat_sample(s, n, key):
    groups = {k: g for k, g in s.groupby(key)}
    per = max(1, n // len(groups)); out = []
    for k, g in groups.items():
        out.append(g.sample(min(len(g), per), random_state=0))
    o = pd.concat(out)
    if len(o) < n:
        rest = s.drop(o.index); o = pd.concat([o, rest.sample(min(len(rest), n - len(o)), random_state=0)])
    return o.head(n)


pie_s = pie.copy(); pie_s["stratum"] = pie_s.K_main.map({1: "cross", 2: "pass", 0: "cens"}) + "/" + pie_s.end_reason
jaad_s = jd.copy(); jaad_s["stratum"] = jaad_s.K_main.map({1: "cross", 2: "pass", 0: "cens"}) + "/" + jaad_s.end_reason
sam = pd.concat([strat_sample(pie_s, 60, "stratum"), strat_sample(jaad_s, 60, "stratum")])
sam["true_end_reason"] = ""; sam["rater_pass2_end_reason"] = ""
sam[["ds", "set", "video", "pid", "stratum", "first", "last", "end_reason", "K_main", "ego_end", "true_end_reason", "rater_pass2_end_reason"]].to_csv(os.path.join(ROOT, "p0b_sample.csv"), index=False)
print("sample strata:\n", sam.groupby(["ds", "stratum"]).size())
od = os.path.join(ROOT, "p0b_jaad_strips"); os.makedirs(od, exist_ok=True)
tr = {(t["video"], t["pid"]): t for t in d["jaad"]}
n = 0
for _, r in sam[sam.ds == "jaad"].iterrows():
    t = tr[(r.video, r.pid)]
    cap = cv2.VideoCapture(os.path.join(JAAD_CLIPS, r.video + ".mp4"))
    tiles = []
    for off in [60, 20, 0]:
        fi = max(int(t["frames"][0]), int(t["frames"][-1]) - off); k = int(np.where(t["frames"] == fi)[0][0])
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi); ok, im = cap.read()
        if not ok:
            im = np.zeros((1080, 1920, 3), np.uint8)
        b = t["bbox"][k].astype(int); cv2.rectangle(im, (b[0], b[1]), (b[2], b[3]), (0, 0, 255), 6)
        cv2.putText(im, f"f{fi} (end-{off})", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 255), 6)
        tiles.append(cv2.resize(im, (640, 360)))
    cap.release()
    cv2.imwrite(os.path.join(od, f"{r.video}_{r.pid}.jpg"), np.hstack(tiles)); n += 1
print("jaad strips", n)
print("PIE videos needed for P0b:", sam[sam.ds == "pie"].groupby(["set", "video"]).ngroups)

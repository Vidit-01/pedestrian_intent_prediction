"""Phase 1 evaluation (frozen by phase2_config.json): S1-S4, own windows, phase controls, feature groups, Gate A, S3 analysis."""
import os, json, itertools
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
from common import *

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PRED = os.path.join(WORK, "preds_p8"); OUT = os.path.join(ROOT, "results"); os.makedirs(os.path.join(OUT, "figs"), exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]; B = 2000
m = pd.read_parquet(os.path.join(ROOT, "pp_pie.parquet")); mw = pd.read_parquet(os.path.join(ROOT, "windows_pie.parquet"))
mm = pd.read_parquet(os.path.join(WORK, "match_match_meta.parquet")); X = np.load(os.path.join(WORK, "pp_pie_X.npy"))
lm = m[m.split == "test"].reset_index(drop=True); Xte = X[(m.split == "test").values]
std = mw[(mw.split == "test") & (mw.kind == "std")].reset_index(drop=True)
mt = mm[mm.split == "test"].reset_index(drop=True)
T, d = lm["T"].values, lm.delta.values
peds = sorted(set(lm.key) | set(std.key) | set(mt.key)); pidx = {k: i for i, k in enumerate(peds)}; P = len(peds)
g = torch.Generator().manual_seed(2026)
C = torch.cat([torch.ones(1, P), torch.stack([torch.bincount(torch.randint(0, P, (P,), generator=g), minlength=P).float() for _ in range(B)])]).to(dev)
ped_lm, ped_std, ped_mt = [torch.tensor(df.key.map(pidx).values, device=dev) for df in (lm, std, mt)]

cross2 = (d == 1) & (T <= 10); pass2 = (d == 2) & (T <= 10)
SUB = {"S1": (((d == 1) & (T >= 6) & (T <= 10)), ((d == 2) & (T >= 6) & (T <= 10))),
       "S2": (cross2, pass2),
       "S3": (cross2, (T > 10) & ~((d == 0) & (T < 10))),
       "S4": (cross2, ~cross2 & ~((d == 0) & (T < 10)))}
y_std = std.y.values.astype(bool)
r_mt = mt.r.values; y_mt = mt.y.values.astype(bool)
edges = np.quantile(r_mt, np.linspace(0, 1, 7)[1:-1]); strat = np.digitize(r_mt, edges)


def gauc(score, pos, neg, ped):
    """returns (auc[B+1], pairs[B+1]) pedestrian-weighted AUC for all bootstrap replicates at once"""
    sel = np.where(pos | neg)[0]
    s = torch.tensor(score[sel], device=dev, dtype=torch.float64); o = torch.argsort(s)
    ispos = torch.tensor(pos[sel], device=dev)[o].float(); isneg = torch.tensor(neg[sel], device=dev)[o].float()
    w = C[:, ped[torch.tensor(sel, device=dev)][o]]
    cw = torch.cumsum(w * isneg, 1)
    num = (w * ispos * cw).sum(1); den = (w * ispos).sum(1) * (w * isneg).sum(1)
    return (num / den).cpu().numpy(), den.cpu().numpy()


def strat_auc(score):
    num = np.zeros(B + 1); den = np.zeros(B + 1)
    for s in range(6):
        mk = strat == s; a, pr = gauc(score[mk], y_mt[mk], ~y_mt[mk], ped_mt[torch.tensor(np.where(mk)[0], device=dev)])
        a = np.nan_to_num(a); num += a * pr; den += pr
    return num / den


def load(name): return np.load(os.path.join(PRED, name + ".npz"))
def lmscore(z, head, key): return z[key + "_z"] if head in ("bstd", "blm", "blm2", "bstdM") else z[key + "_F1"][:, 9]


def ci(arr): return float(arr[0]), float(np.percentile(arr[1:], 2.5)), float(np.percentile(arr[1:], 97.5))
def fmt(t): return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


rows = []; store = {}   # store[(head,fs)][metric] = (B+1,) mean over seeds ; per_seed[(head,fs)][metric] = list
per_seed = {}
def run_model(head, fs):
    res = {k: [] for k in ["own", "S1", "S2", "S3", "S4", "mt", "mt_strat"]}
    for s in SEEDS:
        z = load(f"p8_{head}_GRU_{fs}_s{s}")
        sc_lm = lmscore(z, head, "lm")
        sc_std = z["std_z"] if head in ("bstd", "blm", "blm2", "bstdM") else z["std_F1"][:, 19]     # CR scored by F1 at 4 s on benchmark windows (as pilot)
        sc_mt = z["mt_z"] if head in ("bstd", "blm", "blm2", "bstdM") else z["mt_F1"][:, 19]
        res["own"].append(gauc(sc_std, y_std, ~y_std, ped_std)[0])
        for k, (p_, n_) in SUB.items(): res[k].append(gauc(sc_lm, p_, n_, ped_lm)[0])
        res["mt"].append(gauc(sc_mt, y_mt, ~y_mt, ped_mt)[0]); res["mt_strat"].append(strat_auc(sc_mt))
    per_seed[(head, fs)] = {k: [float(a[0]) for a in v] for k, v in res.items()}
    store[(head, fs)] = {k: np.mean(v, 0) for k, v in res.items()}


MODELS = [(h, f) for h in ["bstd", "blm", "blm2", "cr"] for f in ["F0", "F1", "F2"]] + [("bstdM", f) for f in ["F0", "F1", "F2"]] + \
         [("bstd", f) for f in ["G_ego", "G_hgt", "G_xyv"]] + [("bstdM", f) for f in ["G_ego", "G_hgt", "G_xyv"]]
for h, f in MODELS:
    run_model(h, f); print("done", h, f, flush=True)

# ---------------- table 1: S1-S4 + own windows
lines = ["| model | feats | own windows | S1 (cross vs pass 1-2 s) | S2 (cross vs pass <=2 s) | S3 (cross vs nothing in 2 s) | S4 (cross vs all other) |", "|---|---|---|---|---|---|---|"]
name = {"bstd": "B-std", "blm": "B-lm", "blm2": "B-lm-2s", "cr": "CR", "bstdM": "B-std (matched-trained)"}
for (h, f) in MODELS:
    if h == "bstdM": continue
    st = store[(h, f)]
    lines.append(f"| {name[h]} | {f} | " + " | ".join(fmt(ci(st[k])) for k in ["own", "S1", "S2", "S3", "S4"]) + " |")
t1 = "\n".join(lines)
lines = ["| model | feats | metric | seed0 | seed1 | seed2 | seed3 | seed4 | mean |", "|---|---|---|---|---|---|---|---|---|"]
for (h, f) in MODELS:
    if h == "bstdM": continue
    for k in ["own", "S1", "S2", "S3", "S4"]:
        v = per_seed[(h, f)][k]; lines.append(f"| {name[h]} | {f} | {k} | " + " | ".join(f"{x:.3f}" for x in v) + f" | {np.mean(v):.3f} |")
t_seed = "\n".join(lines)

# ---------------- Gate A
gate = {}
lines = ["| feats | B-std: S1 - S3 | B-lm: S3 - S1 | B-lm-2s: S3 - S1 | CR: S3 - S1 |", "|---|---|---|---|---|"]
for f in ["F0", "F1", "F2"]:
    a = ci(store[("bstd", f)]["S1"] - store[("bstd", f)]["S3"]); b = ci(store[("blm", f)]["S3"] - store[("blm", f)]["S1"])
    b2 = ci(store[("blm2", f)]["S3"] - store[("blm2", f)]["S1"]); c = ci(store[("cr", f)]["S3"] - store[("cr", f)]["S1"])
    gate[f] = dict(bstd_S1_minus_S3=a, blm_S3_minus_S1=b, blm2=b2, cr=c)
    lines.append(f"| {f} | {fmt(a)} | {fmt(b)} | {fmt(b2)} | {fmt(c)} |")
t_gate = "\n".join(lines)
A = gate["F2"]; gateA = bool(A["bstd_S1_minus_S3"][1] > 0 and A["blm_S3_minus_S1"][1] > 0)

# ---------------- phase controls
lines = ["| model | feats | matched-test AUC | frames-to-end-stratified AUC |", "|---|---|---|---|"]
for (h, f) in MODELS:
    if f.startswith("G_") and h not in ("bstd", "bstdM"): continue
    st = store[(h, f)]; tag = {"bstd": "B-std (trained on original windows)", "bstdM": "B-std (retrained on matched windows)", "blm": "B-lm (landmark-trained)", "blm2": "B-lm-2s (landmark-trained)", "cr": "CR (landmark-trained)"}[h]
    lines.append(f"| {tag} | {f} | {fmt(ci(st['mt']))} | {fmt(ci(st['mt_strat']))} |")
t_phase = "\n".join(lines)
# AUC of frames-to-end alone on matched test (sanity)
a_r, _ = gauc(r_mt.astype(float), y_mt, ~y_mt, ped_mt); r_alone = ci(a_r)

# ---------------- feature groups
lines = ["| B-std features | own windows | S1 | S3 | S4 | matched-test (matched-trained) | stratified (matched-trained) |", "|---|---|---|---|---|---|---|"]
for f, lab in [("G_ego", "ego speed + acceleration only"), ("G_hgt", "box height + height growth only (distance proxy)"), ("G_xyv", "box centre x/y + velocity only"), ("F0", "F0 = ego + height (4 features)"), ("F1", "F1 = box only (7)"), ("F2", "F2 = all (9)")]:
    st = store[("bstd", f)]; sm = store[("bstdM", f)]
    lines.append(f"| {lab} | {fmt(ci(st['own']))} | {fmt(ci(st['S1']))} | {fmt(ci(st['S3']))} | {fmt(ci(st['S4']))} | {fmt(ci(sm['mt']))} | {fmt(ci(sm['mt_strat']))} |")
t_groups = "\n".join(lines)

# ---------------- S3 hypothesis analysis (B-std F0, 5-seed mean logit)
z = np.mean([lmscore(load(f"p8_bstd_GRU_F0_s{s}"), "bstd", "lm") for s in SEEDS], 0)
pos3, neg3 = SUB["S3"]; sel = pos3 | neg3
spd = Xte[:, -1, 7]; hgt = Xte[:, -1, 3]; zz = z[sel]; yy = pos3[sel]; sp = spd[sel]; hh = hgt[sel]
q = np.quantile(hh, [1 / 3, 2 / 3]); small = hh <= q[0]; slow = sp <= 5
rho_s = [spearmanr(sp[~yy], zz[~yy]), spearmanr(sp[yy], zz[yy])]; rho_h = [spearmanr(hh[~yy], zz[~yy]), spearmanr(hh[yy], zz[yy])]
med_pos = np.median(zz[yy])
cell = lambda mk: dict(n_ctrl=int((mk & ~yy).sum()), n_pos=int((mk & yy).sum()), ctrl_share_above_median_pos=float(((zz > med_pos) & mk & ~yy).sum() / max((mk & ~yy).sum(), 1)),
                       mean_z_ctrl=float(zz[mk & ~yy].mean()) if (mk & ~yy).any() else None, mean_z_pos=float(zz[mk & yy].mean()) if (mk & yy).any() else None)
cells = {"slow ego (<=5 km/h) & small box (bottom tercile height)": cell(slow & small), "slow ego & larger box": cell(slow & ~small), "faster ego & small box": cell(~slow & small), "faster ego & larger box": cell(~slow & ~small)}
auc_cells = {}
for nm, mk in [("slow&small", slow & small), ("slow&large", slow & ~small), ("fast&small", ~slow & small), ("fast&large", ~slow & ~small)]:
    mp, mn = mk & yy, mk & ~yy
    auc_cells[nm] = float(np.nan) if mp.sum() < 5 or mn.sum() < 5 else float((zz[mp][:, None] > zz[mn][None, :]).mean() + 0.5 * (zz[mp][:, None] == zz[mn][None, :]).mean())
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a_, v, lab in [(ax[0], sp, "ego speed at landmark (km/h)"), (ax[1], hh, "box height at landmark (fraction of image)")]:
    a_.hexbin(v[~yy], zz[~yy], gridsize=40, bins="log", cmap="Blues", mincnt=1); a_.scatter(v[yy], zz[yy], s=6, c="red", alpha=0.5, label="crossing within 2 s (S3 positives)")
    a_.set_xlabel(lab); a_.set_ylabel("B-std (F0) logit"); a_.legend(loc="lower right", fontsize=7)
ax[0].set_title("S3: blue = no outcome in 2 s (controls)"); plt.tight_layout(); plt.savefig(os.path.join(OUT, "figs", "s3_bstd_f0.png"), dpi=130); plt.close()
s3 = dict(spearman_ego_speed_ctrl=rho_s[0].statistic, spearman_ego_speed_pos=rho_s[1].statistic, spearman_height_ctrl=rho_h[0].statistic, spearman_height_pos=rho_h[1].statistic,
          median_pos_logit=float(med_pos), cells=cells, auc_within_cells=auc_cells, height_terciles=[float(x) for x in q])

json.dump(dict(per_seed={f"{h}|{f}": v for (h, f), v in per_seed.items()}, gate=gate, gateA=gateA, r_alone=r_alone, s3=s3), open(os.path.join(OUT, "p8_summary.json"), "w"), indent=1, default=float)
open(os.path.join(OUT, "p8_tables.md"), "w", encoding="utf-8").write("\n\n".join(["### T1\n" + t1, "### Tseed\n" + t_seed, "### Gate\n" + t_gate, "### Phase\n" + t_phase, "### Groups\n" + t_groups]))
print(t1); print(t_gate); print("GATE A", gateA); print(t_phase); print("r alone matched test", fmt(r_alone)); print(t_groups); print(json.dumps(s3, indent=1, default=float))

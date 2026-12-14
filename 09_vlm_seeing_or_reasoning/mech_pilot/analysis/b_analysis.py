"""Experiments B1 / B2 (CPU): recoveries, clip-bootstrap CIs, controls, validity checks, frozen test sites.
EXPERIMENT_CONFIG.md sections 6-7 (+ MP-02 for final-position sites).
  python mech_pilot/analysis/b_analysis.py val  <dir with b1_g*.jsonl, b2_g*.jsonl>   -> results/b*_val.*, results/frozen_sites.json
  python mech_pilot/analysis/b_analysis.py test <dir>                                 -> results/b*_test.*"""
import glob, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MP = os.path.join(HERE, "..")
SOR = os.environ.get("MP_SOR", os.path.join(MP, "..", "seeing_or_reasoning"))
RES = os.environ.get("MP_RES", os.path.join(MP, "results"))
CUES = ["walking", "looking", "crosswalk", "signal", "intersection"]
L_EVEN = list(range(0, 37, 2))
L_CTRL = [0, 6, 12, 18, 24, 30, 36]
NB = 2000
TOL_GATE = 0.02


def jl(d, pat):
    return [json.loads(l) for p in sorted(glob.glob(os.path.join(d, pat))) for l in open(p)]


def clip_of(split):
    c = pd.read_csv(os.path.join(SOR, f"cues_{split}.csv"))
    return dict(zip(c.track_id.astype(str), c["clip"]))


class Boot:
    """Clip bootstrap with one shared set of resamples (paired across all statistics)."""
    def __init__(self, clips, nb=NB, seed=0):
        u = sorted(set(clips))
        pos = {c: np.where(np.asarray(clips) == c)[0] for c in u}
        rng = np.random.default_rng(seed)
        self.idx = [np.concatenate([pos[u[j]] for j in rng.integers(0, len(u), len(u))]) for _ in range(nb)]
        self.n_clips = len(u)
        self.n = len(clips)

    def run(self, f):
        pt = f(np.arange(self.n))
        bs = np.array([f(i) for i in self.idx])
        bs = bs[np.isfinite(bs)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return dict(est=float(pt), lo=float(lo), hi=float(hi), lo90=float(np.percentile(bs, 5)),
                    p_le0=float((np.sum(bs <= 0) + 1) / (len(bs) + 1)))


def ratio(num, den):
    """recovery = mean(num) / mean(den) over rows where both are finite."""
    def f(i):
        a, b = num[i], den[i]
        m = np.isfinite(a) & np.isfinite(b)
        return np.mean(a[m]) / np.mean(b[m]) if m.sum() and np.mean(b[m]) != 0 else np.nan
    return f


def diff_ratio(n1, n2, den):
    f1, f2 = ratio(n1, den), ratio(n2, den)
    return lambda i: f1(i) - f2(i)


def mean_(x):
    return lambda i: np.nanmean(x[i])


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for r, j in enumerate(o):
        run = max(run, (len(ps) - r) * ps[j])
        adj[j] = min(1.0, run)
    return adj


# ------------------------------------------------------------------------------------------------ B1
def b1(d, split, frozen=None):
    R = jl(d, "b1_g*.jsonl")
    if not R:
        return None
    clip = clip_of(split)
    bad = sorted({r["ped"] for r in R if r["nan"] or not (np.isfinite(r["s_clean"]) and np.isfinite(r["s_corr"]))})
    R = [r for r in R if r["ped"] not in bad]                     # MP-03: tracks with non-finite scores are excluded
    df = pd.DataFrame(R)
    names = sorted({k for r in R for k in r["patch"]})
    out = dict(n_tracks=df.ped.nunique(), excluded_nonfinite=bad, checks={}, cues={})
    # validity: pre / sham must equal corrupted exactly; complete@18 must equal clean
    for nm, ref in (("pre@0", "s_corr"), ("pre@18", "s_corr"), ("sham@0", "s_corr"), ("sham@18", "s_corr"),
                    ("complete@18", "s_clean")):
        v = [abs(r["patch"][nm] - r[ref]) for r in R if nm in r["patch"]]
        if v:
            out["checks"][nm] = float(np.max(v))
    for st in (frozen or {}).get("all", []):
        v = [abs(r["patch"][f"sham_{st}"] - r["s_corr"]) for r in R if f"sham_{st}" in r["patch"]]
        out["checks"][f"sham_{st}"] = float(np.max(v)) if v else None
    rows = []
    for cue in CUES:
        g = df[df.cue == cue]
        peds = sorted(g.ped.unique())
        T = {p: g[g.ped == p] for p in peds}
        sc = np.array([T[p].s_clean.mean() for p in peds])
        sx = np.array([T[p].s_corr.mean() for p in peds])

        def pv(nm):
            return np.array([np.mean([pp[nm] for pp in T[p].patch]) if all(nm in pp for pp in T[p].patch) else np.nan
                             for p in peds])
        bt = Boot([clip[p] for p in peds])
        dlt = bt.run(mean_(sc - sx))
        res = dict(delta=dlt, clear=bool(dlt["lo"] > 0 or dlt["hi"] < 0), n=len(peds), n_clips=bt.n_clips, sites={})
        if split == "val":
            todo = [n for n in names if not n.startswith(("rdonor_", "pre@", "sham@"))]
        else:
            todo = frozen["b1"].get(cue, [])
        for nm in todo:
            x = pv(nm)
            if np.all(np.isnan(x)):
                continue
            s = dict(rec=bt.run(ratio(x - sx, sc - sx)))
            g_, ell = nm.split("@")
            rdn = f"rdonor_{nm}" if split == "test" else f"rdonor_{g_}@{ell}"
            xr = pv(rdn) if any(rdn in pp for pp in g.patch) else None
            if xr is not None and np.isfinite(xr).sum() >= 5:
                s["rdonor_rec"] = bt.run(ratio(xr - sx, sc - sx))
                s["rec_minus_rdonor"] = bt.run(diff_ratio(x - sx, xr - sx, sc - sx))
            res["sites"][nm] = s
            rows.append(dict(cue=cue, site=nm, group=g_, layer=int(ell), **{f"rec_{k}": v for k, v in s["rec"].items()},
                             **({f"rdonor_{k}": v for k, v in s["rdonor_rec"].items()} if "rdonor_rec" in s else {}),
                             **({f"minus_rdonor_lo": s["rec_minus_rdonor"]["lo"]} if "rec_minus_rdonor" in s else {})))
        out["cues"][cue] = res
    tab = pd.DataFrame(rows)
    # frozen-site rule (section 6) / confirmation
    if split == "val":
        fz = {}
        for cue, res in out["cues"].items():
            if not res["clear"]:
                continue
            rec = {k: v["rec"]["est"] for k, v in res["sites"].items()}
            w = [l for l in L_EVEN if rec.get(f"word@{l}", -9) >= 0.5]
            f = [l for l in L_EVEN if rec.get(f"final@{l}", -9) >= 0.5]
            fz[cue] = ([f"word@{max(w)}"] if w else []) + ([f"final@{min(f)}"] if f else [])
        out["frozen"] = fz
    else:
        fl = [(cue, nm, s) for cue, res in out["cues"].items() for nm, s in res["sites"].items()]
        ps = [s["rec"]["p_le0"] for _, _, s in fl]
        adj = holm(ps) if ps else []
        for (cue, nm, s), a in zip(fl, adj):
            s["p_holm"] = float(a)
            md = s.get("rec_minus_rdonor")
            s["confirmed"] = bool(a < 0.05 and (md is None or md["lo"] > -0.1))
    return out, tab


# ------------------------------------------------------------------------------------------------ B2
READOUTS = dict(cross=(0, 1), walking=(2, 3))


def b2(d, split, frozen=None):
    R = jl(d, "b2_g*.jsonl")
    if not R:
        return None
    R = sorted(R, key=lambda r: r["pair"]["idx"])
    n = len(R)
    sig = np.array([1.0 if r["pair"]["rec_walking"] == 1 else -1.0 for r in R])
    bt = Boot([r["pair"]["clip"] for r in R])
    names = sorted({k for r in R for k in r["patch"]})

    def s(v, ro, patch=False):
        i, j = READOUTS[ro]
        return np.array([np.mean([(r["patch"] if patch else r["base"])[v][i], (r["patch"] if patch else r["base"])[v][j]])
                         if v in (r["patch"] if patch else r["base"]) else np.nan for r in R])
    # validity gate: complete@0 must reproduce clean (MP-01); sham must reproduce corrupted
    gate = {}
    for nm, ref in (("complete@0", "clean"), ("sham_person@0", "corr"), ("sham_person@18", "corr")):
        if nm in names:
            gate[nm] = float(np.nanmax(np.abs(np.array([r["patch"][nm] for r in R if nm in r["patch"]]) -
                                              np.array([r["base"][ref] for r in R if nm in r["patch"]]))))
    for nm in names:
        if nm.startswith("sham_") and nm not in gate:
            gate[nm] = float(np.nanmax(np.abs(np.array([r["patch"][nm] for r in R]) - np.array([r["base"]["corr"] for r in R]))))
    out = dict(n_pairs=n, n_clips=bt.n_clips, n_nan=int(sum(r["nan"] for r in R)), gate=gate,
               gate_pass=bool(gate.get("complete@0", 9) <= TOL_GATE),
               complete18=None, readouts={},
               rel_change=dict({v: np.mean([r["rel_change_vs_clean"][v] for r in R], 0).tolist() for v in ("corr", "ctrl", "orig")}))
    rows = []
    for ro in READOUTS:
        sc, sx, sk = s("clean", ro), s("corr", ro), s("ctrl", ro)
        den = sig * (sc - sx)
        E = bt.run(mean_(den))
        spec = bt.run(lambda i: np.mean(den[i]) - np.mean((sig * (sc - sk))[i]))
        res = dict(E=E, specificity=spec, effective=bool(E["lo"] > 0), sites={},
                   s_means={v: float(np.mean(s(v, ro))) for v in ("orig", "clean", "corr", "ctrl")})
        if "complete@18" in names:
            res["complete18_rec"] = bt.run(ratio(sig * (s("complete@18", ro, True) - sx), den))
        site_names = [nm for nm in names if not nm.startswith(("randloc", "rdonor", "sham", "complete"))]
        for nm in site_names:
            num = sig * (s(nm, ro, True) - sx)
            g_, ell = nm.split("@"); ell = int(ell)
            st = dict(rec=bt.run(ratio(num, den)))
            if split == "val":
                lc = min(L_CTRL, key=lambda c: (abs(c - ell), c))
                rl, rd = f"randloc@{lc}", f"rdonor_person@{lc}"
            else:
                rl, rd = f"randloc_{nm}", f"rdonor_{nm}"
            if rl in names and not g_.startswith("final"):
                nr = sig * (s(rl, ro, True) - sx)
                st["randloc_rec"] = bt.run(ratio(nr, den))
                st["rec_minus_randloc"] = bt.run(diff_ratio(num, nr, den))
            if rd in names and not g_.startswith("final"):
                st["rdonor_rec"] = bt.run(ratio(sig * (s(rd, ro, True) - sx), den))
            res["sites"][nm] = st
            rows.append(dict(readout=ro, site=nm, group=g_, layer=ell, **{f"rec_{k}": v for k, v in st["rec"].items()},
                             randloc_est=st.get("randloc_rec", {}).get("est"), minus_randloc_lo=st.get("rec_minus_randloc", {}).get("lo"),
                             rdonor_est=st.get("rdonor_rec", {}).get("est")))
        out["readouts"][ro] = res
    tab = pd.DataFrame(rows)
    if split == "val":
        fz = {}
        for ro, res in out["readouts"].items():
            if not res["effective"]:
                continue
            ok = lambda st: st["rec"]["lo"] > 0 and st.get("rec_minus_randloc", {"lo": -1})["lo"] > 0
            pick = []
            for grp in ("person", "scene"):
                c = [(st["rec"]["est"], nm) for nm, st in res["sites"].items() if nm.split("@")[0] == grp and ok(st)]
                if c:
                    pick.append(max(c)[1])
            # MP-02: final@l is frozen as the earliest layer whose recovery CI lower bound > 0.5 (hand-off), not the max
            f = [int(nm.split("@")[1]) for nm, st in res["sites"].items() if nm.startswith("final@") and st["rec"]["lo"] > 0.5]
            if f:
                pick.append(f"final@{min(f)}")
            fz[ro] = pick
        out["frozen"] = fz
    else:
        fl = [(ro, nm, st) for ro, res in out["readouts"].items() for nm, st in res["sites"].items()
              if nm in frozen["b2"].get(ro, [])]
        ps = [max(st["rec"]["p_le0"], st.get("rec_minus_randloc", {"p_le0": 0})["p_le0"]) for _, _, st in fl]
        adj = holm(ps) if ps else []
        for (ro, nm, st), a in zip(fl, adj):
            st["p_holm"] = float(a)
            st["confirmed"] = bool(a < 0.05)
        out["confirmation"] = [dict(readout=ro, site=nm, rec=st["rec"]["est"], rec_lo90=st["rec"]["lo90"],
                                    minus_randloc_lo90=st.get("rec_minus_randloc", {}).get("lo90"),
                                    p_holm=st["p_holm"], confirmed=st["confirmed"]) for ro, nm, st in fl]
    return out, tab


def main(split, d):
    os.makedirs(RES, exist_ok=True)
    frozen = json.load(open(os.path.join(RES, "frozen_sites.json"))) if split == "test" else None
    if frozen:
        frozen["all"] = sorted({s for v in frozen["b1"].values() for s in v})
    r1, r2 = b1(d, split, frozen), b2(d, split, frozen)
    for tag, r in (("b1", r1), ("b2", r2)):
        if r is None:
            continue
        json.dump(r[0], open(os.path.join(RES, f"{tag}_{split}.json"), "w"), indent=1, default=float)
        r[1].to_csv(os.path.join(RES, f"{tag}_{split}_sites.csv"), index=False)
    if split == "val" and r1 and r2:
        fz = dict(b1=r1[0]["frozen"], b2=r2[0]["frozen"])
        json.dump(fz, open(os.path.join(RES, "frozen_sites.json"), "w"), indent=1)
        print("frozen", json.dumps(fz))
    if r1:
        print("B1 checks", r1[0]["checks"], "| deltas", {c: round(v["delta"]["est"], 3) for c, v in r1[0]["cues"].items()})
    if r2:
        print("B2 gate", r2[0]["gate"], "pass", r2[0]["gate_pass"],
              "| E", {ro: (round(v["E"]["est"], 3), round(v["E"]["lo"], 3)) for ro, v in r2[0]["readouts"].items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

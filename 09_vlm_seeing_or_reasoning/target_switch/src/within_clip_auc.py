"""Stage 0a: pooled vs within-clip vs co-temporal AUC from EXISTING frozen PIE test scores (descriptive; no inference).
Input: seeing_or_reasoning/analysis_predictions_test.csv (frozen analysis c80ba7b). Output: target_switch/results/within_clip_auc.{csv,json}.
- within-clip: concordance over crosser/non-crosser pairs from the same clip (PIE clip = video); ties = 0.5.
  clip-equal = mean of per-clip AUCs over clips with >= 1 of each class; pair-weighted = all within-clip pairs pooled.
- co-temporal: within-clip pairs whose 16-frame windows overlap by >= 8 frames (|f0_A - f0_B| <= 8).
- gap = pooled - within-clip, clip-cluster bootstrap (2,000, seed 0, sor_stats._boot_idx), paired on the same resample.
Usage: python target_switch/src/within_clip_auc.py"""
import json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TS = os.path.dirname(HERE)
ST = os.path.join(os.path.dirname(TS), "seeing_or_reasoning")
sys.path.insert(0, os.path.join(ST, "src"))
from sor_stats import SEED, _boot_idx, _pct, auc  # noqa: E402

METHODS = {"R0-C1": "C1", "R0-C2": "C2", "G": "G", "R1": "R1_cues", "R2": "R2_sp1", "R2 (speed off)": "R2_sp0",
           "R3": "R3", "R4(a)": "R4_sp1", "R4(a) (speed off)": "R4_sp0"}
REPORTED = {"R0-C1": 0.757, "R0-C2": 0.602, "G": 0.931, "R1": 0.777, "R2": 0.680, "R3": 0.614, "R4(a)": 0.577}
OVERLAP = 8


def clip_stats(d, col):
    """Per clip: (concordant mass, pairs) for all within-clip pairs and for co-temporal pairs; per-clip AUC."""
    out = {}
    for c, g in d.groupby("clip"):
        pos, neg = g[g.label == 1], g[g.label == 0]
        if len(pos) == 0 or len(neg) == 0:
            out[c] = (0.0, 0, 0.0, 0, np.nan)
            continue
        sp, sn = pos[col].values[:, None], neg[col].values[None, :]
        conc = (sp > sn) + 0.5 * (sp == sn)
        ov = np.abs(pos.f0.values[:, None] - neg.f0.values[None, :]) <= (16 - OVERLAP)
        out[c] = (float(conc.sum()), int(conc.size), float(conc[ov].sum()), int(ov.sum()), float(conc.mean()))
    return out


def summarise(st, clips):
    a = np.array([st[c] for c in clips], float)
    w_all = a[:, 0].sum() / a[:, 1].sum() if a[:, 1].sum() else np.nan
    w_co = a[:, 2].sum() / a[:, 3].sum() if a[:, 3].sum() else np.nan
    ce = np.nanmean(a[:, 4]) if np.isfinite(a[:, 4]).any() else np.nan
    co_clip = [st[c][2] / st[c][3] for c in clips if st[c][3] > 0]
    return dict(within_pairw=w_all, within_clipeq=ce, cotemp_pairw=w_co, cotemp_clipeq=float(np.mean(co_clip)) if co_clip else np.nan)


def main():
    d = pd.read_csv(os.path.join(ST, "analysis_predictions_test.csv"))
    y, cl = d.label.values, d["clip"].values
    idx = _boot_idx(cl, "clip", np.random.default_rng(SEED))
    rows, js = [], {}
    for name, col in METHODS.items():
        st = clip_stats(d, col)
        uc = sorted(st)
        pt = auc(y, d[col].values)
        s = summarise(st, uc)
        B = {k: [] for k in ("gap_pairw", "gap_clipeq", "gap_cotemp_pairw", "pooled", "within_pairw", "within_clipeq", "cotemp_pairw")}
        for i in idx:
            cb = cl[i]
            # clip multiset of the resample (each resampled clip once per draw)
            uc_b = list(pd.unique(cb))
            counts = pd.Series(cb).value_counts()
            mult = [c for c in uc_b for _ in range(int(counts[c] / (cl == c).sum()))]
            pb = auc(y[i], d[col].values[i])
            sb = summarise(st, mult)
            B["pooled"].append(pb); B["within_pairw"].append(sb["within_pairw"]); B["within_clipeq"].append(sb["within_clipeq"])
            B["cotemp_pairw"].append(sb["cotemp_pairw"])
            B["gap_pairw"].append(pb - sb["within_pairw"]); B["gap_clipeq"].append(pb - sb["within_clipeq"])
            B["gap_cotemp_pairw"].append(pb - sb["cotemp_pairw"])
        ci = {k: _pct([v for v in vals if np.isfinite(v)]) for k, vals in B.items()}
        n_pairs = sum(st[c][1] for c in uc); n_co = sum(st[c][3] for c in uc)
        n_clips_both = int(sum(np.isfinite(st[c][4]) for c in uc)); n_clips_co = int(sum(st[c][3] > 0 for c in uc))
        r = dict(method=name, column=col, pooled=pt, reported=REPORTED.get(name), matches_reported=(None if name not in REPORTED else
                 bool(round(pt, 3) == REPORTED[name])), **s,
                 gap_pairw=pt - s["within_pairw"], gap_clipeq=pt - s["within_clipeq"], gap_cotemp_pairw=pt - s["cotemp_pairw"],
                 n_within_pairs=n_pairs, n_clips_both_classes=n_clips_both, n_cotemp_pairs=n_co, n_clips_with_cotemp=n_clips_co)
        for k in ci:
            r[f"ci_{k}"] = ci[k]
        rows.append(r); js[name] = r
    os.makedirs(os.path.join(TS, "results"), exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TS, "results", "within_clip_auc.csv"), index=False)
    json.dump(dict(note="Descriptive, existing frozen PIE test scores (c80ba7b). R4(b)/(c) do not exist on test (TS-01). "
                        f"Co-temporal = window overlap >= {OVERLAP} frames.", rows=js),
              open(os.path.join(TS, "results", "within_clip_auc.json"), "w"), indent=1, default=float)
    f = lambda x: f"{x:.3f}"
    c = lambda v: f"[{v[0]:+.2f}, {v[1]:+.2f}]"
    print("| Method | pooled | within (pair-w) | within (clip-eq) | co-temporal (pair-w) | gap pooled−within (pair-w) | gap pooled−within (clip-eq) | gap pooled−co-temporal |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['method']} | {f(r['pooled'])} | {f(r['within_pairw'])} | {f(r['within_clipeq'])} | {f(r['cotemp_pairw'])} | "
              f"{r['gap_pairw']:+.3f} {c(r['ci_gap_pairw'])} | {r['gap_clipeq']:+.3f} {c(r['ci_gap_clipeq'])} | "
              f"{r['gap_cotemp_pairw']:+.3f} {c(r['ci_gap_cotemp_pairw'])} |")
    r = rows[0]
    print(f"within-clip pairs {r['n_within_pairs']} over {r['n_clips_both_classes']} clips; co-temporal pairs {r['n_cotemp_pairs']} "
          f"over {r['n_clips_with_cotemp']} clips; all pooled match reported: {all(x['matches_reported'] in (True, None) for x in rows)}")


if __name__ == "__main__":
    main()

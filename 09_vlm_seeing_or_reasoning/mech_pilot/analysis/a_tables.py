"""Table of where each cue is most linearly decodable (Experiment A deliverable), from results/a_probe_grid.csv + a_summary.json.
Selection is by train-CV AUC (never by val); val AUC with 95% clip CI is reported, with the layer-0 value of the same location.
  python mech_pilot/analysis/a_tables.py   -> results/a_peak_table.md"""
import json, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
CUES = ["walking", "looking", "crosswalk", "signal", "intersection"]
GROUPS = [("person", "person tokens, one temporal group"), ("scene", "scene tokens, one temporal group"),
          ("person_pool", "person tokens pooled over time"), ("scene_pool", "scene tokens pooled over time"),
          ("temporal", "person tokens, 8 groups concatenated"), ("final_own", "last position, own cue prompt"),
          ("final_cross", "last position, crossing prompt")]


def fmt(r):
    t = "" if r.t < 0 else f", t={int(r.t)}"
    return f"l={int(r.layer)}{t}: {r.val_auc:.3f} [{r.lo:.3f}, {r.hi:.3f}]"


def main():
    tab = pd.read_csv(os.path.join(RES, "a_probe_grid.csv"))
    s = json.load(open(os.path.join(RES, "a_summary.json")))
    L = ["| Cue | Peak location (by train CV) | Val AUC [95% clip CI] | Shuffle null at peak (mean / max of 20) | Same location at l=0 | Model's own yes/no score, val AUC |",
         "|---|---|---|---|---|---|"]
    for c in CUES:
        p = s["peaks"][c]["by_train_cv"]
        g0 = tab[(tab.cue == c) & (tab.group == p["group"]) & (tab.t == p["t"]) & (tab.layer == 0)]
        l0 = f"{g0.val_auc.iloc[0]:.3f}" if len(g0) else "-"
        sn = s["peaks"][c]["shuffle_null_20"]
        nv = s["native_val"][c]
        t = "" if p["t"] < 0 else f", t={int(p['t'])}"
        L.append(f"| {c} | {p['group']}, l={int(p['layer'])}{t} | {p['val_auc']:.3f} [{p['lo']:.3f}, {p['hi']:.3f}] | "
                 f"{sn['mean']:.3f} / {sn['max']:.3f} | {l0} | {nv['auc']:.3f} [{nv['lo']:.3f}, {nv['hi']:.3f}] |")
    L += ["", "Best location within each token group (by train CV), val AUC [95% clip CI]:", "",
          "| Cue | " + " | ".join(d for _, d in GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
    for c in CUES:
        cells = []
        for g, _ in GROUPS:
            d = tab[(tab.cue == c) & (tab.group == g)]
            cells.append(fmt(d.loc[d.cv_auc.idxmax()]) if len(d) else "-")
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L += ["", "Number of decodable locations (val CI lower bound > 0.5 and val AUC ≥ shuffle AUC + 0.05), out of all locations per cue:", "",
          "| Cue | decodable / total | of which at l = 0 |", "|---|---|---|"]
    for c in CUES:
        d = tab[tab.cue == c]
        L.append(f"| {c} | {int(d.decodable.sum())} / {len(d)} | {int(d[d.layer == 0].decodable.sum())} / {int((d.layer == 0).sum())} |")
    t = s["tests"]
    L += ["", "Pre-specified contrasts (dynamic = walking, looking; static = crosswalk, signal, intersection), Holm over the two:", "",
          "| Contrast | Estimate [95% CI] | Holm p (one-sided) |", "|---|---|---|",
          f"| D1 region: (person − scene pooled AUC, mean over layers 1–36), dynamic − static | {t['D1_region_']['contrast'] if False else t['D1_region']['contrast']:.3f} [{t['D1_region']['lo']:.3f}, {t['D1_region']['hi']:.3f}] | {t['D1_region']['p_holm']:.3f} |",
          f"| D2 temporal gain: (8-group concat − person pooled, even layers), dynamic − static | {t['D2_temporal_gain']['contrast']:.3f} [{t['D2_temporal_gain']['lo']:.3f}, {t['D2_temporal_gain']['hi']:.3f}] | {t['D2_temporal_gain']['p_holm']:.3f} |",
          "", "D3 (descriptive), train-CV peak layer of person tokens pooled: " + ", ".join(f"{c} {v}" for c, v in s["D3_person_pool_peak_layer"].items())]
    open(os.path.join(RES, "a_peak_table.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

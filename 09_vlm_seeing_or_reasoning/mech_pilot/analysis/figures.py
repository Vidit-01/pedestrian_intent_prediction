"""Figures for the mechanistic pilot (CPU). Reads results/ and writes figures/.
  python mech_pilot/analysis/figures.py"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("MP_RES", os.path.join(HERE, "..", "results"))
FIG = os.environ.get("MP_FIG", os.path.join(HERE, "..", "figures"))
CUES = ["walking", "looking", "crosswalk", "signal", "intersection"]
COL = dict(person="#2a6fdb", scene="#e07a1f", final="#3a9e5c", other="#8e5bb5", ctrl="#8a8a8a")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 1.6, "savefig.dpi": 200})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig_a():
    p = os.path.join(RES, "a_probe_grid.csv")
    if not os.path.exists(p):
        return
    tab = pd.read_csv(p)
    summ = json.load(open(os.path.join(RES, "a_summary.json")))
    fig, ax = plt.subplots(1, 5, figsize=(12, 2.6), sharey=True)
    for a, c in zip(ax, CUES):
        for g, col, lab in (("person_pool", COL["person"], "person tokens (pooled)"), ("scene_pool", COL["scene"], "scene tokens (pooled)"),
                            ("final_own", COL["final"], "last position, own cue prompt"),
                            ("final_cross", COL["other"], "last position, crossing prompt")):
            d = tab[(tab.cue == c) & (tab.group == g)].sort_values("layer")
            a.plot(d.layer, d.val_auc, color=col, label=lab)
            if g == "person_pool":
                a.fill_between(d.layer, d.lo, d.hi, color=col, alpha=0.15, lw=0)
                a.plot(d.layer, d.shuf_auc, color=COL["ctrl"], ls=":", lw=1.2, label="label-shuffle probe (person)")
        nv = summ["native_val"][c]["auc"]
        a.axhline(nv, color="#333333", ls="--", lw=1, label="model's own yes/no score")
        a.axhline(0.5, color="#bbbbbb", lw=0.8)
        a.set_title(c)
        a.set_xlabel("layer (0 = embeddings)")
    ax[0].set_ylabel("val AUC (probe fit on train)")
    ax[0].legend(loc="lower left", bbox_to_anchor=(0, -0.42), ncol=6, frameon=False)
    fig.suptitle("Experiment A: linear decodability of each cue by layer and token group (PIE val, 95% clip CI on person)", y=1.03)
    save(fig, "A_layer_profiles.png")
    # temporal heatmaps (person tokens per temporal group)
    fig, ax = plt.subplots(2, 5, figsize=(12, 4.4), sharex=True, sharey=True)
    for j, c in enumerate(CUES):
        for i, g in enumerate(("person", "scene")):
            d = tab[(tab.cue == c) & (tab.group == g)].pivot(index="t", columns="layer", values="val_auc")
            im = ax[i, j].imshow(d.values, aspect="auto", origin="lower", cmap="Blues", vmin=0.5, vmax=0.95,
                                 extent=[d.columns.min() - 0.5, d.columns.max() + 0.5, -0.5, 7.5])
            ax[i, j].grid(False)
            if i == 0:
                ax[i, j].set_title(c)
        ax[1, j].set_xlabel("layer")
    ax[0, 0].set_ylabel("person tokens\ntemporal group t")
    ax[1, 0].set_ylabel("scene tokens\ntemporal group t")
    fig.colorbar(im, ax=ax, shrink=0.8, label="val AUC")
    fig.suptitle("Experiment A: val AUC per temporal group (t = 0 oldest frame pair, 7 = newest) and layer", y=0.99)
    save(fig, "A_temporal_heatmaps.png")
    # temporal vs pooled (D2)
    fig, ax = plt.subplots(1, 5, figsize=(12, 2.3), sharey=True)
    for a, c in zip(ax, CUES):
        for g, col, lab in (("temporal", COL["other"], "8 temporal groups concatenated"), ("person_pool", COL["person"], "person pooled over time")):
            d = tab[(tab.cue == c) & (tab.group == g)].sort_values("layer")
            d = d[d.layer % 2 == 0]
            a.plot(d.layer, d.val_auc, color=col, label=lab, marker="o", ms=3)
        a.set_title(c); a.set_xlabel("layer")
    ax[0].set_ylabel("val AUC")
    ax[0].legend(loc="lower left", bbox_to_anchor=(0, -0.55), ncol=2, frameon=False)
    save(fig, "A_temporal_vs_pooled.png")


def fig_b1(split="val"):
    p = os.path.join(RES, f"b1_{split}.json")
    if not os.path.exists(p):
        return
    r = json.load(open(p))
    fig, ax = plt.subplots(1, 5, figsize=(12, 2.6), sharey=True)
    for a, c in zip(ax, CUES):
        res = r["cues"][c]
        for g, col in (("word", COL["person"]), ("sent", COL["other"]), ("post", COL["scene"]), ("final", COL["final"])):
            L = sorted(int(k.split("@")[1]) for k in res["sites"] if k.split("@")[0] == g)
            if not L:
                continue
            e = np.array([res["sites"][f"{g}@{l}"]["rec"]["est"] for l in L])
            lo = np.array([res["sites"][f"{g}@{l}"]["rec"]["lo"] for l in L])
            hi = np.array([res["sites"][f"{g}@{l}"]["rec"]["hi"] for l in L])
            a.plot(L, e, color=col, label=f"{g}", marker="o", ms=2.5)
            a.fill_between(L, lo, hi, color=col, alpha=0.12, lw=0)
            if g == "word":
                rd = [res["sites"][f"{g}@{l}"].get("rdonor_rec", {}).get("est", np.nan) for l in L]
                a.plot(L, rd, color=COL["ctrl"], ls=":", lw=1.2, label="word, random-video donor")
        d = res["delta"]
        a.set_title(f"{c}\nΔ = {d['est']:.2f} [{d['lo']:.2f}, {d['hi']:.2f}]" + ("" if res["clear"] else " (not clear)"))
        a.axhline(0, color="#bbbbbb", lw=0.8); a.axhline(1, color="#bbbbbb", lw=0.8, ls="--")
        a.set_xlabel("layer")
    ax[0].set_ylabel("recovery of crossing score")
    ax[0].set_ylim(-1.5, 2.2)
    ax[0].legend(loc="lower left", bbox_to_anchor=(0, -0.55), ncol=5, frameon=False)
    fig.suptitle(f"Experiment B1 ({split}): clean states (cue sentence present) patched into the corrupted run; bands = 95% clip CI, axis clipped", y=1.08)
    save(fig, f"B1_recovery_{split}.png")


def fig_b2(split="val"):
    p = os.path.join(RES, f"b2_{split}.json")
    if not os.path.exists(p):
        return
    r = json.load(open(p))
    fig, ax = plt.subplots(1, 2, figsize=(9, 2.8), sharey=True)
    for a, (ro, res) in zip(ax, r["readouts"].items()):
        for g, col, lab in (("person", COL["person"], "person cells"), ("scene", COL["scene"], "scene cells"),
                            ("final", COL["final"], "last text position")):
            L = sorted(int(k.split("@")[1]) for k in res["sites"] if k.split("@")[0] == g)
            if not L:
                continue
            S = [res["sites"][f"{g}@{l}"]["rec"] for l in L]
            a.plot(L, [s["est"] for s in S], color=col, label=lab, marker="o", ms=2.5)
            a.fill_between(L, [s["lo"] for s in S], [s["hi"] for s in S], color=col, alpha=0.12, lw=0)
        Lp = sorted(int(k.split("@")[1]) for k in res["sites"] if k.split("@")[0] == "person")
        rl = [(l, res["sites"][f"person@{l}"]["randloc_rec"]["est"]) for l in Lp if "randloc_rec" in res["sites"][f"person@{l}"]]
        if rl and split == "val":
            ctrl_l = sorted({min([0, 6, 12, 18, 24, 30, 36], key=lambda c: (abs(c - l), c)) for l, _ in rl})
            m = {min([0, 6, 12, 18, 24, 30, 36], key=lambda c: (abs(c - l), c)): v for l, v in rl}
            a.plot(ctrl_l, [m[l] for l in ctrl_l], color=COL["ctrl"], ls=":", marker="s", ms=2.5, label="random scene cells")
            rd = {min([0, 6, 12, 18, 24, 30, 36], key=lambda c: (abs(c - l), c)): res["sites"][f"person@{l}"].get("rdonor_rec", {}).get("est")
                  for l in Lp}
            a.plot(ctrl_l, [rd[l] for l in ctrl_l], color="#555555", ls="--", marker="^", ms=2.5, label="person cells, same-label donor")
        E = res["E"]
        a.set_title(f"{ro} readout: corruption effect E = {E['est']:.2f} [{E['lo']:.2f}, {E['hi']:.2f}]")
        a.axhline(0, color="#bbbbbb", lw=0.8); a.axhline(1, color="#bbbbbb", lw=0.8, ls="--")
        a.set_xlabel("layer")
    ax[0].set_ylabel("recovery (σ-signed)")
    ax[0].set_ylim(-1.2, 2.2)
    ax[0].legend(loc="lower left", bbox_to_anchor=(0, -0.36), ncol=5, frameon=False)
    fig.suptitle(f"Experiment B2 ({split}): clean video states patched into the person-swapped run", y=1.04)
    save(fig, f"B2_recovery_{split}.png")
    if split != "val":
        return
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.4), sharey=True)
    for a, (ro, res) in zip(ax, r["readouts"].items()):
        M = np.full((8, 4), np.nan)
        for i, l in enumerate((0, 8, 16, 24)):
            for t in range(8):
                k = f"person_t{t}@{l}"
                if k in res["sites"]:
                    M[t, i] = res["sites"][k]["rec"]["est"]
        im = a.imshow(M, origin="lower", aspect="auto", cmap="Blues", vmin=0, vmax=max(0.3, np.nanmax(M)))
        a.set_xticks(range(4)); a.set_xticklabels([0, 8, 16, 24]); a.grid(False)
        for t in range(8):
            for i in range(4):
                if np.isfinite(M[t, i]):
                    a.text(i, t, f"{M[t, i]:.2f}", ha="center", va="center", fontsize=6, color="#222222")
        a.set_title(f"{ro} readout"); a.set_xlabel("layer")
    ax[0].set_ylabel("temporal group t patched alone")
    fig.colorbar(im, ax=ax, shrink=0.8, label="recovery")
    save(fig, "B2_temporal_groups_val.png")


def fig_c():
    """Steering on test: score shift per direction and sign (mean over 79 tracks, 95% clip CI), alpha* = 0.5 and alpha = 2."""
    runs = [(t, os.path.join(RES, f"c_test{t}.json")) for t in ("", "_alpha2")]
    runs = [(t, json.load(open(p))) for t, p in runs if os.path.exists(p)]
    if not runs:
        return
    measures = [("shift_walking", "walking report"), ("shift_cross", "crossing prediction"),
                ("absshift_crosswalk", "|crosswalk report|"), ("absshift_signal", "|signal report|"),
                ("absshift_intersection", "|intersection report|")]
    fig, ax = plt.subplots(len(runs), len(measures), figsize=(12, 2.4 * len(runs)), sharey="row", squeeze=False)
    for i, (t, o) in enumerate(runs):
        keys = list(o["dirs"])
        for j, (m, lab) in enumerate(measures):
            a = ax[i, j]
            for y, k in enumerate(keys):
                r = o["dirs"][k][m]
                col = COL["ctrl"] if k.startswith("rand") else (COL["person"] if k.startswith("md") else COL["final"])
                a.errorbar(r["est"], y, xerr=[[r["est"] - r["lo"]], [r["hi"] - r["est"]]], fmt="o", ms=4, color=col, capsize=0, lw=1.2)
            a.axvline(0, color="#444", lw=0.8)
            a.set_yticks(range(len(keys)))
            a.set_yticklabels([k.replace("|", " ") for k in keys])
            a.invert_yaxis()
            a.set_title(f"{lab}, alpha = {o['alpha']['alpha_star']}" if j == 0 else lab)
            a.set_xlabel("score change (logits)")
    fig.suptitle("Steering at person@2 (walking directions from A; md = mean difference, lr = probe weight, rand = random): "
                 "test tracks, mean shift vs unsteered, 95% clip CI", y=1.02)
    fig.tight_layout()
    save(fig, "C_steering_test.png")


if __name__ == "__main__":
    fig_a()
    for s in ("val", "test"):
        fig_b1(s)
        fig_b2(s)
    fig_c()

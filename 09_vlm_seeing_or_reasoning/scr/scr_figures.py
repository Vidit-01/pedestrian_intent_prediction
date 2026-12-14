"""Figures 1 and 2 for results_scr.md, from scr/outputs/scr_results.json (no recomputation)."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(H, "outputs")
R = json.load(open(os.path.join(OUT, "scr_results.json")))
BLUE, ORANGE, AQUA, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})

# ---------------- Figure 1
rows = {"3B": [("G", "G"), ("R0-C2", "R0_C2_3B"), ("R4(a)", "R4a_3B"), ("R3(a)", "R3a_3B"), ("SCR-native", "SCR_native_3B"),
               ("SCR-probe", "SCR_probe_3B"), ("R1 (true cues)", "R1")],
        "7B": [("G", "G"), ("R0-C2", "R0_C2_7B"), ("R4(a)", "R4a_7B"), ("R3(a)", "R3a_7B"), ("SCR-native", "SCR_native_7B"), ("R1 (true cues)", "R1")]}
fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4), sharey=True)
for ax, (m, items) in zip(axes, rows.items()):
    for i, (lab, k) in enumerate(items):
        for off, src, col, face, name in ((-0.13, "stepA", BLUE, BLUE, "Full PIE test"), (0.13, "stepB", ORANGE, "white", "Phase-stratified")):
            d = R[src]["auc" if src == "stepA" else "phase_stratified_auc"][k]
            ax.plot([i + off] * 2, d["ci"], color=col, lw=1.5, solid_capstyle="round")
            ax.plot(i + off, d["auc"], "o", ms=6, mfc=face, mec=col, mew=1.5, label=name if i == 0 else None)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([l for l, _ in items], rotation=30, ha="right")
    ax.axhline(0.5, color=INK2, lw=0.8, ls=":"); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_title(f"Qwen2.5-VL-{m}", fontsize=10, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("Crossing AUC, PIE test (95% CI)")
axes[0].legend(frameon=False, loc="lower right", fontsize=8)
axes[0].set_ylim(0.4, 1.0)
fig.text(0.01, 0.01, "Phase-stratified = pairs compared only within quintiles of window position in the track. "
         "SCR-native-7B fitted on PIE val (239 tracks).", fontsize=7, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(os.path.join(OUT, "fig1_scr_auc.png"), dpi=200); plt.close(fig)

# ---------------- Figure 2
fig, axes = plt.subplots(1, 3, figsize=(8.0, 2.9), sharey=True)
for ax, c in zip(axes, ["walking", "signal", "crosswalk"]):
    cur = R["anchored_probe"]["lambda_curve"][c]; pc = R["stepD"]["per_cue"]["jaad"][c]["auc"]
    lam = [r["lam"] for r in cur]
    ax.plot(lam, [r["jaad_auc"] for r in cur], "-o", color=BLUE, lw=2, ms=4, label="Anchored probe, JAAD test")
    ax.plot(lam, [r["val_auc"] for r in cur], "--", color=INK2, lw=1, label="Anchored probe, PIE val (selects λ)")
    ax.axhline(pc["native"]["auc"], color=ORANGE, lw=1.5, ls="--", label="Native, JAAD")
    ax.axhline(pc["probe"]["auc"], color=AQUA, lw=1.5, ls=":", label="Frozen probe, JAAD")
    ax.axvline(R["anchored_probe"]["selection"][c]["lambda_selected"], color=INK2, lw=0.8)
    ax.set_xscale("log"); ax.set_title(c, fontsize=10, color=INK); ax.set_xlabel("λ (penalty on probe weights)")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("Cue AUC")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=7.5)
fig.text(0.01, 0.955, "Vertical line: λ chosen on PIE val. JAAD never used for selection.", fontsize=7, color=INK2)
fig.tight_layout(rect=(0, 0.1, 1, 0.95))
fig.savefig(os.path.join(OUT, "fig2_jaad_lambda.png"), dpi=200); plt.close(fig)
print("figures written")

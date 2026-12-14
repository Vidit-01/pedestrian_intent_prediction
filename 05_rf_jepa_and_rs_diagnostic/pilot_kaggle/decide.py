"""Merge the two Kaggle runs into decision_pilot.md and deviations.md, applying pilot.md §4's decision rules.
python decide.py --rg <reactgrid pilot dir> --g6 <pusht pilot_g6 dir> --out <dir>"""
import argparse
import json
import os


def j(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def decide(G):
    p = {k: bool(G[k].get("pass_")) for k in ("G1", "G2", "G3", "G4", "G5", "G6")}
    if not p["G1"]:
        return "STOP", ["G1 failed: current models do not fail specifically on reactive entities in ReactGrid. Check once that the reactive behaviours are strong enough (P0 and the Oracle ratio). If they are, the idea is dead."], p
    if not p["G2"]:
        return "STOP as an architecture paper", ["G1 passes but G2 fails: the trivial fix (CF-JEPA+a) suffices. A short diagnostic note is optional."], p
    if not p["G3"]:
        return "RE-PLAN", ["G1 and G2 pass, G3 fails: proceed only if Iso-Dream++ (official) also fails on reactive entities in the full study. Otherwise the per-agent claim is gone."], p
    lines, dec = [], "FULL GO"
    if not p["G4"]:
        lines.append("G4 failed: proceed, drop claim 2 (reactivity score); lead with counterfactual prediction in mixed scenes.")
        dec = "PROCEED (reduced claims)"
    elif not p["G5"]:
        lines.append("G4 passes, G5 fails: the score may reflect leakage. Investigate (leakage probe; RF-noEgoInv) before claiming it; demote to an analysis.")
        dec = "PROCEED (reduced claims)"
    if not p["G6"]:
        lines.append("G6 failed: proceed, but frame the paper as a trade-off, never 'better world model'. Investigate the cause first.")
        dec = "PROCEED (reduced claims)"
    if dec == "FULL GO":
        lines.append("All gates pass: full go, starting with E0 of the experiment design.")
    return dec, lines, p


DEVIATIONS = [
    "**LeWM and CF-JEPA (primary versions) use entity tokens.** All token models share the ViT-Tiny/8 encoder and ground-truth entity tokens, so the G2 kill test isn't confounded by RF-JEPA alone having masks. This also makes the G1 models token-level adaptations of LeWM and CF-JEPA rather than their published global-latent form. The published-recipe global-latent versions (`lewmg`, `cfg`, 1-step, history 3) are trained on mixed as secondary references only.",
    "**CF-JEPA is a re-implementation from arXiv 2610.00727** (no code was released): α = 3 and SIGReg 0.09 from the paper; predictor sizes and the gradient-reversal coefficient are not given in the paper, so they are chosen here (GRL coefficient 1).",
    "**Entity tokens carry the mask's location** through a learned linear map, for every token model. Without it the encoder discarded position (a probe reached only R² ≈ 0.05, and even a non-linear readout was at chance), because the mask-pooled appearance alone gives a trivially predictable target. Ground-truth masks already contain location, so no new information is added. This was fixed before the full run, from a 1,500-step learning check.",
    "**ReactGrid parameters were fixed from the unit tests, before any model was trained:** avoiders flee in proportion to the agent's closing speed (otherwise MI with the action is zero); exo-walk noise was reduced so the irreducible exo error doesn't dominate G1's denominator. Reactive entities use κ = 0.8.",
    "**The reactive class combines two error types.** Followers/avoiders use position error of the mean prediction; yielders use the energy distance over 16 rollouts, as pilot.md specifies for yielders. Their average is the 'reactive error'.",
    "**Neighbours in the response policy:** 3 nearest entities plus an always-available ego token. With 3 neighbours alone the agent can be absent, and a follower could not be predicted.",
    "**Training length is budget-limited:** 2,400 steps (batch 64) per token model and 6,000 per global-latent model, set from the measured T4 speed so the 60 runs fit a 12-hour session. pilot.md's estimate was 0.3–0.5 GPU-h per model.",
    "**LeWM-recipe adaptations:** multi-step (H = 8) rollouts for token models; SIGReg on 128 samples over 4 random time steps (the footprint of LeWM's batch). The encoder target is LeWM's own (no EMA, no stop-gradient), per pilot.md's 'SIGReg (LeWM recipe)'. Spec loss sums are means here, so that SIGReg's 0.09 keeps its LeWM scale; policy weight β = 1 and gate λ_g = 0.01 are unspecified choices.",
    "**G5 scores every σ model on the common mixed σ = 0.3 test episodes,** so only the training data changes with σ.",
    "**Counterfactual ground truth for yielders uses 16 samples,** one replaying the logged noise and 15 fresh, so the energy distance uses all 16.",
    "**G6 is budget-limited and low-resolution for the trained models.** The reproduction check uses LeWM's released weights at 224 px. The comparison trains LeWM and RF-JEPA for 16,000 steps on 3,500 episodes at 112 px, far less than LeWM's published training, so absolute success rates are not comparable with the paper. A G6 pass is non-inferiority of RF-JEPA against the LeWM trained under the same budget.",
    "**G6 entity masks are discs around the simulator's agent and block positions** (r = 5 and 16 px at 112 px), not exact rendered masks; RF-JEPA's PushT rollouts use one policy sample per CEM candidate (idea.md's M = 8 is reduced for planning cost).",
    "**Published reference for G6:** 96.0%, the number CF-JEPA's paper quotes from the LeWM source. The pilot compares against numbers re-run here, and this one is used only for the harness reproduction check.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rg", required=True)
    ap.add_argument("--g6", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    G = j(os.path.join(a.rg, "gates_g1_g5.json"))
    G["G6"] = j(os.path.join(a.g6, "gate_g6.json"))
    dec, lines, p = decide(G)
    meta = G["meta"]
    def pf(k):
        return "PASS" if p[k] else "FAIL"
    def g(k, default="n/a"):
        return G.get(k, default)
    g1, g2, g3, g4, g5, g6 = G["G1"], G["G2"], G["G3"], G["G4"], G["G5"], G["G6"]
    md = [
        "# decision_pilot.md: Is RF-JEPA worth pursuing?", "",
        f"*Merged from the Kaggle runs. Config hash (sha256 of pilot_config.json, written before any model was trained): `{meta['cfg_hash']}`.*", "",
        f"## Decision: **{dec}**", ""] + [f"- {l}" for l in lines] + ["", "## Gates", "", "| Gate | Result | Key numbers |", "|---|---|---|",
        f"| G1 Problem exists | {pf('G1')} | {json.dumps({k: g1[k] for k in ('lewm', 'cf', 'oracle_ratio') if k in g1})} |",
        f"| G2 Beats CF-JEPA+a | {pf('G2')} | {json.dumps({k: v for k, v in g2.items() if k != 'pass_'})} |",
        f"| G3 Per-agent matters | {pf('G3')} | {json.dumps({k: v for k, v in g3.items() if k != 'pass_'})} |",
        f"| G4 Reactivity recoverable | {pf('G4')} | {json.dumps({k: v for k, v in g4.items() if k != 'pass_'})} |",
        f"| G5 Identification, not leakage | {pf('G5')} | {json.dumps({k: v for k, v in g5.items() if k != 'pass_'})} |",
        f"| G6 No PushT regression | {pf('G6')} | official LeWM {g6['official_success']:.1f}% (published {g6['published']}, gap {g6['repro_gap_points']:+.1f}); trained LeWM {g6['trained_lewm_success']:.1f}%, RF-JEPA {g6['trained_rf_success']:.1f}%; Δ {g6['diff_rf_minus_lewm_points']:+.1f} pts, CI {g6['ci']}; T-block reactivity {g6['tblock_reactivity']} |",
        "", f"Runs completed: {meta['n_runs']} of {meta['n_jobs']}. ReactGrid session {meta['hours']:.1f} h, PushT session {g6['hours']:.1f} h.",
        "", "## Known pilot limitations", "",
        "- **Ground-truth masks:** real-world entity extraction is not tested.",
        "- **RF-shared is a proxy for Iso-Dream++.** The official Iso-Dream++ comparison is in the full study. A G3 pass is necessary, not sufficient.",
        "- **One standard benchmark (PushT),** at a reduced training budget.",
        "- **ReactGrid is ours.** Reviewers will want results on others' benchmarks and a second reactive environment.",
        "- 3 seeds; treat borderline passes as \"investigate\".",
        "", "Deviations from the plan are in `deviations.md`.",
    ]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "decision_pilot.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(a.out, "deviations.md"), "w", encoding="utf-8") as f:
        f.write("# deviations.md\n\nDeviations from, and operational interpretations of, `pilot.md`.\n\n" + "\n".join(f"{i+1}. {d}" for i, d in enumerate(DEVIATIONS)) + "\n")
    print(dec, p)


if __name__ == "__main__":
    main()

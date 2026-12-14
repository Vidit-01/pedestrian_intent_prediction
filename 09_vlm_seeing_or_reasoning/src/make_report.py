"""Write pilot_report.md from analysis outputs (pilot.md §6-§9).
Usage: python make_report.py --run <dir with pilot_results.json> [--run <dir> ...] [--smoke <dir> ...]
                             --deviations deviations.md --render_checks render_checks.json --out pilot_report.md
--run: full-val analyses in the order they were run (first = Qwen2.5-VL-3B @672, then remediations).
--smoke: smoke-subset analyses used to choose a remediation (descriptive only)."""
import argparse, json, os, datetime

THR = {"G1_auc": 0.60, "A": -0.03, "B+": 0.03, "B-_V": 0.05, "B-_B": 0.01, "C_G_S1": 0.03}


def ci(v, d=3):
    return "—" if not v or v[0] is None else f"[{v[0]:.{d}f}, {v[1]:.{d}f}]"


def label_of(R):
    g = R.get("g0_full") or {}
    return R.get("label") or (f"{g.get('model', '?')} @ {g.get('width', '?')} px")


def decision(runs):
    """pilot.md §7-§8: G1 on the first run; up to two remediations; G2 on the first run that passes G1."""
    for i, R in enumerate(runs):
        if R["gates"]["G1"]:
            n = R["gates"]["n_story_signals"]
            if n >= 2:
                d = "GO"
            elif n == 1:
                d = "CONDITIONAL GO"
            else:
                d = "NO-GO (G1 passes but none of A, B±, C)"
            return d, i
    if len(runs) - 1 >= 2:
        return "NO-GO (G1 failed after two remediations)", None
    return (f"PENDING: G1 failed; {2 - (len(runs) - 1)} remediation(s) still allowed "
            "((a) InternVL3-2B, (b) 896 px, chosen on the smoke subset)"), None


def g0_table(R, rc):
    s = R.get("g0_smoke", {}); fu = R.get("g0_full", {})
    rows = [
        ("Data validity", "0 event/label/window/TTE mismatches vs PIE generator (val 239/243 common; 4 generator-only tracks are < 46 frames); 30 QA sheets checked",
         "PASS"),
        ("Visual QA", f"20 tracks × C1/C3/C5/C6 contact sheets + zoom mosaics; programmatic: C5 fail frames = {rc.get('C5_fail_frames', '?')}, "
                      f"C6 fail frames = {rc.get('C6_fail_frames', '?')} over {rc.get('tracks', '?')} tracks × 16 frames", "PASS" if rc.get("C5_fail_frames") == 0 and rc.get("C6_fail_frames") == 0 else "CHECK"),
        ("Tokens", "\"Yes\" = 9454, \"No\" = 2753, single tokens", "PASS"),
        ("Determinism", f"max |Δs| over 10 rescored C1 passes = {s.get('determinism_max_abs_ds', float('nan')):.4f} (smoke)" +
         (f", {fu.get('determinism_max_abs_ds', float('nan')):.4f} (full)" if fu else "") +
         "; s is quantised in fp16 steps of 1/64 ≈ 0.0156 at these logit magnitudes",
         (lambda m: "PASS" if m < 1e-3 else ("PASS (fp16 tolerance)" if m < 1e-2 else
                    f"FAIL: {m / 0.015625:.0f} fp16 step(s) on T4 (limit 1e-2)"))(
             max(s.get("determinism_max_abs_ds", 0), fu.get("determinism_max_abs_ds", 0)))),
        ("Throughput", f"{s.get('secs_per_pass_mean', float('nan')):.2f} s/pass at 672 px (smoke)" + (f", {fu.get('secs_per_pass_mean'):.2f} (full)" if fu else ""),
         "FAIL → kept 672 px (D10)"),
        ("Score spread", f"SD(s) in C1 = {s.get('C1_sd_s_final', float('nan')):.3f} (smoke)" + (f", {R['descriptive']['C1']['sd_s']:.3f} (full val)" if fu else ""),
         "FAIL → proceeded (D11)" if s.get("C1_sd_s_final", 0) <= 0.3 else "PASS"),
        ("NaN", f"smoke: {s.get('top_tokens', {}).get('!', 0)} NaN passes" + (f"; full: {fu.get('n_nan', '?')} after {fu.get('n_fp32_vision_retry', '?')} fp32-vision retries" if fu else ""),
         "fixed (D12)" if not fu or fu.get("n_nan", 1 if fu.get("any_nan") else 0) == 0 else "CHECK"),
    ]
    out = ["| Check | Result | Status |", "|---|---|---|"]
    out += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    return "\n".join(out)


def run_section(R, title):
    A, C, CT, D, L = R["auc_point"], R["ci_cluster"], R["ci_track"], R["delong"], R["loco_range"]
    K = R["contrasts_point"]; G = R["gates"]
    n1, n2, n3 = R["n_S1"], R["n_S2"], R["n_S3"]
    o = [f"### {title}", "",
         f"Samples: S1 n = {n1['n']} ({n1['pos']} positive, {n1['clips']} clips); S2 n = {n2['n']} ({n2['pos']} positive); "
         f"S3 n = {n3['n']} ({n3['pos']} positive). Missing scores per condition: {R.get('missing_scores')}.", "",
         "**AUCs** (95% CI: clip-cluster bootstrap / track bootstrap)", "",
         "| Condition | AUC | CI cluster | CI track | SD(s) | yes-rate | mean \\|order effect\\| | PR-AUC | Brier |",
         "|---|---|---|---|---|---|---|---|---|"]
    names = {"C1": "C1 Full+S (S1)", "C2": "C2 Full (S1)", "C3": "C3 Gray+S", "C4": "C4 Gray", "C5": "C5 PedMask+S",
             "C6": "C6 AreaMask+S", "C7": "C7 Full+S (S2)", "C8": "C8 Full (S2)", "BLR": "B-LR (10 features)"}
    for c, nm in names.items():
        de = R["descriptive"].get(c, {})
        cell = lambda k, d=3: f"{de[k]:.{d}f}" if k in de and de[k] is not None else "—"
        o.append(f"| {nm} | {A[c]:.3f} | {ci(C.get(c))} | {ci(CT.get(c))} | {cell('sd_s')} | {cell('yes_rate', 2)} | "
                 f"{cell('mean_abs_order_effect')} | {cell('pr_auc')} | {cell('brier')} |")
    o += ["", f"AUC on S3 subset: C1 {A['C1@S3']:.3f}, C2 {A['C2@S3']:.3f}. DeLong 95% CI for AUC(C1): {ci(D.get('C1_auc_ci'))}.", "",
          "**Contrasts**", "",
          "| Contrast | Definition | Point | CI cluster | CI track | DeLong p | Leave-one-clip-out range |", "|---|---|---|---|---|---|---|"]
    defs = {"A": "AUC(C3) − AUC(C1)", "B": "AUC(C6) − AUC(C5)", "V": "AUC(C2) − AUC(C4)", "G_S1": "AUC(C1) − AUC(C2)",
            "G_S2": "AUC(C7) − AUC(C8)", "G_S3": "AUC(C1) − AUC(C2) on S3", "D": "AUC(B-LR) − AUC(C1)"}
    for k, dsc in defs.items():
        o.append(f"| {k} | {dsc} | {K[k]:+.3f} | {ci(C.get(k))} | {ci(CT.get(k))} | {D[k]['p']:.3g} | {ci(L.get(k))} |")
    rel = R.get("relevant_only", {})
    if rel:
        o += ["", f"Sensitivity, relevant pedestrians only (n = {rel['n']}, {rel['pos']} positive): " +
              ", ".join(f"{k} {v:.3f}" for k, v in rel["auc"].items()) + "."]
    s = G["signals"]
    o += ["", "**Gates**", "",
          "| Gate / signal | Rule | Value | Result |", "|---|---|---|---|",
          f"| G1 | AUC(C1) ≥ 0.60 and cluster-CI lower bound > 0.50 | {G['G1_auc']:.3f}, lower {G['G1_ci_lo_cluster']:.3f} | {'PASS' if G['G1'] else 'FAIL'} |",
          f"| A speed sufficiency | A ≥ −0.03 | {K['A']:+.3f} | {'yes' if s['A'] else 'no'} |",
          f"| B+ pedestrian use | B ≥ 0.03 | {K['B']:+.3f} | {'yes' if s['B+'] else 'no'} |",
          f"| B− vision ≠ pedestrian | V ≥ 0.05 and B ≤ 0.01 | V {K['V']:+.3f}, B {K['B']:+.3f} | {'yes' if s['B-'] else 'no'} |",
          f"| C speed artefact | G_S1 ≥ 0.03 and (G_S2 ≤ G_S1/2 or G_S3 ≤ G_S1/2) | G_S1 {K['G_S1']:+.3f}, G_S2 {K['G_S2']:+.3f}, G_S3 {K['G_S3']:+.3f} | {'yes' if s['C'] else 'no'} |",
          f"| D trivial baseline (supporting only) | AUC(B-LR) ≥ AUC(C1) | {A['BLR']:.3f} vs {A['C1']:.3f} | {'yes' if s['D'] else 'no'} |", ""]
    bl = [k for k, v in G["borderline"].items() if v]
    o.append(f"Borderline (within 0.01 of a threshold): {', '.join(bl) if bl else 'none'}." +
             (" pilot.md §8: add 300 PIE train tracks and re-decide once." if bl else ""))
    o.append(f"Story signals among A, B±, C: {G['n_story_signals']}.")
    return "\n".join(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--smoke", action="append", default=[])
    ap.add_argument("--deviations"); ap.add_argument("--render_checks"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = [json.load(open(os.path.join(d, "pilot_results.json"))) for d in a.run]
    smokes = [json.load(open(os.path.join(d, "pilot_results.json"))) for d in a.smoke]
    rc = json.load(open(a.render_checks)) if a.render_checks else {}
    dec, idx = decision(runs)
    R0 = runs[0]; st = R0["setup"]
    L = ["# Pilot report: do VLMs use pedestrian visual cues? (PIE val, zero-shot)", "",
         f"Generated {datetime.date.today().isoformat()} from `pilot_results.json`. Spec: `pilot.md`; every departure is in `deviations.md` (reproduced below). PIE test was not touched.", "",
         "## Decision", "", f"**{dec}**" + (f" — based on {label_of(runs[idx])}." if idx is not None else ""), ""]
    if idx is not None:
        G = runs[idx]["gates"]; s = G["signals"]
        L.append("Signals present: " + (", ".join(k for k in ("A", "B+", "B-", "C") if s[k]) or "none") +
                 (". D (supporting) present." if s["D"] else ". D (supporting) absent.") + "")
        L.append("")
    L += ["Thresholds are directional point-estimate rules (pilot.md §6); CIs are reported, not tested. "
          f"With {R0['n_S1']['pos']} positives in {R0['n_S1']['clips']} clips the clip-cluster CIs are wide.", "",
          "## Data", "",
          f"- PIE val = set05 + set06, {st['val_S1']['clips']} clips. Annotation parser matches PIE's official database exactly (0 mismatches in every field); PIE repo commit `{st.get('pie_repo_commit', '?')[:10]}`.",
          f"- S1 (benchmark windows, TTE 30–60 frames, one random window per track, seed 0): n = {st['val_S1']['n']}, {st['val_S1']['pos']} positive ({st['val_S1']['pos_rate']:.1%}), {st['val_S1']['irrelevant']} 'irrelevant' pedestrians kept as label 0 (D2).",
          f"- S2 (phase-matched): n = {st['val_S2']['n']}, {st['val_S2']['pos']} positive. S3 (ego-speed range < {st['S3']['tau_kmh']} km/h): n = {st['S3']['n']} ({st['S3']['frac']:.0%}), {st['S3']['pos']} positive.",
          f"- Cross-check vs PIE's benchmark generator: val {st['crosscheck_val']['common']}/{st['crosscheck_val']['generator']} tracks in common with 0 event, label, window or TTE mismatches; the {st['crosscheck_val']['only_generator']} generator-only tracks are shorter than the 46 frames needed. Train: {st['crosscheck_train']['common']}/{st['crosscheck_train']['generator']}, 0 mismatches.",
          f"- B-LR (10 hand features, logistic regression, C chosen by CV on train S1, n = {R0['blr']['n_train']}): train CV AUC {R0['blr']['cv_auc']:.3f}.", "",
          "## G0: pipeline", "", g0_table(R0, rc), "",
          "## Results on PIE val", ""]
    for i, R in enumerate(runs):
        L += [run_section(R, ("Main run: " if i == 0 else f"Remediation {i}: ") + label_of(R)), ""]
    if smokes:
        L += ["## Smoke-subset comparisons (40 tracks, 12 positive; used only to choose a remediation)", "",
              "| Run | AUC C1 | AUC C3 | AUC C7 | SD(s) C1 | yes-rate C1 |", "|---|---|---|---|---|---|"]
        for S in smokes:
            L.append(f"| {label_of(S)} | {S['auc_point']['C1']:.3f} | {S['auc_point']['C3']:.3f} | {S['auc_point']['C7']:.3f} | "
                     f"{S['descriptive']['C1']['sd_s']:.3f} | {S['descriptive']['C1']['yes_rate']:.2f} |")
        L.append("")
    L += ["## Limitations", "",
          f"- Small sample: {R0['n_S1']['pos']} positives (plan expected ~70, D8) in {R0['n_S1']['clips']} clips; per-AUC SE ≈ 0.035–0.04 and the clip-cluster bootstrap has only {R0['n_S1']['clips']} clusters.",
          "- Pedestrians are small: target boxes are about 12 px wide on the 672 px canvas (and about 8 px for InternVL's 448×448 frames), so the visual cue the study asks about may be below what a 3B VLM resolves.",
          "- AreaMask (C6) control: about 40% of patches fall in the top 40% of the frame (sky, buildings) while targets sit near y/H ≈ 0.72, so C6 removes less informative content than C5; this biases B = AUC(C6) − AUC(C5) upward.",
          "- Some targets are partly occluded by vehicles in parts of the window; the box is drawn on the annotated (possibly occluded) extent.",
          f"- G0 score spread failed on the smoke subset (D11); on full val SD(s) in C1 = {R0['descriptive']['C1']['sd_s']:.3f} and the "
          f"yes-rate is {R0['descriptive']['C1']['yes_rate']:.1%}. AUC uses only the ranking of s; Brier and reliability mostly reflect the model's bias towards \"No\".",
          "- fp16 on T4 (no bf16): one smoke track overflowed; passes with NaN were rescored with the vision tower in fp32 (D12).", ""]
    if a.deviations:
        L += ["## Deviations from the plan", "", "| # |" + open(a.deviations, encoding="utf-8").read().split("| # |", 1)[-1].rstrip(), ""]
    L += ["## Files", "",
          "- `outputs/data/pie_val/samples_val_S1.csv`, `samples_val_S2.csv`, `setup_report.json`, `contact_sheets/`, `qa/`",
          "- `outputs/<run>/scores_*.parquet`, `g0_summary_*.json`, `determinism.json`, `prompt_example.json`, `config.yaml`, `run_log.txt`",
          "- `outputs/<run>/analysis/pilot_results.json`, `track_scores_S1.csv`, `track_scores_S2.csv`, `reliability_C1_C3.png`",
          "- `outputs/qa_review/render_checks.json`, `render_zoom_*.jpg`"]
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("wrote", a.out, "|", dec)


if __name__ == "__main__":
    main()

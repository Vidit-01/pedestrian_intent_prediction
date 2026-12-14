"""Cross-model table, PIE test (AGENT_PROMPT Stage 3 item 3), IV-12. Reads only existing frozen outputs:
Qwen-3B seeing_or_reasoning/analysis_test.json; Qwen-7B scale_7b/val_rushabh/study7b/analysis_test.json;
InternVL3-2B/8B internvl/study_<m>/analysis_test.json; A1 from internvl/addons/a1_result_<tag>.json (Qwen-3B = s4c passes,
check equal to WP-24; Qwen-7B has no A1 run); A2 from a2_result_<M>.json (Qwen-7B row = the SCR study's reader, reproduced).
JAAD outcome rows from jaad/results, scale_7b/jaad7b/results, internvl/jaad_ivl/<m>/results.
Writes internvl/addons/cross_model.{md,json}."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); IV = os.path.dirname(HERE); P = os.path.dirname(IV)
J = lambda *a: json.load(open(os.path.join(P, *a))) if os.path.exists(os.path.join(P, *a)) else None
MOD = {"Qwen2.5-VL-3B": dict(at=("seeing_or_reasoning", "analysis_test.json"), a1="Q3B", a2=None, jd=("jaad", "results", "results_jaad.json")),
       "Qwen2.5-VL-7B": dict(at=("scale_7b", "val_rushabh", "study7b", "analysis_test.json"), a1=None, a2="Q7B", jd=("scale_7b", "jaad7b", "results", "results_jaad.json")),
       "InternVL3-2B": dict(at=("internvl", "study_2b", "analysis_test.json"), a1="I2", a2="2B", jd=("internvl", "jaad_ivl", "2b", "results", "results_jaad.json")),
       "InternVL3-8B": dict(at=("internvl", "study_8b", "analysis_test.json"), a1="I8", a2="8B", jd=("internvl", "jaad_ivl", "8b", "results", "results_jaad.json"))}
f_auc = lambda d: f"{d['auc']:.3f} [{d['ci_clip'][0]:.2f}, {d['ci_clip'][1]:.2f}]"
f_dif = lambda d: f"{d['diff']:+.3f} [{d['ci_clip'][0]:+.2f}, {d['ci_clip'][1]:+.2f}]"
f_ci = lambda v, ci: f"{v:+.3f} [{ci[0]:+.2f}, {ci[1]:+.2f}]"
ROWS = [("G (geometry)", lambda r, x: f_auc(r["slices"]["all"]["auc"]["G"])),
        ("R1 oracle cues (supervised)", lambda r, x: f_auc(r["slices"]["all"]["auc"]["R1_cues"])),
        ("R0 C1 (video + speed)", lambda r, x: f_auc(r["slices"]["all"]["auc"]["C1"])),
        ("R0 C2 (video)", lambda r, x: f_auc(r["slices"]["all"]["auc"]["C2"])),
        ("R2 oracle cues to VLM (speed on)", lambda r, x: f_auc(r["slices"]["all"]["auc"]["R2_sp1"])),
        ("R4 perceived cues to VLM (speed on)", lambda r, x: f_auc(r["slices"]["all"]["auc"]["R4_sp1"])),
        ("R3 perceived cues (supervised)", lambda r, x: f_auc(r["slices"]["all"]["auc"]["R3"])),
        ("P1 = R2 − R4 (speed on)", lambda r, x: f_dif(r["slices"]["all"]["diff"]["P1_R2_minus_R4_sp1"])),
        ("S1 = R1 − R3", lambda r, x: f_dif(r["slices"]["all"]["diff"]["S1_R1_minus_R3"])),
        ("Cue-use gap R1 − R2 (speed off)", lambda r, x: f_dif(r["slices"]["all"]["diff"]["oracle_to_VLM_gap_R1_minus_R2_sp0"])),
        ("Outcome row (PIE test)", lambda r, x: ", ".join(r["outcome"]["rows"])),
        ("Walking perception AUC", lambda r, x: f_auc(r["perception_best_view"]["walking"]["all"])),
        ("Walking yes-rate (prevalence 31%)", lambda r, x: f"{r['calibration']['walking']['yes_rate']:.0%}"),
        ("Signal perception AUC", lambda r, x: f_auc(r["perception_best_view"]["signal"]["all"])),
        ("Signal yes-rate (prevalence 75%)", lambda r, x: f"{r['calibration']['signal']['yes_rate']:.0%}"),
        ("Looking cue flip Δs, speed on (data direction −0.015)", lambda r, x: f"{r['cue_flip']['sp1']['looking']['delta']:+.3f}"),
        ("Walking swap gain (perceived→oracle walking)", lambda r, x: f"{r['swap_ablation_diagnostic']['perceived_but_oracle_walking']['auc'] - r['swap_ablation_diagnostic']['all_perceived']['auc']:+.3f}"),
        ("P1, smallest-pedestrian tercile", lambda r, x: f_dif(r["P1_by_apparent_scale"]["tercile0"])),
        ("P1, largest tercile", lambda r, x: f_dif(r["P1_by_apparent_scale"]["tercile2"])),
        ("A1: T1 − C0 (walking sentence)", lambda r, x: (f_ci(x["a1"]["primary"]["T1_minus_C0"]["diff"], x["a1"]["primary"]["T1_minus_C0"]["ci"]) + f", Holm p {x['a1']['primary']['T1_minus_C0']['p_holm']:.3f}") if x["a1"] else "not run"),
        ("A1: T1 − TS (label specificity)", lambda r, x: (f_ci(x["a1"]["primary"]["T1_minus_TS"]["diff"], x["a1"]["primary"]["T1_minus_TS"]["ci"]) + f", Holm p {x['a1']['primary']['T1_minus_TS']['p_holm']:.3f}") if x["a1"] else "not run"),
        ("A2: SCR-native (val-fit) AUC", lambda r, x: (lambda d: f"{d['auc']:.3f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}]")(x["a2"]["pie_test"]["auc"]["SCR_native"]) if x["a2"] else "—"),
        ("A2: SCR-native − R0 C2", lambda r, x: (lambda d: f_ci(d["diff"], d["ci"]))(x["a2"]["pie_test"]["diffs"]["SCR_native - R0_C2"]) if x["a2"] else "—"),
        ("A2: SCR-native − R3(a)", lambda r, x: (lambda d: f_ci(d["diff"], d["ci"]))(x["a2"]["pie_test"]["diffs"]["SCR_native - R3a"]) if x["a2"] else "—"),
        ("JAAD outcome row", lambda r, x: ", ".join(x["jd"]["outcome"]["rows"]) if x["jd"] else "pending"),
        ("JAAD P1(a)", lambda r, x: (lambda d: f_ci(d["est"], d["ci"]) + f", Holm p {d['p_holm']:.2f}")(x["jd"]["estimands"]["E1_P1_a"]) if x["jd"] else "pending"),
        ("JAAD S1(a)", lambda r, x: (lambda d: f_ci(d["est"], d["ci"]) + f", Holm p {d['p_holm']:.2f}")(x["jd"]["estimands"]["E3_S1_a"]) if x["jd"] else "pending")]
cols, OUT = [], {}
for name, s in MOD.items():
    r = J(*s["at"])
    if r is None:
        continue
    x = dict(a1=J("internvl", "addons", f"a1_result_{s['a1']}.json") if s["a1"] else None,
             a2=J("internvl", "addons", f"a2_result_{s['a2']}.json") if s["a2"] else None, jd=J(*s["jd"]))
    cols.append(name); OUT[name] = {k: f(r, x) for k, f in ROWS}
md = ["# Cross-model table, PIE test (694 tracks, 19 clips; AUC with clip-bootstrap 95% CI)", "",
      "| Row | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
md += ["| " + k + " | " + " | ".join(OUT[c][k] for c in cols) + " |" for k, _ in ROWS]
open(os.path.join(HERE, "cross_model.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
json.dump(OUT, open(os.path.join(HERE, "cross_model.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("\n".join(md))

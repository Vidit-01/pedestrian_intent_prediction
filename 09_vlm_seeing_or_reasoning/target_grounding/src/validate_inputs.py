"""Input validation (prereg section 2). Criteria were fixed in prereg_target_grounding.md before this ran.
Writes results/validation.json. No crossing score, no readout."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tgcommon import *

R, fails = {}, []
def check(name, ok, detail):
    R[name] = dict(ok=bool(ok), **detail)
    print(("PASS " if ok else "FAIL "), name, json.dumps(detail, default=str)[:300], flush=True)
    if not ok: fails.append(name)

M = json.load(open(os.path.join(PM, "manifest_PM.json")))
FZ = json.load(open(os.path.join(P, "probe", "frozen_probe.json")))
W = pm_windows(); CU = cues("test"); PMC = pm_cues(); STC = CU.set_index("track_id")
PMS = {r["ped"]: r for r in jl(os.path.join(PM, "samples_test_PM.jsonl"))}
peds = list(CU.track_id)

# V1 provenance
hw, hs = sha256(os.path.join(PM, "pm_windows_test.jsonl")), sha256(os.path.join(PM, "samples_test_PM.jsonl"))
check("V1_provenance", hw == M["windows_sha256"] and hs == M["samples_sha256"] and M["revision"] == FZ["revision"] == "66285546d2b821cf421d4f5eb2576359d3770cd3",
      dict(windows_sha_ok=hw == M["windows_sha256"], samples_sha_ok=hs == M["samples_sha256"], pm_revision=M["revision"], probe_revision=FZ["revision"]))
# V1 ids/labels
same = set(W) == set(peds) == set(PMC.index) and all(int(W[p]["label"]) == int(STC.loc[p, "label"]) == int(PMC.loc[p, "label"]) for p in peds)
check("V1_ids_labels", same, dict(n_windows=len(W), n_std=len(peds), n_pm_cues=len(PMC), clips=int(CU["clip"].nunique()), walkers_std=int(CU.walking.sum()),
      walkers_pm=int(PMC.loc[peds, "walking"].astype(int).sum())))
for sp in ("train", "val"):
    c = cues(sp); R[f"n_{sp}"] = dict(tracks=len(c), clips=int(c["clip"].nunique()), walking_pos=int(c.walking.sum()))
# V1w walking-label / window alignment
bad = dict(f0f1_vs_window=0, unchanged_mismatch=0, changed_flag_mismatch=0)
for p in peds:
    w, a, b = W[p], PMC.loc[p], STC.loc[p]
    if (int(a.f0), int(a.f1)) != (int(w["f0"]), int(w["f1"])): bad["f0f1_vs_window"] += 1
    if w["window_changed"] == 0 and (int(a.f0), int(a.f1), int(a.walking)) != (int(b.f0), int(b.f1), int(b.walking)): bad["unchanged_mismatch"] += 1
    if (w["window_changed"] == 1) != ((int(a.f0), int(a.f1)) != (int(b.f0), int(b.f1))): bad["changed_flag_mismatch"] += 1
chg = [p for p in peds if W[p]["window_changed"] == 1]
bad["changed_n"] = len(chg); bad["changed_walking_differs"] = int(sum(int(PMC.loc[p].walking) != int(STC.loc[p].walking) for p in chg))
bad["pm_walking_pos"] = int(PMC.loc[peds].walking.astype(int).sum())
check("V1w_walking_alignment", bad["f0f1_vs_window"] == bad["unchanged_mismatch"] == bad["changed_flag_mismatch"] == 0, bad)
# frames/boxes of PM samples equal the window file (the sample file drives extraction)
badf = sum(1 for p in peds if (list(PMS[p]["frames"]) if p in PMS else None) not in (None, list(W[p]["frames"])) ) if PMS else 0
R["pm_samples_present"] = len(PMS)

# features
std = {sp: dict(np.load(os.path.join(CACHE, f"pooled_{sp}.npz"))) for sp in ("train", "val", "test")}
pmc = dict(np.load(os.path.join(CACHE, "pooled_pm_cache.npz"))); pi = {p: i for i, p in enumerate(pmc["peds"])}
assert list(std["test"]["peds"]) == peds
fin = all(np.isfinite(a).all() for s in std.values() for a in (s["person"], s["scene"], s["q"])) and all(np.isfinite(pmc[k]).all() for k in ("person", "scene", "q"))
check("V1_coverage_finite", all(p in pi for p in chg) and all(a in pi for a in ANCHORS) and fin,
      dict(changed_covered=int(sum(p in pi for p in chg)), anchors_covered=int(sum(a in pi for a in ANCHORS)), finite=bool(fin)))

# V2 anchors / V3 not a copy, per feature stream and source
names = ["ENC"] + [f"VIS@{l}" for l in VL]
def rel(a, b): return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))
def cos(a, b): return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
ti = {p: i for i, p in enumerate(peds)}
streams = {}
for view in ("person", "scene"):
    for k, n in enumerate(names): streams[f"{view}:{n}"] = (view, k)
for k, l in enumerate(VL): streams[f"q:Q@{l}"] = ("q", k)
V2 = {}
for s, (view, k) in streams.items():
    ra, co = [], []
    for a in ANCHORS:
        x, y = pmc[view][pi[a], k], std["test"][view][ti[a], k]
        ra.append(rel(x, y)); co.append(cos(x, y))
    rc = [rel(pmc[view][pi[p], k], std["test"][view][ti[p], k]) for p in chg]
    V2[s] = dict(max_rel_l2=max(ra), min_cos=min(co), n_bit_identical=int(sum(r == 0 for r in ra)), pass_V2=bool(max(ra) <= 1e-2 and min(co) >= 0.9999),
                 changed_median_rel_l2=float(np.median(rc)), pass_V3=bool(np.median(rc) > 10 * max(max(ra), 1e-6)))
R["V2_V3"] = V2
elig = {}
for n in names: elig[n] = bool(V2[f"person:{n}"]["pass_V2"] and V2[f"scene:{n}"]["pass_V2"] and V2[f"person:{n}"]["pass_V3"] and V2[f"scene:{n}"]["pass_V3"])
welig = {f"Q@{l}": bool(V2[f"q:Q@{l}"]["pass_V2"] and V2[f"q:Q@{l}"]["pass_V3"]) for l in VL}
for n in names: welig[n] = bool(V2[f"person:{n}"]["pass_V2"] and V2[f"person:{n}"]["pass_V3"])
R["crossing_source_eligible"] = elig; R["walking_candidate_eligible"] = welig
for s, v in V2.items(): print(f"{s:14s} max_rel {v['max_rel_l2']:.4f} min_cos {v['min_cos']:.5f} ident {v['n_bit_identical']}/10 V2 {v['pass_V2']} V3 {v['pass_V3']}")
check("V2_any_crossing_source_and_walking_candidate", any(elig.values()) and any(welig.values()), dict(crossing=[k for k, v in elig.items() if v], walking=[k for k, v in welig.items() if v]))
R["whole_cache_V2_pass"] = all(v["pass_V2"] for v in V2.values())
R["hard_fail"] = fails
json.dump(R, open(os.path.join(RES, "validation.json"), "w"), indent=1, default=str)
print("HARD FAILS:", fails)

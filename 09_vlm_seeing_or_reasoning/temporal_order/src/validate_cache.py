"""Feature-level validation of the phase-matched cache (criteria V1-V4 of prereg_temporal_order.md section 2).
Does not read any prompt score, any SCR result, or any readout output.
  python temporal_order/src/validate_cache.py     -> results/validation.json"""
import json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

T0 = 1e-2   # V2 relative L2 tolerance
COS = 0.9999
V = {"criteria": dict(V2_rel_l2=T0, V2_cosine=COS, V3_ratio=10, V4_relpos_auc=[0.45, 0.55])}
fails = []


def check(name, ok, detail=None):
    V[name] = dict(ok=bool(ok), **(detail or {}))
    print(("PASS " if ok else "FAIL ") + name, json.dumps(detail or {})[:300], flush=True)
    if not ok:
        fails.append(name)


M = json.load(open(os.path.join(PM, "manifest_PM.json")))
W = pm_windows(); S1 = s1_samples("test"); CU = cues("test")
PMS = {r["ped"]: r for r in jl(os.path.join(PM, "samples_test_PM.jsonl"))}
anchors, peds = M["anchors"], list(CU.track_id)

# ---- V1a hashes + revision
h_w = sha256(os.path.join(PM, "pm_windows_test.jsonl")); h_s = sha256(os.path.join(PM, "samples_test_PM.jsonl"))
check("V1a_provenance", h_w == M["windows_sha256"] and h_s == M["samples_sha256"] and
      M["revision"] == "66285546d2b821cf421d4f5eb2576359d3770cd3" and M["model"] == "Qwen/Qwen2.5-VL-3B-Instruct",
      dict(windows_sha_ok=h_w == M["windows_sha256"], samples_sha_ok=h_s == M["samples_sha256"], revision=M["revision"]))

# ---- V1b ids and labels
ids_ok = set(W) == set(S1) == set(peds) and len(peds) == 694
lab_ok = all(int(W[p]["label"]) == int(S1[p]["label"]) == int(CU.set_index("track_id").loc[p, "label"]) for p in peds)
check("V1b_ids_labels", ids_ok and lab_ok, dict(n=len(peds), n_walkers=int((CU.walking.astype(int) == 1).sum()), n_clips=int(CU["clip"].nunique())))

# ---- V1c frames
bad, n_same, n_diff = [], 0, 0
for p in peds:
    w, s = W[p], S1[p]; f = w["frames"]
    ok = (len(f) == 16 and all(b > a for a, b in zip(f, f[1:])) and w["track_start"] <= f[0] and f[-1] <= w["track_end"] and w["video"] == s["video"])
    if w["window_changed"] == 0:
        n_same += 1
        ok = ok and f == s["frames"] and np.allclose(w["boxes"], s["boxes"])
    else:
        n_diff += 1
        ok = ok and f != s["frames"]
    if p in PMS:   # the file the GPU kernel actually read
        ok = ok and PMS[p]["frames"] == f and np.allclose(PMS[p]["boxes"], w["boxes"])
    if not ok:
        bad.append(p)
check("V1c_frames", not bad and n_same == 200 and n_diff == 494, dict(n_unchanged=n_same, n_changed=n_diff, n_bad=len(bad), bad=bad[:5]))

# ---- features
idx_s1 = person_index([os.path.join(P, "probe", "outputs", "test", "features")])
idx_pm = person_index([os.path.join(PM, "kaggle_pass", "features")])
changed = [p for p in peds if W[p]["window_changed"] == 1]
need = set(changed) | set(anchors)
check("V1d_coverage_part1", need <= set(idx_pm) and set(peds) <= set(idx_s1), dict(pm_missing=len(need - set(idx_pm)), s1_missing=len(set(peds) - set(idx_s1))))
Epm, Vpm = load_person(idx_pm, sorted(need))
fin = bool(np.isfinite(Epm).all() and np.isfinite(Vpm).all())
check("V1d_coverage", fin and Epm.shape[1:] == (8, 2048) and Vpm.shape[1:] == (8, 8, 2048) and need <= set(idx_pm),
      dict(n_pm=len(need), finite=fin))
order = {p: i for i, p in enumerate(sorted(need))}
Es1, Vs1 = load_person(idx_s1, sorted(need))


def rel(a, b):
    return np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)


def cosine(a, b):
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


# ---- V2 anchors
ai = [order[p] for p in anchors]
res, worst, wcos, exact = {}, 0.0, 1.0, {}
for name, A, B in [("ENC", Epm[ai], Es1[ai])] + [(f"VIS@{l}", Vpm[ai, k], Vs1[ai, k]) for k, l in enumerate(LAYERS)]:
    r, c = rel(A, B), cosine(A, B)
    res[name] = dict(max_rel_l2=float(r.max()), median_rel_l2=float(np.median(r)), min_cos=float(c.min()),
                     frac_bit_identical_vectors=float(np.mean([np.array_equal(A[i, g], B[i, g]) for i in range(len(ai)) for g in range(8)])),
                     frac_bit_identical_anchors=float(np.mean([np.array_equal(A[i], B[i]) for i in range(len(ai))])))
    worst, wcos = max(worst, float(r.max())), min(wcos, float(c.min()))
check("V2_anchor_reproducibility", worst <= T0 and wcos >= COS, dict(worst_rel_l2=worst, worst_cos=wcos, per_source=res))

# ---- V3 not a copy
ci = [order[p] for p in changed]
d_ch = rel(Epm[ci], Es1[ci])
amax = res["ENC"]["max_rel_l2"]
med = float(np.median(d_ch))
check("V3_not_a_copy", med >= 10 * max(amax, 1e-12), dict(median_rel_l2_changed=med, frac_changed_vectors_above_anchor_max=float((d_ch > amax).mean()), anchor_max_rel_l2_enc=amax))

# ---- V4 phase matching (descriptive)
relpos_s1 = np.array([(S1[p]["f1"] - S1[p]["track_start"]) / (S1[p]["track_end"] - S1[p]["track_start"] + 1) for p in peds])  # audit_geometry.rel_pos
relpos_pm = np.array([W[p]["relpos"] for p in peds]); y = np.array([int(W[p]["label"]) for p in peds])
same = [i for i, p in enumerate(peds) if W[p]["window_changed"] == 0]
a_s1, a_pm = roc_auc_score(y, relpos_s1), roc_auc_score(y, relpos_pm)
V["V4_phase_matching"] = dict(relpos_formula_check_max_abs_on_unchanged=float(np.abs(relpos_s1[same] - relpos_pm[same]).max()),
                              relpos_auc_standard=float(a_s1), relpos_auc_phase_matched=float(a_pm),
                              within_target_range=bool(0.45 <= a_pm <= 0.55), flagged_not_gating=True)
print("V4 (descriptive)", V["V4_phase_matching"], flush=True)

V["eligible"] = not fails
V["failed"] = fails
json.dump(V, open(os.path.join(RES, "validation.json"), "w"), indent=1)
print("ELIGIBLE" if V["eligible"] else f"NOT ELIGIBLE: {fails}")

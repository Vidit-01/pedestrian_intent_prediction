"""Stage 3a analysis (stage3a_prereg.md, frozen before the run). Futility rule only; no crossing label is read and no
crossing AUC is computed. Reads outputs/s3a/**/s3a_gpu*.jsonl; writes outputs/s3a/stage3a_result.json."""
import glob, hashlib, json, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
files = sorted(glob.glob(os.path.join(HERE, "outputs", "s3a", "**", "s3a_gpu*.jsonl"), recursive=True))
df = pd.DataFrame([json.loads(l) for f in files for l in open(f)])
idx = json.load(open(os.path.join(HERE, "data", "s3a_tracks_index.json")))
checks = dict(n_passes=int(len(df)), n_tracks=int(df.ped.nunique()), n_nan=int(df.nan.astype(bool).sum()),
              conds=df.cond.value_counts().to_dict(), files=[os.path.relpath(f, HERE) for f in files],
              tracks_match_index=sorted(df.ped.unique().tolist()) == sorted(idx["peds"]),
              one_gpu_per_track=bool((df.groupby("ped").gpu_uuid.nunique() == 1).all()),
              gpu_uuids=sorted(df.gpu_uuid.dropna().unique().tolist()))
assert checks["n_passes"] == 800 and checks["n_tracks"] == 100 and checks["n_nan"] == 0, checks
assert checks["tracks_match_index"] and checks["one_gpu_per_track"], checks

piv = df.pivot_table(index=["ped", "order"], columns="cond", values="s")
d_order = pd.DataFrame({"write": piv["PA-walk"] - piv["PA-stand"], "text": piv["PT-walk"] - piv["PT-stand"]})
d = d_order.groupby(level="ped").mean()                                    # mean over the two orders, per track
aw, at = d.write.abs(), d.text.abs()
med_w, med_t = float(aw.median()), float(at.median())
inert = (med_w < 0.05) and (med_w < 0.10 * med_t)
q = lambda s: dict(median=float(s.median()), q25=float(s.quantile(.25)), q75=float(s.quantile(.75)), min=float(s.min()), max=float(s.max()),
                   mean=float(s.mean()), frac_positive=float((s > 0).mean()))
walk = df.drop_duplicates("ped").set_index("ped").walking.loc[d.index]
pa = df[df.cond.str.startswith("PA")]
R = dict(checks=checks,
         rule=dict(threshold_abs=0.05, threshold_ratio=0.10, median_abs_write=med_w, median_abs_text=med_t,
                   ratio=med_w / med_t if med_t else None, cond_abs=med_w < 0.05, cond_ratio=med_w < 0.10 * med_t,
                   verdict="INERT: write inert at this site; use text or the cue route; Stage 3 = P0, PT-walk, PT-stand" if inert
                   else "NOT INERT: Stage 3 = P0, PT-walk, PT-stand, PA-walk, PA-stand, PR (prefix caching if it validates)"),
         descriptive=dict(delta_write=q(d.write), delta_text=q(d.text), abs_write=q(aw), abs_text=q(at),
                          by_true_walking={int(k): dict(write=q(d.write[walk == k]), text=q(d.text[walk == k])) for k in (0, 1)},
                          by_layer={int(L): q(d.write[df.drop_duplicates("ped").set_index("ped").layer.loc[d.index] == L]) for L in sorted(df.layer.unique())},
                          order_agreement=dict(write=float(np.corrcoef(d_order.write.xs("YN", level="order"), d_order.write.xs("NY", level="order"))[0, 1]),
                                               text=float(np.corrcoef(d_order.text.xs("YN", level="order"), d_order.text.xs("NY", level="order"))[0, 1])),
                          write_accuracy=dict(abs_err_median=float((pa.z_measured - pa.zstar).abs().median()),
                                              abs_err_max=float((pa.z_measured - pa.zstar).abs().max()),
                                              rel_err_median=float(((pa.z_measured - pa.zstar).abs() / (pa.zstar - pa.zbar).abs().clip(lower=1e-9)).median())),
                          delta_norm_per_token=q(pa.delta_norm), secs_per_pass=float(df.secs.mean())),
         script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest())
json.dump(R, open(os.path.join(HERE, "outputs", "s3a", "stage3a_result.json"), "w"), indent=1)
print(json.dumps(dict(rule=R["rule"], write=R["descriptive"]["delta_write"], text=R["descriptive"]["delta_text"],
                      checks={k: checks[k] for k in ("n_passes", "n_tracks", "n_nan", "gpu_uuids")}), indent=1))

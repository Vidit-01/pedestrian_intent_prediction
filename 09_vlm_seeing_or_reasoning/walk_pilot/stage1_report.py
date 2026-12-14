"""Stage 1 checks from the Kaggle outputs in outputs/s1/. Writes stage1_checks.json and merges features into
outputs/s1/feats_train.npz + scores_train.parquet. Uses no crossing or walking labels."""
import glob, json, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(HERE, "outputs", "s1")
LAYERS = [4, 10, 16, 22, 28, 34]
R = {}
ld = lambda p: json.load(open(p))
V1 = sum((ld(p) for p in sorted(glob.glob(os.path.join(O, "V1_gpu*.json")))), [])
V2 = sum((ld(p) for p in sorted(glob.glob(os.path.join(O, "V2_gpu*.json")))), [])
first10 = ld(os.path.join(HERE, "stage0_report.json"))["replay_val_tracks"]["first10_for_replay"]

# 0/1. replay vs cached frozen R0V scores; unhooked equality; replay noise
v1 = pd.DataFrame(V1)
v1["d_cache"] = (v1.s_unhooked - v1.cached).abs()
v1["d_hook"] = (v1.s_read - v1.s_unhooked).abs()
v1["d_zero"] = (v1.s_zero - v1.s_read).abs()
rp = v1[v1.ped.isin(first10)]
R["replay_10tracks"] = dict(n_jobs=len(rp), max_abs_ds=float(rp.d_cache.max()), pass_=bool(rp.d_cache.max() <= 1e-3))
R["replay_all20"] = dict(n_jobs=len(v1), max_abs_ds=float(v1.d_cache.max()))
R["check1_unhooked_equality"] = dict(max_abs_ds=float(v1.d_hook.max()), pass_=bool(v1.d_hook.max() <= 1e-3),
                                     read_vs_read2_s=float((v1.s_read - v1.s_read2).abs().max()),
                                     read_vs_read2_siteA_max=float(v1.read_vs_read2_A.max()))
R["check2_zero_write"] = dict(max_abs_ds=float(v1.d_zero.max()), max_final_state_diff=float(v1.zero_final_diff.max()),
                              layers_covered={str(L): int((v1.zero_layer == L).sum()) for L in LAYERS},
                              pass_=bool(v1.d_zero.max() == 0 and v1.zero_final_diff.max() == 0))
noise_max = float(v1.replay_noise_final.max())
R["replay_noise_final_state"] = dict(max=noise_max, mean=float(v1.replay_noise_final.mean()))

# 3/4. write accuracy and propagation
v2 = pd.DataFrame(V2)
v2["tol"] = 1e-2 * v2["std"] + 1e-2 * v2.zstar.abs()
v2["err"] = (v2.measured - v2.zstar).abs()
v2["acc_ok"] = v2.err <= v2.tol
v2["reach"] = v2.dfinal > noise_max
c3, c4, keep = {}, {}, []
for L in LAYERS:
    d = v2[v2.layer == L]
    c3[str(L)] = dict(n=len(d), n_pass=int(d.acc_ok.sum()), max_err=float(d.err.max()), max_err_over_tol=float((d.err / d.tol).max()),
                      std=float(d["std"].iloc[0]), pass_=bool(d.acc_ok.all()))
    per = {}
    for rep in (0, 1):
        dd = d[d.rep == rep]
        tr = dd.groupby("ped").reach.all()                  # a track passes if the write reaches the final state in both orders
        per[rep] = int(tr.sum())
    ok = all(per[r] >= 18 for r in (0, 1))
    c4[str(L)] = dict(tracks_reaching_rep0=per[0], tracks_reaching_rep1=per[1], of=int(d.ped.nunique()),
                      dfinal_median=float(d.dfinal.median()), dfinal_min=float(d.dfinal.min()), replay_noise_max=noise_max,
                      rep0_vs_rep1_max_abs_ds=float((d[d.rep == 0].set_index(["key"]).ds - d[d.rep == 1].set_index(["key"]).ds).abs().max()),
                      abs_ds_median=float(d.ds.abs().median()), abs_ds_max=float(d.ds.abs().max()),
                      delta_norm_median=float(d.delta_norm.median()), pass_=ok)
    if ok:
        keep.append(L)
R["check3_write_accuracy"] = c3
R["check4_propagation"] = c4
R["surviving_site_A_layers"] = keep

# 5/6/7. extraction, token counts, health, determinism, throughput
sc = pd.concat([pd.read_json(p, lines=True) for p in sorted(glob.glob(os.path.join(O, "scores_gpu*.jsonl")))])
feats = [np.load(p) for p in sorted(glob.glob(os.path.join(O, "feats_gpu*.npz")))]
keys = np.concatenate([f["keys"] for f in feats])
merged = {f"{s}{L}": np.concatenate([f[f"{s}{L}"] for f in feats]) for s in "AB" for L in LAYERS}
assert len(keys) == len(set(keys)) == len(sc), (len(keys), len(sc))
np.savez(os.path.join(O, "feats_train.npz"), keys=keys, **merged)
sc.to_parquet(os.path.join(O, "scores_train.parquet"))
jobs = [json.loads(l) for l in open(os.path.join(HERE, "jobs", "jobs_R0C2_train.jsonl"))]
R["extraction"] = dict(n_passes=len(sc), expected=len(jobs), missing=len({j["key"] for j in jobs} - set(keys)),
                       n_nan_final=int(sc.nan.sum()), n_retry_fp32_vision=int(sc.retry_fp32_vision.sum()),
                       nonfinite_feature_values=int(sum((~np.isfinite(v)).sum() for v in merged.values())),
                       feature_shape=list(merged["A4"].shape))
per_track = sc.drop_duplicates("ped")
R["check6_token_counts"] = {f"tercile{t}": dict(n=int((per_track.tercile == t).sum()),
                                                **{q: float(per_track[per_track.tercile == t].n_mask_tok.quantile(p))
                                                   for q, p in (("min", 0), ("p10", .1), ("median", .5), ("p90", .9), ("max", 1))})
                            for t in range(3)}
R["check6_token_counts"]["empty_group_any_track"] = int(sum(min(m) == 0 for m in per_track.mask_per_group))
R["check6_token_counts"]["video_tokens_per_pass"] = 2688
dets = [ld(p) for p in sorted(glob.glob(os.path.join(O, "determinism_gpu*.json")))]
R["check7_determinism"] = dict(max_abs_ds=max(d["max_abs_ds"] for d in dets), max_abs_dA=max(d["max_abs_dA"] for d in dets),
                               max_abs_dB=max(d["max_abs_dB"] for d in dets))
R["check7_nan"] = dict(extraction_final=int(sc.nan.sum()), val_checks=int(v1.nan.sum()) + int(v2.nan.sum()))
spp_read, spp_write = float(sc.secs.mean()), float(v2.secs.mean())
n3 = 8 * 843 * 2
R["throughput"] = dict(secs_per_read_pass=spp_read, secs_per_write_pass=spp_write, gpus=2,
                       stage3_distinct_passes=n3,
                       stage3_projected_session_hours=n3 * max(spp_read, spp_write) / 2 / 3600,
                       note="forward time only; frame decoding and processor time add on top (see wall clock in run_log)")
tpl = [ld(p) for p in sorted(glob.glob(os.path.join(O, "template_check_gpu*.json")))][0]
R["template"] = dict(video_pos=[tpl["video_pos_min"], tpl["video_pos_max"]], n_video_tok=tpl["n_video_tok"],
                     question_first_tok=tpl["question_first_tok"], n_tok=tpl["n_tok"], grid=tpl["grid"],
                     video_before_question=bool(tpl["question_first_tok"] and tpl["question_first_tok"] > tpl["video_pos_max"]),
                     text_after_video=tpl["text_after_video"])
json.dump(R, open(os.path.join(HERE, "stage1_checks.json"), "w"), indent=1)
print(json.dumps(R, indent=1))

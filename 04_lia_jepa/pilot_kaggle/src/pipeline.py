"""Orchestration of the LIA-JEPA pilot (pilot.md). Each function is one notebook step."""
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import pie_data as P
from common import file_sha256, save_json

HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------------------------------ config
def make_config(out, smoke=False):
    cfg = {
        "pilot": "LIA-JEPA minimum pilot (pilot.md)",
        "smoke_test": bool(smoke),
        "dataset": "PIE official splits (train set01/02/04, val set05/06, test set03), split by pedestrian",
        "backbone": "V-JEPA 2.1 ViT-L/16 (vjepa2_1_vitl_dist_vitG_384.pt, ema_encoder), frozen, fp16",
        "backbone_url": "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt",
        "fp16_cos_thr": 0.999, "n_cos_clips": 50,
        "seeds": [0] if smoke else [0, 1, 2],
        "seg_len": 16, "stride": 8, "Tp": 2, "H": 4, "K": 4,
        "crop_margin": 2.0, "crop_size": 224, "pool_grid": [2, 4],
        "stab_fail_max": 0.15,
        "obs_len": 16, "tte": [30, 60], "overlap": 0.6, "min_track": 76,
        "stage1": {"d": 384, "post_layers": 2, "pred_layers": 4, "lr": 3e-4, "wd": 0.05, "batch": 256, "epochs": 6 if smoke else 20,
                   "plan_dropout": 0.25, "lambda_div": 0.25, "wta_eps0": 0.1, "wta_anneal_frac": 0.3, "ema0": 0.996, "h_decay": 0.85},
        "variants": ["full", "add", "K1", "noego"],
        "gps": {"n_clips": 30, "clip_len": 450, "max_lag": 30, "lag_thr": 3, "iqr_thr": 6, "min_peak_corr": 0.5},
        "n_boot": 200 if smoke else 2000, "probe_max_train": 20000,
        "g3_label_frac": 0.01, "g2_low_frac": 0.10, "n_label_subsets": 3, "knn_k": 20, "knn_tau": 0.07,
        "lin_Cs": [0.001, 0.01, 0.1], "kappa_steps": 300, "kappa_eval_every": 25,
        "moving_speed": 1.0, "yield_decel": 3.0, "g5_decels": [0, 1, 2, 3], "g5_null_perms": 10 if smoke else 200,
        "active_usage": 0.05, "decel_thr": -0.5,
        "thresholds": {
            "G1": {"from_h": 2, "min_rel_reduction": 0.05, "probe_auc_gain": 0.03, "probe_h": "H"},
            "G2": {"noninferiority_margin": 0.01, "low_label_gain": 0.03},
            "G3": {"best_mode_auc": 0.65, "logistic_auc": 0.70, "ci_lo": 0.60, "beat_knn_by": 0.02},
            "G4": {"cf_share": 0.65},
            "G5": {"null_quantile": 0.95, "min_seeds_with_sig_pair": 1 if smoke else 2},
        },
    }
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, "pilot_config.json")
    save_json(cfg, p)
    h = file_sha256(p)
    with open(os.path.join(out, "pilot_config.sha256"), "w") as f:
        f.write(h + "\n")
    return cfg, h


# ------------------------------------------------------------------------------------------ data
def prepare_data(root, videos, out, cfg, workers=4, log=print, split_override=None):
    t0 = time.time()
    frames, peds, gps, nfr = P.parse_all(root, videos, workers)
    if split_override is not None:  # local pipeline test only (single video)
        peds["split"] = peds["pid"].map(split_override)
    log(f"[data] parsed {len(videos)} videos: {len(frames)} pedestrian boxes, {len(peds)} pedestrians ({time.time()-t0:.0f}s)")
    segs, seg_boxes = P.build_segments(frames, peds, cfg["seg_len"], cfg["stride"], cfg["crop_margin"])
    log(f"[data] {len(segs)} segments " + str(segs.groupby("split").size().to_dict()))
    win = P.build_windows(frames, peds, segs, cfg["obs_len"], tuple(cfg["tte"]), cfg["overlap"], cfg["min_track"], cfg["Tp"])
    pm = P.build_phase_matched(frames, peds, segs, win, "test", cfg["obs_len"], cfg["Tp"])
    log(f"[data] WACV windows: " + str(win.groupby(["split", "label"]).size().to_dict()) + f"; phase-matched test: {pm.groupby('label').size().to_dict()}")
    allw = pd.concat([win, pm], ignore_index=True)
    obs, fut = window_boxes(frames, allw)
    segs.to_parquet(os.path.join(out, "segments.parquet"))
    allw.assign(past_segs=allw["past_segs"].map(lambda x: list(map(int, x)))).to_parquet(os.path.join(out, "eval_windows.parquet"))
    np.save(os.path.join(out, "seg_boxes_raw.npy"), seg_boxes)
    with open(os.path.join(out, "data.pkl"), "wb") as f:
        pickle.dump(dict(peds=peds, gps=gps, nfr=nfr, win_obs=obs, win_fut=fut), f)
    return frames, peds, gps, nfr, segs, seg_boxes, win, pm, obs, fut


def window_boxes(frames, w, n_obs=16, n_fut=30):
    """Raw observed boxes (16) and next 30 boxes (padded with the last box past the track end) per window."""
    by = {pid: (g["frame"].values, g[["x1", "y1", "x2", "y2"]].values.astype(np.float32)) for pid, g in frames.groupby("pid")}
    O = np.zeros((len(w), n_obs, 4), np.float32)
    Fu = np.zeros((len(w), n_fut, 4), np.float32)
    for i, (pid, e) in enumerate(zip(w["pid"].values, w["obs_end"].values)):
        f, b = by[pid]
        k = np.searchsorted(f, e)
        O[i] = b[max(0, k - n_obs + 1) : k + 1][-n_obs:] if k + 1 >= n_obs else np.r_[np.repeat(b[:1], n_obs - k - 1, 0), b[: k + 1]]
        fu = b[k + 1 : k + 1 + n_fut]
        if len(fu) < n_fut:
            fu = np.r_[fu, np.repeat(b[min(k + len(fu), len(b) - 1)][None], n_fut - len(fu), 0)]
        Fu[i] = fu
    return O, Fu


def select_gps_clips(gps, nfr, segs, n=30, L=450, step=150):
    """30 clips (one per video, most speed variation) for the GPS-vs-video lag check."""
    cands = []
    for (s, v), g in gps.items():
        if (s, v) not in nfr:
            continue
        best = None
        for a in range(0, max(1, len(g) - L), step):
            x = g[a : a + L] * 3.6
            if x.mean() < 5:
                continue
            sd = x.std()
            if best is None or sd > best[0]:
                best = (sd, a)
        if best:
            cands.append((best[0], s, v, best[1]))
    cands.sort(reverse=True)
    return [dict(wid=i, set=s, video=v, f0=int(a), f1=int(a + L - 1)) for i, (_, s, v, a) in enumerate(cands[:n])]


def build_jobs(root, videos, frames, segs, seg_boxes, nfr, gps_clips, out):
    jobs = []
    fb_all = {}
    for (s, v), g in frames.groupby(["set", "video"]):
        fb = {}
        for f, x1, y1, x2, y2 in zip(g["frame"].values, g["x1"].values, g["y1"].values, g["x2"].values, g["y2"].values):
            fb.setdefault(int(f), []).append((x1, y1, x2, y2))
        fb_all[(s, v)] = fb
    for s, v in videos:
        sg = segs[(segs["set"] == s) & (segs["video"] == v)]
        jobs.append(dict(key=f"{s}/{v}", path=P.video_path(root, s, v), nframes=int(nfr[(s, v)]),
                         segs=[(int(i), int(f0), seg_boxes[i], float(sd)) for i, f0, sd in zip(sg["seg_id"].values, sg["start"].values, sg["crop_side"].values)],
                         frame_boxes=fb_all.get((s, v), {}),
                         gps_windows=[(c["wid"], c["f0"], c["f1"]) for c in gps_clips if c["set"] == s and c["video"] == v],
                         vehicle_boxes={f: b for f, b in nfr["vehicle_boxes"].get((s, v), {}).items()
                                        if any(c["set"] == s and c["video"] == v and c["f0"] <= f <= c["f1"] for c in gps_clips)}))
    p = os.path.join(out, "extract_jobs.pkl")
    with open(p, "wb") as f:
        pickle.dump(dict(jobs=jobs, n_segments=len(segs)), f)
    return p, jobs, fb_all


def stab_precheck(root, segs, fb_all, cfg, n_videos=10, n_pos=5, workers=4, seed=0):
    from extract import precheck_stabilisation

    rng = np.random.default_rng(seed)
    vids = segs[["set", "video"]].drop_duplicates().values.tolist()
    vids = [vids[i] for i in rng.choice(len(vids), min(n_videos, len(vids)), replace=False)]
    items = []
    for s, v in vids:
        st = segs[(segs["set"] == s) & (segs["video"] == v)]["start"].values
        items.append((P.video_path(root, s, v), sorted(rng.choice(st, min(n_pos, len(st)), replace=False).tolist()), fb_all[(s, v)]))
    pairs, fail, rate = precheck_stabilisation(items, workers)
    return dict(pairs=pairs, fail=fail, rate=rate, stabilise=bool(rate <= cfg["stab_fail_max"]), videos=[f"{s}/{v}" for s, v in vids])


def run_extract(jobs_path, out, repo, ckpt, stabilise, workers=4, dummy=False, gpu_batch=16):
    cmd = [sys.executable, "-u", os.path.join(HERE, "extract.py"), "--jobs", jobs_path, "--out", out, "--repo", repo, "--ckpt", ckpt,
           "--workers", str(workers), "--stabilise", str(int(stabilise)), "--dummy", str(int(dummy)), "--gpu_batch", str(gpu_batch)]
    return _stream(cmd, os.path.join(out, "extract.log"))


def _stream(cmd, logpath):
    with open(logpath, "w") as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=HERE)
        for line in p.stdout:
            print(line, end="", flush=True)
            lf.write(line)
        p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[2]} failed with code {p.returncode}; see {logpath}")


# ------------------------------------------------------------------------------------------ GPS
def gps_validation(out, gps, gps_clips, cfg):
    with open(os.path.join(out, "gps_proxies.pkl"), "rb") as f:
        prox = pickle.load(f)
    G = cfg["gps"]
    rows = []
    for c in gps_clips:
        key = f"{c['set']}/{c['video']}|{c['wid']}"
        d = prox.get(key, {})
        fr = np.arange(c["f0"] + 1, c["f1"] + 1)
        p = np.array([d.get(int(f), np.nan) for f in fr], dtype=float)
        ok = np.isfinite(p)
        if ok.mean() < 0.5:
            rows.append(dict(clip=key, valid_frac=float(ok.mean()), lag=np.nan, peak_corr=np.nan, measurable=False))
            continue
        p = np.interp(np.arange(len(p)), np.where(ok)[0], p[ok])
        p = np.convolve(p, np.ones(5) / 5, mode="same")
        g = gps[(c["set"], c["video"])]
        best = (-2, 0)
        for L in range(-G["max_lag"], G["max_lag"] + 1):
            idx = np.clip(fr + L, 0, len(g) - 1)
            r = np.corrcoef(p, g[idx])[0, 1]
            if np.isfinite(r) and r > best[0]:
                best = (r, L)
        meas = best[0] >= G["min_peak_corr"] and abs(best[1]) < G["max_lag"]
        rows.append(dict(clip=key, valid_frac=float(ok.mean()), lag=best[1], peak_corr=best[0], measurable=bool(meas)))
    df = pd.DataFrame(rows)
    m = df[df["measurable"]]
    measurable = len(m) >= max(1, len(df) // 2)
    med = float(np.median(m["lag"])) if len(m) else float("nan")
    iqr = float(np.subtract(*np.percentile(m["lag"], [75, 25]))) if len(m) else float("nan")
    consistent = len(m) > 0 and abs(med) > G["lag_thr"] and (np.sign(m["lag"]) == np.sign(med)).mean() >= 2 / 3 and (m["lag"].abs() > G["lag_thr"]).mean() >= 2 / 3
    shift = int(round(med)) if (measurable and consistent) else 0
    directional_only = (not measurable) or (np.isfinite(iqr) and iqr > G["iqr_thr"])
    res = dict(n_clips=len(df), n_measurable=int(len(m)), measurable=bool(measurable), median_lag=med, iqr=iqr, shift_applied=shift,
               g4_directional_only=bool(directional_only))
    md = ["# GPS timing validation", "",
          "Method: road-plane homography speed cross-correlation. For each clip, Shi-Tomasi points on the road surface "
          "(below the horizon and above the bonnet, half resolution, pedestrian and vehicle boxes masked) are tracked with pyramidal LK between consecutive frames; a RANSAC "
          "homography is fitted and the mean displacement of a fixed grid of road points is the visual ego-speed proxy. "
          "The proxy is cross-correlated with PIE GPS speed over lags of ±%d frames (positive lag = GPS lags the video)." % G["max_lag"], "",
          f"- clips: {len(df)} (one per video, highest speed variation, {G['clip_len']} frames each)",
          f"- measurable clips (peak r ≥ {G['min_peak_corr']}, peak not at the boundary): {len(m)}",
          f"- median lag: {med:.1f} frames; IQR: {iqr:.1f} frames",
          f"- decision: global GPS shift applied = **{shift} frames** "
          f"({'lag consistently beyond ±%d frames' % G['lag_thr'] if shift else 'no consistent lag beyond ±%d frames, or not measurable' % G['lag_thr']})",
          f"- G4 directional only: **{directional_only}** " + ("(lag not measurable)" if not measurable else ("(IQR > %d frames)" % G["iqr_thr"] if directional_only else "")),
          "", df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False)]
    with open(os.path.join(out, "gps_validation.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    return res, df


# ------------------------------------------------------------------------------------------ Stage-1 inputs
def build_side(out, segs, gps, cfg, lag, log=print):
    sb = np.load(os.path.join(out, "seg_boxes_stab.npy"))
    done = np.load(os.path.join(out, "seg_done.npy"))
    boxfeat = P.box_features(sb)
    ego = P.ego_tables(gps, lag)
    plan, past_ego, v0, dec = P.logged_plans(segs, ego, cfg["H"], cfg["stride"])
    plan_norm = P.norm_plan(plan)
    arrays = dict(boxfeat=boxfeat, plan_norm=plan_norm, plan=plan, past_ego=past_ego, v0=v0, dec_past=dec)
    seq = {}
    for split in ("train", "val", "test"):
        pres, past, fut = P.sequence_index(segs[segs["split"] == split], cfg["Tp"], cfg["H"])
        ok = done[past].all(1) & done[fut].all(1) if len(pres) else np.zeros(0, bool)
        seq[split] = (pres[ok], past[ok], fut[ok])
        arrays[f"{split}_pres"], arrays[f"{split}_past"], arrays[f"{split}_fut"] = seq[split]
        log(f"[side] {split}: {ok.sum()} segment sequences (Tp={cfg['Tp']}, H={cfg['H']})")
    np.savez(os.path.join(out, "side.npz"), **arrays)
    return arrays, seq


def run_stage1(out, cfg, n_gpu, log=print):
    jobs = [f"{v}:{s}" for s in cfg["seeds"] for v in cfg["variants"]]
    jobs = [j for j in jobs if not os.path.exists(os.path.join(out, "stage1_{}_seed{}.pt".format(*j.split(":"))))]
    if not jobs:
        return
    n = max(1, n_gpu)
    per = [jobs[i::n] for i in range(n)]
    procs = []
    for g, js in enumerate(per):
        if not js:
            continue
        cmd = [sys.executable, "-u", os.path.join(HERE, "lia.py"), "--cfg", os.path.join(out, "pilot_config.json"),
               "--feats", os.path.join(out, "feats_vjepa21L.npy"), "--side", os.path.join(out, "side.npz"), "--out", out,
               "--jobs", ",".join(js), "--gpu", str(g)]
        lf = open(os.path.join(out, f"stage1_gpu{g}.log"), "w")
        procs.append((subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=HERE), lf, g))
    t0 = time.time()
    while any(p.poll() is None for p, _, _ in procs):
        time.sleep(30)
        if time.time() - t0 > 0:
            for _, _, g in procs:
                tail = open(os.path.join(out, f"stage1_gpu{g}.log")).read().strip().splitlines()[-1:]
                if tail:
                    log(f"[stage1 gpu{g} {(time.time()-t0)/60:.1f}m] {tail[0]}")
    for p, lf, g in procs:
        lf.close()
        if p.returncode != 0:
            raise RuntimeError("stage-1 training failed:\n" + open(os.path.join(out, f"stage1_gpu{g}.log")).read()[-4000:])
    for _, _, g in procs:
        print(open(os.path.join(out, f"stage1_gpu{g}.log")).read())


def stage1_summary(out, cfg):
    """Per variant/seed training diagnostics, incl. target std (collapse check) and dead modes."""
    import torch

    rows = []
    for v in cfg["variants"]:
        for sd in cfg["seeds"]:
            h = torch.load(os.path.join(out, f"stage1_{v}_seed{sd}.pt"), map_location="cpu", weights_only=True)["hist"]
            rows.append(dict(variant=v, seed=sd, epochs=len(h), val_pred_null=h[-1]["val_pred_null"], val_pred_logged=h[-1]["val_pred_logged"],
                             val_copy_last=h[-1]["val_copy"], ratio_null_vs_copy=h[-1]["val_pred_null"] / h[-1]["val_copy"],
                             tgt_std_first=h[0]["tgt_std"], tgt_std_last=h[-1]["tgt_std"], usage_min_last=h[-1]["usage_min"]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "stage1_summary.csv"), index=False)
    return df


# ------------------------------------------------------------------------------------------ gates
def build_ctx(out, cfg, segs, seg_boxes, win, pm, obs, fut, arrays, seq, dev="cuda:0", log=print):
    import torch

    from gates import Ctx
    from lia import load_model

    feats_np = np.load(os.path.join(out, "feats_vjepa21L.npy"), mmap_mode="r")
    done = np.load(os.path.join(out, "seg_done.npy"))
    allw = pd.concat([win, pm], ignore_index=True)
    ok = np.array([done[list(p)].all() for p in allw["past_segs"]])
    if (~ok).any():
        log(f"[ctx] dropping {(~ok).sum()} windows whose segments were not encoded")
    allw = allw[ok]
    models = {}
    for v in cfg["variants"]:
        for s in cfg["seeds"]:
            models[(v, s)] = load_model(os.path.join(out, f"stage1_{v}_seed{s}.pt"), dev)
    T = lambda x: torch.as_tensor(x, device=dev)
    return Ctx(cfg=cfg, dev=dev, segs=segs, seg_boxes_raw=seg_boxes, feats_np=feats_np,
               feats=torch.from_numpy(np.ascontiguousarray(feats_np)).to(dev), box=T(arrays["boxfeat"]), plan_norm=T(arrays["plan_norm"]),
               boxfeat=arrays["boxfeat"], past_ego=arrays["past_ego"], v0=arrays["v0"], dec_past=arrays["dec_past"], seq=seq,
               win=allw[allw["kind"] == "standard"], win_pm=allw[allw["kind"] == "phase_matched"], win_obs_boxes=obs, win_fut_boxes=fut, models=models)


def run_gates(ctx, out, log=print):
    import gates as Gm

    G = {}
    t = time.time()
    g1, g1p, G["G1"] = Gm.gate_g1(ctx)
    g1.to_csv(os.path.join(out, "g1_worldmodel.csv"), index=False); g1p.to_csv(os.path.join(out, "g1_probes.csv"), index=False)
    log(f"[G1] {'PASS' if G['G1']['pass_'] else 'FAIL'} ({time.time()-t:.0f}s) ratios={G['G1']['ratios']} probe={G['G1']['probe']}")
    t = time.time()
    g3, g3u, g3k, G["G3"] = Gm.gate_g3(ctx)
    g3.to_csv(os.path.join(out, "g3_emergent.csv"), index=False); g3u.to_csv(os.path.join(out, "g3_mode_usage.csv"), index=False)
    g3k.to_csv(os.path.join(out, "g3_knn_control.csv"), index=False)
    log(f"[G3] {G['G3']['status']} ({time.time()-t:.0f}s) " + str({k: v for k, v in G['G3'].items() if k not in ('pass_',)}))
    t = time.time()
    g2, G["G2"] = Gm.gate_g2(ctx, log)
    g2.to_csv(os.path.join(out, "g2_readouts.csv"), index=False)
    log(f"[G2] {'PASS' if G['G2']['pass_'] else 'FAIL'} ({time.time()-t:.0f}s) {G['G2']}")
    t = time.time()
    ego, cf, pr, gain, G["G4"] = Gm.gate_g4(ctx)
    ego.to_csv(os.path.join(out, "g4_ego_channel.csv"), index=False); cf.to_csv(os.path.join(out, "g4_counterfactual.csv"), index=False)
    pr.to_csv(os.path.join(out, "g4_posterior_probe.csv"), index=False); gain.to_csv(os.path.join(out, "g4_plan_gain.csv"), index=False)
    log(f"[G4] {'PASS' if G['G4']['pass_'] else 'FAIL'} ({time.time()-t:.0f}s) {G['G4']}")
    t = time.time()
    curves, het, G["G5"] = Gm.gate_g5(ctx, log)
    curves.to_csv(os.path.join(out, "g5_response_curves.csv"), index=False); het.to_csv(os.path.join(out, "g5_heterogeneity.csv"), index=False)
    log(f"[G5] {'PASS' if G['G5']['pass_'] else 'FAIL'} ({time.time()-t:.0f}s) {G['G5']}")
    save_json({k: v for k, v in G.items()}, os.path.join(out, "gates_summary.json"))
    return G


# ------------------------------------------------------------------------------------------ memo
def write_memo(out, cfg, cfg_hash, G, decision, lines, extract_sum, gps_res, stab_res, deviations, extra):
    def pf(x):
        return "PASS" if x else "FAIL"

    g1, g2, g3, g4, g5 = (G[k] for k in ("G1", "G2", "G3", "G4", "G5"))
    md = [
        "# decision_pilot.md: Is LIA-JEPA worth pursuing?", "",
        f"*Auto-generated by the pilot notebook. Config hash (sha256 of pilot_config.json, fixed before Stage 1): `{cfg_hash}`*",
        "" if not cfg["smoke_test"] else "\n> **SMOKE TEST RUN**: reduced data/epochs/seeds. These numbers are NOT pilot results.\n",
        f"## Decision: **{decision}**", "",
    ] + [f"- {l}" for l in lines] + [
        "", "## Gates", "",
        "| Gate | Result | Key numbers |", "|---|---|---|",
        f"| G1 world model learns something | {pf(g1['pass_'])} | error ratio vs copy-last per h (null plan): "
        + ", ".join(f"h{h}={r:.3f}" for h, r in g1["ratios"].items())
        + f"; future-walking probe AUROC predicted {g1['probe']['walk_auc_pred']:.3f} vs present {g1['probe']['walk_auc_present']:.3f} "
          f"(Δ={g1['probe']['diff']:+.3f}, CI [{g1['probe']['ci_lo']:+.3f}, {g1['probe']['ci_hi']:+.3f}]) |",
        f"| G2 imagination helps intent | {pf(g2['pass_'])} | " + "; ".join(f"{k}: non-inf@100%={v['noninferior_100']}, +0.03@10%={v['gain_10']}, >K1={v['beats_K1']}, ≤R-MTP both={v['le_mtp_both']}" for k, v in g2["per_candidate"].items()) + " (see g2_readouts.csv) |",
        f"| G3 intent emerges | {g3['status'].upper()} | best-mode π AUROC {g3['auc_best_mode']:.3f} CI [{g3['ci_best'][0]:.3f}, {g3['ci_best'][1]:.3f}]; "
        f"1%-logistic(π) {g3['auc_logistic_1pct']:.3f} CI [{g3['ci_map'][0]:.3f}, {g3['ci_map'][1]:.3f}]; kNN control {g3['auc_knn']:.3f}; "
        f"Δ(ii−kNN) {g3['diff_map_minus_knn']:+.3f} CI [{g3['ci_diff'][0]:+.3f}, {g3['ci_diff'][1]:+.3f}]; dead modes: {g3['dead_modes']} |",
        f"| G4 ego channel behaves | {pf(g4['pass_'])} | uses plan (logged < shuffled and < M-noego): {g4['uses_plan']}; counterfactual share p(yield)>p(maintain) "
        f"{g4['cf_share']:.3f} CI [{g4['cf_share_ci'][0]:.3f}, {g4['cf_share_ci'][1]:.3f}]; posterior→ego-decel probe AUROC M-full {g4['posterior_probe_full']:.3f} vs M-noego {g4['posterior_probe_noego']:.3f}; "
        f"G_a={g4['Ga']:.4f} CI [{g4['Ga_ci'][0]:.4f}, {g4['Ga_ci'][1]:.4f}] |",
        f"| G5 response types | {pf(g5['pass_'])} | M-full slope SD {g5['full']['sd_obs_mean']:.4f} vs null 95th pct {g5['full']['null_p95']:.4f}; seeds with a significant type pair: {g5['full']['pairs_seeds']}; "
        f"M-add slope SD {g5['add']['sd_obs_mean']:.4f} (null95 {g5['add']['null_p95']:.4f}, pass={g5['add']['pass_']}) |",
        "", "## Pipeline facts", "",
        f"- Segments: {extra['n_segments']} (encoded {extract_sum['n_encoded']}); feature cache {extract_sum['minutes']:.1f} min; fp16 cosine check: {extract_sum['cos_check']}; encoder ran in {'fp16' if extract_sum['fp16'] else 'fp32'}",
        f"- Stabilisation: pre-check failure rate {stab_res['rate']:.3f} on {stab_res['pairs']} frame pairs -> stabilised={stab_res['stabilise']}; full-pass failure rate {extract_sum['stab_fail_rate']:.3f} over {extract_sum['stab_pairs']} pairs",
        f"- GPS timing: {gps_res['n_measurable']}/{gps_res['n_clips']} clips measurable, median lag {gps_res['median_lag']}, IQR {gps_res['iqr']}, shift applied {gps_res['shift_applied']} frames, G4 directional only = {gps_res['g4_directional_only']}",
        f"- Evaluation windows: {extra['win_counts']}; windows with a padded past segment: {extra['n_pad']}",
        f"- Matched readout parameters: {g2['param_counts']}",
        f"- Stage 1 (val, last epoch; `stage1_summary.csv`): " + "; ".join(f"{r.variant} s{r.seed}: pred/copy {r.ratio_null_vs_copy:.3f}, target std {r.tgt_std_first:.4f}→{r.tgt_std_last:.4f}, min mode usage {r.usage_min_last:.3f}" for r in extra["stage1"].itertuples()),
        "", "## Known pilot limitations", "",
        "- PIE only, with no context clip. Scene-dependent intent (signals, crosswalks) is under-represented.",
        "- The counterfactual check on real data is directional only: there's no ground truth, and logged ego behaviour is confounded. Simulation comes in the full study.",
        "- G2 uses the standard WACV windows, which carry the track-end confound. Phase-matched results are reported as secondary. The leakage-controlled evaluation (B2) waits for the full study.",
        "- With 3 seeds and PIE's size, CIs are wide. Treat borderline passes as \"investigate\", not \"go\".",
        "", "Deviations from the plan are listed in `deviations.md`.",
    ]
    with open(os.path.join(out, "decision_pilot.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out, "deviations.md"), "w", encoding="utf-8") as f:
        f.write("# deviations.md\n\nDeviations from, and operational interpretations of, pilot.md. Thresholds were fixed in "
                f"`pilot_config.json` (sha256 `{cfg_hash}`) before Stage 1.\n\n" + "\n".join(f"{i+1}. {d}" for i, d in enumerate(deviations)) + "\n")


STATIC_DEVIATIONS = [
    "**Crops and stabilisation run on Kaggle CPUs inside this notebook**, not locally on the RTX 3050. Same algorithm; it removes a manual hand-off.",
    "**Crops are streamed straight into V-JEPA and never written to disk.** ~90k segments × 16 × 224² RGB would be ~200 GB, beyond Kaggle's disk.",
    "**V-JEPA 2.1 loading:** the official torch.hub entry in facebookresearch/vjepa2 hard-codes a localhost URL. The ViT-L encoder is built from the repo's `app.vjepa_2_1` module and loaded from the official checkpoint URL (`ema_encoder` weights, strict). The model was trained at 384² and is run at the pilot's 224² via its RoPE interpolation.",
    "**Token pooling:** '8 pooled tokens (2×4 grid over the temporal mean)' is read as a 2 (rows) × 4 (columns) adaptive average pool of the 14×14 patch grid, after averaging V-JEPA's 8 temporal token slices.",
    "**Crop scale:** square crop with side = 2.0 × the track's median box height (the '2×' margin, minimum 32 px), centred on the mean stabilised box centre of the segment, then resized to 224². Homographies are estimated at 1/3 resolution with pedestrian boxes masked (expanded by 10%).",
    "**Stabilisation reference:** each segment is warped into the coordinates of its last (present) frame by chaining frame-to-frame homographies. A failed frame pair falls back to identity (scale-normalised only for that pair), and the failure rate is logged. The >15% global fallback is decided on a sampled pre-check before the main pass.",
    "**JEPA targets** are the EMA target adapter's outputs passed through a parameter-free LayerNorm (standard I-JEPA practice; guards against scale collapse). Copy-last and constant-velocity baselines live in the same target space.",
    "**G1 world-model error** uses the learned null (marginal) plan, so no logged future is involved. Logged-plan error is reported alongside. The constant-velocity baseline is reported both as written (2s̄_t − s̄_{t−1}) and scaled with the horizon (s̄_t + h(s̄_t − s̄_{t−1})).",
    "**G1 probe:** the predicted future uses mode k̂ = argmax π (no oracle). The oracle WTA mode is reported as well. The probe gate is evaluated at h = H = 4 (pre-registered in the config); all h are reported.",
    "**Phase-matched negatives:** the leakage project's code is not in this folder. They are operationalised as negative windows from non-crossing test pedestrians, drawn so their time-to-track-end distribution matches the positives' (15-frame bins, same count as the standard negatives).",
    "**GPS timing validation** is implemented from its description (road-plane homography speed cross-correlation, 30 clips), because the leakage project's code is not available here.",
    "**R-MTP** is a compact one-day re-implementation: a GRU mode-aware CVAE on box tracks with crossing/non-crossing modes, readout = mode probability. It is not the authors' code or a BiTraP fork (neither is available offline in this notebook).",
    "**WACV windows** whose present segment has no predecessor are padded by repeating the present segment, rather than being dropped, so the evaluation set stays standard.",
    "**κ fitting protocol** (used identically for G2, G4, G5 and the G5 null refits): full-batch Adam, 300 steps, lr 1e-2, standardised inputs, keeping the step with the best validation AUROC (null plan), checked every 25 steps.",
    "**R-present-lin** is deterministic (L-BFGS logistic regression, C chosen on val), so it is fitted once per label subset and replicated across seeds.",
    "**Seed aggregation:** gate statistics average over seeds and label subsets inside every pedestrian-clustered bootstrap resample (2000 resamples, paired where models are compared).",
    "**Unspecified hyper-parameters fixed in the config:** λ_div = 0.25; relaxed WTA with ε 0.1→0 over the first 30% of steps; horizon weights 0.85^(h−1) (normalised); EMA τ 0.996→1 on a cosine schedule; FiLM applied to both sub-layer LayerNorm outputs, last layer initialised near identity (N(0, 0.02) weights, zero bias) so the K modes are not identical at the start; 'ego moving' means v0 > 1 m/s; 'ego decelerating in the past window' means mean GPS acceleration over the 24 past frames < −0.5 m/s²; GPS speed smoothed with a 15-frame moving average.",
    "**Stage-1 checkpoints** also include M-add (`stage1_add_seed*.pt`), which G5 needs; §5's file list omits it.",
    "**Predictor queries:** the H×8 future query tokens are the present segment's adapted tokens plus learned (h, token) embeddings. The output adds a stop-gradient skip from the present segment's EMA-target latent (the copy-last baseline in target space), followed by the targets' parameter-free LayerNorm, and the output head is zero-initialised, so the predictor starts exactly at copy-last. This keeps G1 a test of forecasting beyond the present rather than of reconstructing it through a fresh head. Target-std collapse diagnostics are reported in `stage1_summary.csv`.",
    "**Posterior gradient:** the posterior CE is computed on stop-gradient adapter tokens, so the noisy early WTA labels do not reshape the shared adapter. The adapter is trained by the prediction loss, the posterior by CE + diversity. Without this, K = 4 training was unstable in the local tests (error several times copy-last), while K = 1 was not.",
    "**Autocast:** Stage-1 training runs autocast with `cache_enabled=False`. The no-grad winner-selection pass otherwise fills the fp16 weight-cast cache with grad-less tensors, and the predictor's Linear layers silently receive no gradient.",
    "**G5 aggregation:** the slope SD is averaged over seeds and compared with the seed-averaged null, and the pairwise criterion must hold in at least 2 of 3 seeds (pre-registered).",
]

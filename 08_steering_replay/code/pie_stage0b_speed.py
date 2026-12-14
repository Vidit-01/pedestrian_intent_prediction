#!/usr/bin/env python
"""Stage 2b: ego-vehicle speed (PIE OBD) as a 5th confound in the Theorem-1 decomposition (PREREG Stage 2b).

CPU only. Only the 827 train+val rows are looked up in the PIE annotations; test rows are never read.
Gradients are the Stage 0 val gradients (runs/2026-12-04_stage0/val_grads.npz: fp32, uncapped, ROI-summed);
fields are rebuilt on train from the cached block-8 tokens with pie_stage0's own helpers.
"""
from __future__ import annotations

import argparse, csv, json, time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import pie_stage0 as s0

ANN = Path(r"C:\Users\Siddhesh\OneDrive\Desktop\Sweden\Final\pilot\data_pie\repo\annotations")
CONF4 = list(s0.CONF)
CONF5 = CONF4 + ["speed"]


def load_attrs(set_id, vid):
    root = ET.parse(ANN / "annotations_attributes" / set_id / f"{vid}_attributes.xml").getroot()
    return {p.get("id"): p.attrib for p in root.findall("pedestrian")}


def load_obd(set_id, vid):
    root = ET.parse(ANN / "annotations_vehicle" / set_id / f"{vid}_obd.xml").getroot()
    return {int(f.get("id")): float(f.get("OBD_speed")) for f in root.findall("frame")}


def speeds_for(rows):
    cache_a, cache_o = {}, {}
    out, issues = [], []
    for r in rows:
        key = (r["set_id"], r["video_id"])
        if key not in cache_a:
            cache_a[key] = load_attrs(*key); cache_o[key] = load_obd(*key)
        A, O = cache_a[key], cache_o[key]
        a = A.get(r["track_id"])
        if a is None:
            issues.append((r["sample_id"], "no attributes")); out.append(None); continue
        es, cp, fr = int(a["exp_start_point"]), int(a["critical_point"]), int(r["frame_id"])
        if abs(float(a["intention_prob"]) - float(r["intention_prob"])) > 1e-6:
            issues.append((r["sample_id"], "intention_prob mismatch"))
        if not (es <= fr <= cp):
            issues.append((r["sample_id"], f"frame {fr} outside [{es},{cp}]"))
        def win(lo, hi):
            v = [O[f] for f in range(lo, hi + 1) if f in O]
            return (float(np.mean(v)) if v else float("nan")), len(v), hi - lo + 1
        obs, n_obs, len_obs = win(es, fr)
        full, n_full, len_full = win(es, cp)
        out.append(dict(speed_obs=obs, speed_full=full, speed_anchor=O.get(fr, float("nan")),
                        n_obs=n_obs, len_obs=len_obs, n_full=n_full, len_full=len_full,
                        anchor_rule=("crit-30" if fr == cp - 30 else "other"), exp_start=es, critical=cp))
    return out, issues


def main(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log = s0.Log(out / "log_speed.txt")
    t0 = time.time()
    rows, b8, final, rois, ix_tr, ix_va = s0.load_tv()            # asserts ids/splits; test rows dropped
    assert len(rows) == s0.N_TV and all(r["split"] in ("train", "val") for r in rows)
    meta, med_a, med_y = s0.build_meta(rows, ix_tr)
    sp, issues = speeds_for(rows)
    log(f"[align] rows {len(rows)}; issues {len(issues)}: {issues[:10]}")
    assert all(s is not None for s in sp)
    for kind in ("speed_obs", "speed_full", "speed_anchor"):
        vals = np.array([s[kind] for s in sp]); assert np.isfinite(vals).all(), kind
    cov = dict(obs_frac=float(np.mean([s["n_obs"] / s["len_obs"] for s in sp])),
               full_frac=float(np.mean([s["n_full"] / s["len_full"] for s in sp])),
               anchor_rule_crit30=float(np.mean([s["anchor_rule"] == "crit-30" for s in sp])),
               obs_len_frames_median=float(np.median([s["len_obs"] for s in sp])))
    log(f"[coverage] {cov}")

    c_all = np.array([m["label"] for m in meta], float)
    c_tr, c_va = c_all[ix_tr], c_all[ix_va]
    med = {k: float(np.median([sp[i][k] for i in ix_tr])) for k in ("speed_obs", "speed_full", "speed_anchor")}
    for i, m in enumerate(meta):
        for k in ("speed_obs", "speed_full", "speed_anchor"):
            m[k] = sp[i][k]; m[k + "_bin"] = int(sp[i][k] > med[k])
        m["obs_window_frames"] = sp[i]["len_obs"]
    with open(out / "meta_speed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0])); w.writeheader(); w.writerows(meta)
    log(f"[medians train] {med}")

    G = np.load(Path(args.stage0) / "val_grads.npz")
    S = {k: G[f"S_{k}"] for k in ("L", "M", "probe_action", "probe_context", "probe_area", "probe_vertical")}
    E_tr = s0.roi_means(b8, rois, ix_tr)
    vids_va = [meta[i]["video_id"] for i in ix_va]
    boots = list(s0.video_boot(vids_va, args.B, 20261204))

    def col(name, idx):
        return np.array([meta[i][name] for i in idx], float)

    def decomp(cols, tag):
        Z = np.column_stack([col(cn, ix_tr) for cn in cols])
        beta_c, betas, mu_c, deltas = s0.ols_fields(E_tr, c_tr, Z)
        res = dict(cols=cols, deltas=dict(zip(cols, map(float, deltas))))
        for k in ("L", "M"):
            g = S[k].mean(0)
            e_raw, e_adj = float(g @ mu_c), float(g @ beta_c)
            terms = {cn: float(deltas[j] * (g @ betas[j])) for j, cn in enumerate(cols)}
            pure = {cn: float(g @ betas[j]) for j, cn in enumerate(cols)}
            bt = {"e_adj": [], "retention": [], "share": [], **{f"term_{cn}": [] for cn in cols}, **{f"tshare_{cn}": [] for cn in cols}}
            for bi in boots:
                gb = S[k][bi].mean(0); er = gb @ mu_c; ea = gb @ beta_c
                tt = {cn: deltas[j] * (gb @ betas[j]) for j, cn in enumerate(cols)}
                bt["e_adj"].append(ea); bt["retention"].append(ea / er); bt["share"].append(sum(tt.values()) / er)
                for cn in cols:
                    bt[f"term_{cn}"].append(tt[cn]); bt[f"tshare_{cn}"].append(tt[cn] / er)
            ci = {kk: [float(np.quantile(v, .025)), float(np.quantile(v, .975))] for kk, v in bt.items()}
            res[k] = dict(e_raw=e_raw, e_adjusted=e_adj, retention=e_adj / e_raw, terms=terms, pure_effects=pure,
                          term_shares={cn: terms[cn] / e_raw for cn in cols}, share_confounds=sum(terms.values()) / e_raw,
                          identity_residual=e_raw - e_adj - sum(terms.values()), largest_term=max(terms, key=lambda q: abs(terms[q])),
                          boot_ci95=ci)
            log(f"[{tag}] {k}: raw {e_raw:.4f} = adj {e_adj:.4f} + " + " + ".join(f"{cn} {terms[cn]:+.4f}" for cn in cols)
                + f" | share {res[k]['share_confounds']:+.3f} CI {np.round(ci['share'],3).tolist()} retention {e_adj/e_raw:.3f} "
                f"CI {np.round(ci['retention'],3).tolist()} largest={res[k]['largest_term']} resid {res[k]['identity_residual']:.1e}")
        # probe effects of the adjusted field
        res["probe_e_adj"] = {k: float(S[k].mean(0) @ beta_c) for k in S if k.startswith("probe_")}
        res["norm_beta_c_over_mu_c"] = float(np.linalg.norm(beta_c) / np.linalg.norm(mu_c))
        return res, beta_c, betas

    out_ = {"setup": dict(n_train=len(ix_tr), n_val=len(ix_va), alignment_issues=issues, coverage=cov, train_medians=med,
                          speed_summary={k: dict(train_mean_c1=float(col(k, ix_tr)[c_tr == 1].mean()), train_mean_c0=float(col(k, ix_tr)[c_tr == 0].mean()),
                                                 val_mean_c1=float(col(k, ix_va)[c_va == 1].mean()), val_mean_c0=float(col(k, ix_va)[c_va == 0].mean()))
                                         for k in ("speed_obs", "speed_full", "speed_anchor")})}
    tr_ctx = col("context", ix_tr)
    out_["setup"]["corr_train"] = {f"{k}_vs_{z}": float(np.corrcoef(col(k, ix_tr), col(z, ix_tr))[0, 1])
                                   for k in ("speed_obs_bin", "speed_obs") for z in CONF4 + ["label"]}
    log(f"[speed] {json.dumps(out_['setup']['speed_summary'])}")
    log(f"[corr] {json.dumps(out_['setup']['corr_train'])}")

    out_["four_binary"], _, _ = decomp(CONF4, "4 binary")
    out_["five_binary_primary"], beta5, betas5 = decomp(CONF4 + ["speed_obs_bin"], "5 binary (obs window)")
    out_["five_binary_fullwindow"], _, _ = decomp(CONF4 + ["speed_full_bin"], "5 binary (full window)")
    out_["five_binary_anchor"], _, _ = decomp(CONF4 + ["speed_anchor_bin"], "5 binary (anchor frame)")
    out_["five_continuous"], _, _ = decomp(["action", "log_area", "y_center", "context", "speed_obs"], "5 continuous (obs window, km/h)")
    out_["five_continuous_full"], _, _ = decomp(["action", "log_area", "y_center", "context", "speed_full"], "5 continuous (full window, km/h)")
    # stratified check (32 cells)
    Z5 = np.column_stack([col(cn, ix_tr) for cn in CONF4 + ["speed_obs_bin"]])
    strat, n_cells, frac = s0.stratified_field(E_tr, c_tr, Z5)
    mu_c = E_tr[c_tr == 1].mean(0) - E_tr[c_tr == 0].mean(0)
    out_["stratified5"] = {k: dict(e=float(S[k].mean(0) @ strat), over_raw=float((S[k].mean(0) @ strat) / (S[k].mean(0) @ mu_c))) for k in ("L", "M")}
    out_["stratified5"]["cells_used"] = n_cells; out_["stratified5"]["coverage"] = frac
    log(f"[strat5] {json.dumps(out_['stratified5'])}")
    c4, c5 = out_["four_binary"], out_["five_binary_primary"]
    out_["context_term_change"] = {k: dict(four=c4[k]["terms"]["context"], five=c5[k]["terms"]["context"]) for k in ("L", "M")}
    np.savez(out / "fields5_train.npz", beta_c=beta5, betas=betas5)
    out_["seconds"] = time.time() - t0
    s0.jdump(out_, out / "speed_confound.json")
    log(f"[done] {out_['seconds']:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage0", required=True)
    ap.add_argument("--B", type=int, default=2000)
    main(ap.parse_args())

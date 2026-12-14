#!/usr/bin/env python
"""Stage 0 on PIE (05_EXPERIMENT_PLAN.md S0.1-S0.4) with R3's own readouts.

Imports the user's R3 code read-only (r3_core / model_utils) so heads, directions and pooling
are exactly R3's. Only train+val rows (indices 0..826 in R3 order) are ever pooled, scored or
differentiated; test rows are dropped right after loading.

Subcommands
  repro  : precondition 3 -- does D(h8_cached) reproduce the cached ROI-pooled final features?
           fp16 (batch 4, aligned to the cache's batches) and fp32; feature and logit errors.
  main   : S0.1 rho, S0.2 prediction of R3's val effect, S0.3 box positive control,
           S0.4 Theorem-1 confound decomposition (binary + continuous), interaction fields,
           R2 directions, actual-edit (cap OFF, small scale) additivity check.
"""
from __future__ import annotations

import argparse, csv, json, math, sys, time
from pathlib import Path

import numpy as np
import torch

PIE = Path(r"C:\Users\Siddhesh\OneDrive\Desktop\Activation Steering Pilot\activation_steering_pilot")
sys.path.insert(0, str(PIE / "revision3"))
import r3_core as r3  # noqa: E402
from model_utils import load_model  # noqa: E402

N_TV = 827  # train (647) + val (180); test starts at 827 in R3 order
CONF = ("action", "box", "vertical", "context")


def jdump(o, p):
    def conv(x):
        if isinstance(x, (np.floating,)): return float(x)
        if isinstance(x, (np.integer,)): return int(x)
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, (np.bool_,)): return bool(x)
        raise TypeError(type(x))
    Path(p).write_text(json.dumps(o, indent=1, default=conv), encoding="utf-8")


class Log:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")
    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True); self.f.write(s + "\n"); self.f.flush()


# ----------------------------------------------------------------------------- data
def load_rows_locked():
    """r3_core.load_rows reads revision2/data_audit/revision2_manifest.csv, which is not on disk. Same ordering
    rule, applied to the locked revision2/revision2_manifest.csv (R3 asserts their role identities are equal);
    alignment is then verified against the ids stored in features.npz."""
    with (r3.R2 / "revision2_manifest.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("sample_id") and r.get("revision2_role") in r3.ROLES]
    rows.sort(key=lambda r: (r["split"], r["set_id"], r["video_id"], r["track_id"]))
    order = ["direction_and_readout_train", "validation_and_calibration", "primary_unseen_video_test"]
    return [r for role in order for r in rows if r["revision2_role"] == role]


def load_tv():
    rows = load_rows_locked()
    z = np.load(r3.R2 / "artifacts" / "features.npz", allow_pickle=True)
    assert list(z["ids"]) == [r["sample_id"] for r in rows], "feature cache IDs do not match manifest order"
    splits = [r["split"] for r in rows]
    assert splits[:647] == ["train"] * 647 and splits[647:N_TV] == ["val"] * 180 and all(s == "test" for s in splits[N_TV:])
    b8 = np.ascontiguousarray(z["block8"][:N_TV])
    final = np.ascontiguousarray(z["final"][:N_TV])
    rois = [json.loads(x) for x in z["roi_json"][:N_TV]]
    rows = rows[:N_TV]
    del z
    ix_tr, ix_va = list(range(647)), list(range(647, N_TV))
    return rows, b8, final, rois, ix_tr, ix_va


def area(r):
    return math.log(max(1.0, (float(r["box_x2"]) - float(r["box_x1"])) * (float(r["box_y2"]) - float(r["box_y1"]))))


def ycen(r):
    return (float(r["box_y1"]) + float(r["box_y2"])) / 2 / 1080.0


def build_meta(rows, ix_tr):
    med_a = float(np.median([area(rows[i]) for i in ix_tr]))
    med_y = float(np.median([ycen(rows[i]) for i in ix_tr]))
    out = []
    for r in rows:
        out.append(dict(sample_id=r["sample_id"], split=r["split"], video_id=r["video_id"], set_id=r["set_id"],
                        label=int(r["label"]),
                        action=int(r.get("action") == "walking"),
                        box=int(area(r) >= med_a),
                        vertical=int(ycen(r) < med_y),          # upper half of the image = 1 (R3 upper_y)
                        context=int(r.get("intersection") == "four-way"),
                        log_area=area(r), y_center=ycen(r)))
    return out, med_a, med_y


# ----------------------------------------------------------------------------- downstream
def downstream(model, h):
    vis = model.vision_model
    x = h
    for layer in vis.encoder.layers[8:]:
        x = layer(x, attention_mask=None, causal_attention_mask=None, output_attentions=False)[0]
    return vis.post_layernorm(x)


def roi_pool_t(x, roi_t):
    return torch.stack([x[k, roi_t[k]].mean(0) for k in range(len(roi_t))])


@torch.inference_mode()
def pooled_features(model, b8, rois, idx, bs, device, dtype):
    out = []
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        h = torch.as_tensor(b8[b], device=device, dtype=dtype)
        x = downstream(model, h)
        rt = [torch.as_tensor(rois[i], device=device) + 1 for i in b]
        out.append(roi_pool_t(x, rt).float().cpu().numpy())
    return np.concatenate(out)


def load_fp32(device):
    _, m = load_model("cpu")
    m = m.float().to(device).eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m


def load_fp16(device):
    _, m = load_model(device)
    for p in m.parameters(): p.requires_grad_(False)
    return m


def heads(rows, final, rois, ix_tr, ix_va, log):
    H = r3.build_heads(rows, final, rois, ix_tr, ix_va)
    M, grid, choice = r3.fit_mlp(H["x"], H["ys"], ix_tr, ix_va, 3401)
    log(f"[heads] L C={H['chosen_c']}  M choice={choice}")
    return H, M, choice


# ============================================================================= repro
def cmd_repro(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "log_repro.txt")
    dev = "cuda"
    rows, b8, final, rois, ix_tr, ix_va = load_tv()
    H, M, choice = heads(rows, final, rois, ix_tr, ix_va, log)
    x_cached = H["x"]                                    # roi_pool(final cached), float32
    res = {}
    for prec in ("fp16", "fp32"):
        model = load_fp16(dev) if prec == "fp16" else load_fp32(dev)
        dtype = torch.float16 if prec == "fp16" else torch.float32
        # v2: batches of 4 aligned to the cache's global batches (0-3, 4-7, ...). The last train/val
        # batch 824-826 would contain test row 827: it is padded with a copy of row 823 instead (never
        # a test row). Tokens are pooled with R3's own numpy roi_pool on the fp16 tokens, exactly as
        # the cached features were pooled (v1 pooled on GPU in fp16 and differed by 1-ulp roundings).
        feats = np.zeros_like(x_cached)
        aligned = np.ones(N_TV, bool); aligned[824:] = False
        tok_exact = []
        with torch.inference_mode():
            for s in range(0, N_TV, 4):
                b = list(range(s, min(s + 4, N_TV)))
                bb = b + [823] * (4 - len(b))
                toks = downstream(model, torch.as_tensor(b8[bb], device=dev, dtype=dtype)).cpu().numpy()[:len(b)]
                if prec == "fp16":
                    toks = toks.astype(np.float16)
                    tok_exact.extend(bool((toks[k] == final[i]).all()) for k, i in enumerate(b))
                feats[b] = r3.roi_pool(toks, [rois[i] for i in b]).astype(np.float32)
        err = np.abs(feats - x_cached)
        per_row = err.max(1)
        lg = {k: np.abs(r3.lin_logit(H["L"], feats) - r3.lin_logit(H["L"], x_cached)) if k == "L"
              else np.abs(r3.mlp_logit(M, feats) - r3.mlp_logit(M, x_cached)) for k in ("L", "M")}
        q = lambda a: {"max": float(a.max()), "q99": float(np.quantile(a, .99)), "q95": float(np.quantile(a, .95)),
                       "median": float(np.median(a)), "mean": float(a.mean())}
        res[prec] = {
            "feature_abs_err_all_entries": q(err.ravel()),
            "feature_abs_err_per_row_max": q(per_row),
            "feature_max_err_aligned_rows": float(per_row[aligned].max()),
            "feature_max_err_unaligned_rows_824_826": float(per_row[~aligned].max()),
            "n_rows_bit_exact": int((per_row == 0).sum()),
            "n_rows_final_tokens_bit_exact": int(sum(tok_exact)) if tok_exact else None,
            "feature_rel_err_max": float((err / np.abs(x_cached).clip(1e-3)).max()),
            "logit_abs_err": {k: q(v) for k, v in lg.items()},
            "logit_abs_err_val_only": {k: q(v[647:]) for k, v in lg.items()},
            "logit_abs_err_r2_gate_rows(first10val)": {k: float(v[647:657].max()) for k, v in lg.items()},
        }
        log(f"[repro {prec}] " + json.dumps(res[prec], indent=1))
        np.save(out / f"repro_{prec}_per_row_max_err.npy", per_row)
        del model; torch.cuda.empty_cache()
    gate = {p: bool(res[p]["feature_abs_err_all_entries"]["max"] <= 1e-4 or
                    max(res[p]["logit_abs_err"][k]["max"] for k in ("L", "M")) <= 2e-3) for p in res}
    res["gate_pass_by_precision"] = gate
    res["gate_pass"] = any(gate.values())
    res["readouts"] = {"L_C": H["chosen_c"], "M": choice}
    jdump(res, out / "repro_check.json")
    log(f"[repro] gate pass by precision: {gate} -> {'PASS' if res['gate_pass'] else 'FAIL'}")


# ============================================================================= main
def per_sample_grads(model, b8, rois, idx, score_fns, m_edit, device, bs=8):
    """For each readout: S_i = sum_{t in ROI_i} dF/dh_t ; C_i = sum_t w_t dF/dh_t, w_t = min(1, 0.1|h_t| / m_edit)
    (R2 cap weights for a unit direction at magnitude m_edit). fp32."""
    S = {k: [] for k in score_fns}; C = {k: [] for k in score_fns}
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        h = torch.as_tensor(b8[b], device=device, dtype=torch.float32).requires_grad_(True)
        x = downstream(model, h).float()
        rt = [torch.as_tensor(rois[i], device=device) + 1 for i in b]
        pooled = roi_pool_t(x, rt)
        names = list(score_fns)
        for j, k in enumerate(names):
            g = torch.autograd.grad(score_fns[k](pooled).sum(), h, retain_graph=j < len(names) - 1)[0]
            for q in range(len(b)):
                gt = g[q, rt[q]]                                         # (n_roi, d)
                hn = torch.linalg.vector_norm(h[q, rt[q]].detach(), dim=-1)
                w = torch.clamp(0.1 * hn / m_edit, max=1.0)
                S[k].append(gt.sum(0).cpu().numpy()); C[k].append((w[:, None] * gt).sum(0).cpu().numpy())
    return {k: np.stack(v).astype(np.float64) for k, v in S.items()}, {k: np.stack(v).astype(np.float64) for k, v in C.items()}


def roi_means(b8, rois, idx):
    return np.stack([b8[i, np.asarray(rois[i]) + 1].astype(np.float32).mean(0) for i in idx]).astype(np.float64)


@torch.no_grad()
def actual_effect(model, b8, rois, idx, fields, s, score_fns, device, bs=16):
    """Mean over idx of F(D(h + s*field on ROI tokens)) - F(D(h)), cap OFF, fp32."""
    out = {f: {k: 0.0 for k in score_fns} for f in fields}
    for st in range(0, len(idx), bs):
        b = idx[st:st + bs]
        h = torch.as_tensor(b8[b], device=device, dtype=torch.float32)
        rt = [torch.as_tensor(rois[i], device=device) + 1 for i in b]
        base = roi_pool_t(downstream(model, h).float(), rt)
        fb = {k: f(base) for k, f in score_fns.items()}
        for fname, vec in fields.items():
            he = h.clone()
            v = torch.as_tensor(vec, device=device, dtype=torch.float32) * s
            for q in range(len(b)):
                he[q, rt[q]] += v
            pe = roi_pool_t(downstream(model, he).float(), rt)
            for k, f in score_fns.items():
                out[fname][k] += float((f(pe) - fb[k]).sum())
    return {f: {k: v / len(idx) for k, v in d.items()} for f, d in out.items()}


def ols_fields(E, c, Z):
    """OLS of E (n,d) on [1, c, Z]; returns beta_c, betas (J,d), raw M_c, deltas."""
    X = np.column_stack([np.ones(len(c)), c, Z])
    B, *_ = np.linalg.lstsq(X, E, rcond=None)
    M_raw = E[c == 1].mean(0) - E[c == 0].mean(0)
    deltas = Z[c == 1].mean(0) - Z[c == 0].mean(0)
    assert np.allclose(M_raw, B[1] + deltas @ B[2:], atol=1e-8 * max(1.0, np.abs(M_raw).max())), "OLS identity failed"
    return B[1], B[2:], M_raw, deltas


def stratified_field(E, c, Zb):
    keys = [tuple(r) for r in Zb.astype(int)]
    num, wsum, used = np.zeros(E.shape[1]), 0.0, 0
    for k in sorted(set(keys)):
        m = np.array([kk == k for kk in keys])
        p, n = m & (c == 1), m & (c == 0)
        if p.sum() and n.sum():
            num += m.sum() * (E[p].mean(0) - E[n].mean(0)); wsum += m.sum(); used += 1
    return num / wsum, used, float(wsum / len(c))


def interaction(E, c, z):
    a, b = (z == 1), (z == 0)
    return (E[a & (c == 1)].mean(0) - E[a & (c == 0)].mean(0)) - (E[b & (c == 1)].mean(0) - E[b & (c == 0)].mean(0))


def video_boot(vids, B, seed):
    uv = sorted(set(vids)); vix = np.array([uv.index(v) for v in vids])
    rng = np.random.default_rng(seed)
    for _ in range(B):
        pick = rng.integers(0, len(uv), len(uv))
        yield np.concatenate([np.where(vix == p)[0] for p in pick])


def cmd_main(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "log_main.txt")
    t0 = time.time(); dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    rows, b8, final, rois, ix_tr, ix_va = load_tv()
    meta, med_a, med_y = build_meta(rows, ix_tr)
    with open(out / "meta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0])); w.writeheader(); w.writerows(meta)
    H, M, choice = heads(rows, final, rois, ix_tr, ix_va, log)
    x = H["x"]; ys = H["ys"].astype(float)
    token_norm = float(np.median(np.linalg.norm(b8[ix_tr, 1:, :].astype(np.float32), axis=-1)))
    m_edit = 0.5 * token_norm
    log(f"[setup] token_norm={token_norm:.4f} m_edit={m_edit:.4f} med_log_area={med_a:.4f} med_y={med_y:.4f}")

    # R2/R3 directions (built on all train), exactly as R3 build_context
    v, pairs, _, smd = r3.make_pairs(rows, b8, rois, ix_tr, reference_indices=ix_tr, caliper=0.5)
    v_s, info_s = r3.transfer_direction(rows, b8, rois, ix_tr, "standing")
    v_w, info_w = r3.transfer_direction(rows, b8, rois, ix_tr, "walking")
    d_act, _ = r3.build_control_direction(rows, b8, rois, ix_tr, "action")
    d_ctx, _ = r3.build_control_direction(rows, b8, rois, ix_tr, "context")
    bank = np.load(PIE / "revision4" / "artifacts" / "r3_direction_bank.npz")
    log(f"[dirs] pairs={len(pairs)} smd={smd}; cos with R4 bank: v {r3.cos(v, bank['v']):.6f} v_s {r3.cos(v_s, bank['v_s']):.6f} v_w {r3.cos(v_w, bank['v_w']):.6f}")
    np.savez(out / "r2_directions.npz", v=v, v_s=v_s, v_w=v_w, d_action_r2=d_act, d_context_r2=d_ctx)

    # readouts as torch score fns: L, M (main) + R3 nuisance probes (for S0.3 and probe effects)
    fns = {"L": r3.torch_score_fn(H["L"], "linear", dev), "M": r3.torch_score_fn(M, "mlp", dev)}
    for p in ("action", "context", "area", "vertical"):
        fns[f"probe_{p}"] = r3.torch_score_fn(H["probes"][p], "linear", dev)
    score_np = {"L": lambda X: r3.lin_logit(H["L"], X), "M": lambda X: r3.mlp_logit(M, X)}
    for p in ("action", "context", "area", "vertical"):
        score_np[f"probe_{p}"] = (lambda pp: (lambda X: r3.lin_logit(H["probes"][pp], X)))(p)
    F = {k: f(x) for k, f in score_np.items()}

    model = load_fp32(dev)
    t = time.time()
    S, C = per_sample_grads(model, b8, rois, ix_va, fns, m_edit, dev)
    log(f"[grads] val per-sample ROI-summed gradients for {list(fns)} in {time.time()-t:.1f}s")
    np.savez(out / "val_grads.npz", **{f"S_{k}": v_ for k, v_ in S.items()}, **{f"C_{k}": v_ for k, v_ in C.items()})
    gbar = {k: v_.mean(0) for k, v_ in S.items()}

    # ---------------- fields (train only)
    E_tr = roi_means(b8, rois, ix_tr)
    c_tr = ys[ix_tr]
    mt = {k: np.array([meta[i][k] for i in ix_tr], float) for k in ("action", "box", "vertical", "context", "log_area", "y_center")}
    Zb = np.column_stack([mt[k] for k in CONF])
    Zc = np.column_stack([mt["action"], mt["log_area"], mt["y_center"], mt["context"]])
    beta_c, betas, mu_c, deltas = ols_fields(E_tr, c_tr, Zb)
    beta_c_cont, betas_cont, _, deltas_cont = ols_fields(E_tr, c_tr, Zc)
    strat, n_cells, frac_cov = stratified_field(E_tr, c_tr, Zb)
    raw_z = {z: E_tr[mt[z] == 1].mean(0) - E_tr[mt[z] == 0].mean(0) for z in CONF}

    vids_va = [meta[i]["video_id"] for i in ix_va]
    yv = ys[ix_va]

    def e(k, field, sub=None):
        G = S[k] if sub is None else S[k][sub]
        return float(G.mean(0) @ field)

    def margin(k, idx_abs):
        f = F[k][idx_abs]; yy = ys[idx_abs]
        return float(f[yy == 1].mean() - f[yy == 0].mean())

    # ---------------- S0.1 rho
    res = {"setup": dict(token_norm=token_norm, m_edit=m_edit, med_log_area=med_a, med_y=med_y, L_C=H["chosen_c"], M_choice=choice,
                         n_train=len(ix_tr), n_val=len(ix_va), n_val_videos=len(set(vids_va)),
                         norms=dict(mu_c=float(np.linalg.norm(mu_c)), beta_c=float(np.linalg.norm(beta_c)), strat=float(np.linalg.norm(strat)),
                                    **{f"raw_{z}": float(np.linalg.norm(raw_z[z])) for z in CONF}, **{f"beta_{z}": float(np.linalg.norm(betas[j])) for j, z in enumerate(CONF)}),
                         stratified_cells_used=n_cells, stratified_coverage=frac_cov,
                         pairs=len(pairs), pairs_smd=smd, val_auroc={k: r3.safe_auc(yv, F[k][ix_va]) for k in ("L", "M")})}
    rho = {}
    boots = list(video_boot(vids_va, args.B, 20261204))
    for k in ("L", "M"):
        eff = e(k, mu_c); dv = margin(k, ix_va); dt = margin(k, ix_tr)
        bs_ = []
        for bi in boots:
            yb = yv[bi]
            if yb.min() == yb.max(): continue
            fb = F[k][np.asarray(ix_va)[bi]]
            bs_.append(float(S[k][bi].mean(0) @ mu_c) / float(fb[yb == 1].mean() - fb[yb == 0].mean()))
        bs_ = np.array(bs_)
        rho[k] = dict(e_mu=eff, margin_val=dv, margin_train=dt, rho=eff / dv, rho_train_margin=eff / dt,
                      ci95=[float(np.quantile(bs_, .025)), float(np.quantile(bs_, .975))], boot_sd=float(bs_.std()),
                      sign_flips=int((bs_ <= 0).sum()), n_boot=len(bs_),
                      ci_ratio=float(np.quantile(bs_, .975) / np.quantile(bs_, .025)) if np.quantile(bs_, .025) > 0 else None,
                      # same-set identity version (audit-script form): mu on val, gradients on val
                      rho_val_field=float(gbar[k] @ (roi_means(b8, rois, [i for i in ix_va if ys[i] == 1]).mean(0) -
                                                     roi_means(b8, rois, [i for i in ix_va if ys[i] == 0]).mean(0))) / dv)
        log(f"[S0.1] {k}: e(mu_c)={eff:.4f} margin_val={dv:.4f} rho={eff/dv:.4f} CI={rho[k]['ci95']} (train-margin rho {eff/dt:.4f}; val-field rho {rho[k]['rho_val_field']:.4f})")
    res["S0.1_rho"] = rho

    # ---------------- S0.3 box positive control: c = box label, F = R3 area probe (and L, M)
    box_tr = mt["box"]; box_va = np.array([meta[i]["box"] for i in ix_va], float)
    mu_box = raw_z["box"]
    pc = {}
    for k in ("probe_area", "L", "M"):
        f = F[k][ix_va]
        dv = float(f[box_va == 1].mean() - f[box_va == 0].mean())
        pc[k] = dict(e_mu_box=e(k, mu_box), margin_val_box=dv, rho_box=e(k, mu_box) / dv)
    # also vertical / action / context probes on their own labels (extra positive controls)
    for zname, pname in (("vertical", "probe_vertical"), ("action", "probe_action"), ("context", "probe_context")):
        zv = np.array([meta[i][zname] for i in ix_va], float); f = F[pname][ix_va]
        dv = float(f[zv == 1].mean() - f[zv == 0].mean())
        pc[f"{pname}_on_{zname}"] = dict(e=e(pname, raw_z[zname]), margin_val=dv, rho=e(pname, raw_z[zname]) / dv)
    res["S0.3_positive_control"] = pc
    log("[S0.3] " + json.dumps(pc))

    # ---------------- S0.2: predict R3's val effect of v (E_L 0.4217, E_M 0.5436) without running the edit
    r3_val = {"L": 0.4217308847026961, "M": 0.54361060985611}
    mu_pairs = np.mean([E_tr[p] - E_tr[n] for p, n, _ in pairs], 0)   # E_tr indices == absolute (train first)
    s02 = {}
    for k in ("L", "M"):
        capped = m_edit * float(C[k].mean(0) @ v)
        uncapped = m_edit * float(gbar[k] @ v)
        dpairs = float(np.mean([F[k][p] - F[k][n] for p, n, _ in pairs]))
        w_mean = float(C[k].mean(0) @ v) / float(gbar[k] @ v)   # effective cap shrink along v
        theory = m_edit * w_mean * rho[k]["rho"] * dpairs / float(np.linalg.norm(mu_pairs))
        s02[k] = dict(r3_val_measured=r3_val[k], first_order_capped=capped, rel_err_capped=capped / r3_val[k] - 1,
                      first_order_uncapped=uncapped, effective_cap_factor=w_mean, pairs_margin_train=dpairs,
                      norm_mu_pairs=float(np.linalg.norm(mu_pairs)), rho_pairs_exact=float(gbar[k] @ mu_pairs) / dpairs,
                      theory_only_pred=theory, rel_err_theory=theory / r3_val[k] - 1)
        log(f"[S0.2] {k}: R3 val {r3_val[k]:.4f}  first-order capped {capped:.4f} ({100*(capped/r3_val[k]-1):+.1f}%)  "
            f"uncapped {uncapped:.4f}  theory-only {theory:.4f} ({100*(theory/r3_val[k]-1):+.1f}%)")
    res["S0.2"] = s02

    # ---------------- S0.4 Theorem 1 decomposition
    def decomp(beta_c_, betas_, deltas_, cols, tag):
        out_ = {}
        for k in ("L", "M"):
            e_raw, e_adj = e(k, mu_c), e(k, beta_c_)
            terms = {col: deltas_[j] * e(k, betas_[j]) for j, col in enumerate(cols)}
            pure = {col: e(k, betas_[j]) for j, col in enumerate(cols)}
            # bootstrap over val videos (gradient uncertainty; fields fixed)
            bt = {"e_adj": [], "share": [], **{f"term_{c_}": [] for c_ in cols}}
            for bi in boots:
                g = S[k][bi].mean(0)
                er = g @ mu_c; ea = g @ beta_c_
                tt = {col: deltas_[j] * (g @ betas_[j]) for j, col in enumerate(cols)}
                bt["e_adj"].append(ea); bt["share"].append(sum(tt.values()) / er)
                for col in cols: bt[f"term_{col}"].append(tt[col])
            ci = {kk: [float(np.quantile(vv, .025)), float(np.quantile(vv, .975))] for kk, vv in bt.items()}
            out_[k] = dict(e_raw=e_raw, e_adjusted=e_adj, adj_over_raw=e_adj / e_raw, confound_terms=terms, pure_effects=pure,
                           deltas=dict(zip(cols, map(float, deltas_))), share_confounds=sum(terms.values()) / e_raw,
                           identity_residual=e_raw - e_adj - sum(terms.values()), boot_ci95=ci,
                           largest_term=max(terms, key=lambda q: abs(terms[q])))
            log(f"[S0.4 {tag}] {k}: raw {e_raw:.4f} = adj {e_adj:.4f} + " + " + ".join(f"{c_} {terms[c_]:+.4f}" for c_ in cols) +
                f"  | share {out_[k]['share_confounds']:+.3f} CI {ci['share']}  adj CI {ci['e_adj']}  largest={out_[k]['largest_term']}  resid {out_[k]['identity_residual']:.2e}")
        return out_
    res["S0.4_binary"] = decomp(beta_c, betas, deltas, list(CONF), "binary")
    res["S0.4_continuous"] = decomp(beta_c_cont, betas_cont, deltas_cont, ["action", "log_area", "y_center", "context"], "continuous")
    res["S0.4_stratified_field"] = {k: dict(e=e(k, strat), over_raw=e(k, strat) / e(k, mu_c)) for k in ("L", "M")}
    res["S0.4_probe_effects"] = {k: dict(e_raw=e(k, mu_c), e_adj=e(k, beta_c), margin_val_intention=margin(k, ix_va))
                                 for k in fns if k.startswith("probe_")}
    log("[S0.4 strat] " + json.dumps(res["S0.4_stratified_field"]))
    # cosines (the 'cos -0.62' family): fields vs v and vs gradients
    res["cosines"] = {"mu_c_vs_beta_c": r3.cos(mu_c, beta_c),
                      **{f"v_vs_raw_{z}": r3.cos(v, raw_z[z]) for z in CONF}, **{f"mu_c_vs_raw_{z}": r3.cos(mu_c, raw_z[z]) for z in CONF},
                      **{f"gbar{k}_vs_{z}": r3.cos(gbar[k], raw_z[z]) for k in ("L", "M") for z in CONF},
                      **{f"gbar{k}_vs_mu_c": r3.cos(gbar[k], mu_c) for k in ("L", "M")}}

    # ---------------- interaction fields + permutation null (shuffle c within each z stratum)
    rng = np.random.default_rng(7)
    inter = {}
    nmu = float(np.linalg.norm(mu_c))
    for z in CONF:
        zz = mt[z]
        I = interaction(E_tr, c_tr, zz)
        null = []
        for _ in range(200):
            cp = c_tr.copy()
            for val in (0, 1):
                m_ = np.where(zz == val)[0]; cp[m_] = rng.permutation(cp[m_])
            null.append(np.linalg.norm(interaction(E_tr, cp, zz)) / nmu)
        null = np.array(null); ratio = float(np.linalg.norm(I)) / nmu
        cells = {f"z{a}_c{b}": int(((zz == a) & (c_tr == b)).sum()) for a in (0, 1) for b in (0, 1)}
        inter[z] = dict(norm_ratio=ratio, flag_gt_0_30=ratio > 0.30, null_q50=float(np.median(null)), null_q95=float(np.quantile(null, .95)),
                        p_perm=float((1 + (null >= ratio).sum()) / (1 + len(null))), cells=cells,
                        e_interaction={k: e(k, I) for k in ("L", "M")},
                        e_interaction_over_e_mu={k: e(k, I) / e(k, mu_c) for k in ("L", "M")})
        log(f"[interaction] {z}: |I|/|mu_c|={ratio:.3f} (flag {ratio>0.30}) null q50 {np.median(null):.3f} q95 {np.quantile(null,.95):.3f} p={inter[z]['p_perm']:.3f} cells {cells}")
    res["interactions"] = inter

    # ---------------- R2 directions (unit) : first-order per unit magnitude, cos with gbar, capped prediction
    r2d = {"v": v, "v_s": v_s, "v_w": v_w, "d_action_r2": d_act, "d_context_r2": d_ctx}
    res["r2_directions"] = {n: dict(built_on="all", **{f"e_unit_{k}": float(gbar[k] @ (d / np.linalg.norm(d))) for k in ("L", "M")},
                                    **{f"cos_gbar_{k}": r3.cos(gbar[k], d) for k in ("L", "M")},
                                    **{f"e_capped_m_edit_{k}": m_edit * float(C[k].mean(0) @ (d / np.linalg.norm(d))) for k in ("L", "M")},
                                    **{f"cos_{z}": r3.cos(d, raw_z[z]) for z in CONF}, cos_mu_c=r3.cos(d, mu_c), cos_beta_c=r3.cos(d, beta_c))
                            for n, d in r2d.items()}
    log("[r2 dirs] " + json.dumps(res["r2_directions"], indent=0)[:3000])

    # ---------------- actual edit, cap OFF, small scale: additivity of Theorem 1 through the real network
    s = 0.05 * token_norm / nmu
    fields = {"mu_c": mu_c, "beta_c": beta_c, **{f"beta_{z}": betas[j] for j, z in enumerate(CONF)}}
    t = time.time()
    act_p = actual_effect(model, b8, rois, ix_va, fields, s, {k: fns[k] for k in ("L", "M")}, dev)
    act_m = actual_effect(model, b8, rois, ix_va, fields, -s, {k: fns[k] for k in ("L", "M")}, dev)
    log(f"[actual] cap OFF edits at s={s:.4f} (|s mu_c| = 0.05 token_norm) in {time.time()-t:.1f}s")
    act = {}
    for k in ("L", "M"):
        def tot(a):
            return a["beta_c"][k] + sum(deltas[j] * a[f"beta_{z}"][k] for j, z in enumerate(CONF))
        one = dict(measured_mu=act_p["mu_c"][k], predicted_sum=tot(act_p))
        cen = {f: (act_p[f][k] - act_m[f][k]) / 2 for f in fields}
        cen_tot = cen["beta_c"] + sum(deltas[j] * cen[f"beta_{z}"] for j, z in enumerate(CONF))
        act[k] = dict(one_sided=dict(**one, rel_err=one["predicted_sum"] / one["measured_mu"] - 1),
                      central=dict(measured_mu=cen["mu_c"], predicted_sum=cen_tot, rel_err=cen_tot / cen["mu_c"] - 1),
                      first_order_mu=s * e(k, mu_c), actual_over_first_order=act_p["mu_c"][k] / (s * e(k, mu_c)),
                      per_field_plus=act_p and {f: act_p[f][k] for f in fields}, per_field_minus={f: act_m[f][k] for f in fields},
                      per_field_first_order={f: s * e(k, fields[f]) for f in fields})
        log(f"[actual] {k}: e(mu_c) measured {act_p['mu_c'][k]:.5f} vs sum-of-parts {one['predicted_sum']:.5f} "
            f"(rel err {100*act[k]['one_sided']['rel_err']:+.2f}%); central rel err {100*act[k]['central']['rel_err']:+.2f}%; "
            f"actual/first-order {act[k]['actual_over_first_order']:.4f}")
    res["actual_edit_capoff"] = dict(scale=s, edit_norm_over_token_norm=0.05, results=act)
    np.savez(out / "fields_train.npz", mu_c=mu_c, beta_c=beta_c, strat=strat, betas=betas, beta_c_cont=beta_c_cont,
             betas_cont=betas_cont, deltas=deltas, deltas_cont=deltas_cont, **{f"raw_{z}": raw_z[z] for z in CONF})
    res["seconds"] = time.time() - t0
    jdump(res, out / "stage0_main.json")
    log(f"[done] {res['seconds']:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["repro", "main"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    {"repro": cmd_repro, "main": cmd_main}[a.cmd](a)

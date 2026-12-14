#!/usr/bin/env python
"""
rashomon_steering_audit.py -- day-1 check for the "readout Rashomon set" steering audit.

What it does
------------
1. Builds downstream map D: block-L residual tokens h -> pooled feature z
   (CLIP ViT blocks L..end + pooling, or a small random transformer in --synthetic mode).
2. Trains a Rashomon set of readouts f_k on z: linear + MLP, L2 grid, video-bootstrap,
   in three families: 'all' (whole train split), 'A' (fold A only), 'B' (fold B only).
   Keeps readouts within --eps val-AUROC of their family's best.
3. Computes each readout's mean block-L gradient on the EVAL split (default: val, so
   the test split stays sealed):
       g_k = E_x [ sum_{t in edited tokens} d f_k(D(h(x))) / d h_t ]   in R^d
   First-order mean effect of adding alpha*v to every edited token = alpha * <g_k, v>.
4. Geometry of the Rashomon set: pairwise cos(g_j, g_k), effective rank. KILL FLAG if
   readouts are near-identical (median cos > 0.9 inside family 'all').
5. Cross-readout gradient-matched test for each direction v (unit norm):
       anchor readout a  = best readout trained on the same data as v
       Q                 = orthonormal basis of span{g_a} (+ nuisance directions if given)
       controls          u = Q Q^T v + w,  w uniform on the sphere in Q-perp, |w| = |v_perp|
     First-order effect of a control under evaluator k:
       <g_k, u> - <g_k, v> = <r_k, w> - <r_k, v_perp>,   r_k = (I - QQ^T) g_k
     so the original's percentile among controls is EXACTLY (to first order)
       Beta_cdf((1 + cos(r_k, v_perp)) / 2 ; (n-1)/2, (n-1)/2),   n = d - rank(Q).
     * evaluator k = anchor a  ->  r_a = 0 : the test is degenerate (Proposition 1).
     * evaluator k trained on DISJOINT data -> valid test of "v carries label-level
       sensitivity that readout a's gradient does not explain" (Proposition 2).
   Reported per direction: per-evaluator z / p, verdict-flip rate across the same-data
   Rashomon set, and a consensus test against the disjoint-fold family.
6. Optional --empirical N: actually samples N controls, applies the edits through D,
   and checks (i) the measured mean effects match first order (R^2) and (ii) the
   empirical percentile of v matches the analytic one.

Directions audited
------------------
* Class-mean-difference directions for --label-col built on fold A and on fold B
  (mean of h over edited tokens, positive minus negative class, unit norm). Run once with
  the intention label and once with a property you KNOW is encoded (e.g. a binarised
  box-size column) -- the latter is the positive control.
* Any user directions in --directions (npz of name -> (d,) arrays) with an optional
  --directions-meta json {name: "A"|"B"|"all"} giving the data each was built on.
* A random direction (null sanity check).

Real-data inputs
----------------
--h8      .npy  (N, T, d)  residual-stream tokens at the intervention site (fp16 ok, memmapped)
--meta    .csv  N rows aligned with h8. Columns: split (train/val/test), video_id,
                <label-col> (0/1), optional fold (A/B for train rows; else built by video).
--nuisance .npz optional name -> (d,) nuisance directions (action, box, vertical, context)
CLIP: --hf-model openai/clip-vit-base-patch16 --start-layer L, where L is the index (0-based,
HF encoder.layers) of the FIRST layer that receives the edited tokens. Match this to the
R3/R4 convention for "block 8" before trusting any number. --pool must match what the
readouts in R3/R4 were trained on.

Synthetic mode (--synthetic) plants a concept direction c and a label-correlated shortcut
direction s in block-L space, so expected outcomes are known:
  class-mean dir  -> significant vs disjoint readouts; stays significant after nuisance adj.
  shortcut dir s  -> significant unadjusted (labels really use it); degenerate when s is
                     declared a nuisance
  random dir      -> p ~ Uniform(0,1)
  anchor gradient -> degenerate (v_perp ~ 0)
"""
# Changes 2026-12-04 (Stage 0 on PIE, see PREREG.md):
#  * --pool roi_mean: post_layernorm on every token, then mean over the sample's ROI patch tokens (R3 roi_pool).
#  * --edit-tokens roi with --roi-json: per-sample ROI patch-token edit mask (CLS excluded); masks are now (N, T).
#  * --device; --eval-split test is refused; features are computed only for the rows present in --h8/--meta
#    (pass train+val rows only to keep test sealed).
#  * --directions: also accepts .npz of R2 directions with --directions-meta {name: "all"}.
import argparse, json, math, sys
import numpy as np

try:
    import torch, torch.nn as nn
    from scipy.stats import beta as beta_dist
    from sklearn.metrics import roc_auc_score
    import pandas as pd
except ImportError as e:
    sys.exit(f"missing dependency: {e}. pip install torch scipy scikit-learn pandas")

torch.set_grad_enabled(True)


# ----------------------------------------------------------------------------- downstream
class HFClipDownstream(nn.Module):
    """CLIP vision layers [start:] + pooling. Untested here (no weights offline) -- verify
    that D(h8_cached) reproduces the R3/R4 features before using any output."""
    def __init__(self, model_name, start_layer, pool):
        super().__init__()
        from transformers import CLIPModel
        m = CLIPModel.from_pretrained(model_name, torch_dtype=torch.float32).eval()
        self.layers = m.vision_model.encoder.layers[start_layer:]
        self.post_ln = m.vision_model.post_layernorm
        self.proj = m.visual_projection
        self.pool = pool
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, h, m=None):
        for layer in self.layers:
            out = layer(h, None, None)
            h = out[0] if isinstance(out, (tuple, list)) else out
        if self.pool == "roi_mean":
            x = self.post_ln(h)
            w = m.to(x.dtype).unsqueeze(-1)
            return (x * w).sum(1) / w.sum(1)
        if self.pool == "cls":
            return self.post_ln(h[:, 0])
        if self.pool == "cls_proj":
            return self.proj(self.post_ln(h[:, 0]))
        if self.pool == "patch_mean":
            return self.post_ln(h[:, 1:].mean(1))
        raise ValueError(self.pool)


class SynthDownstream(nn.Module):
    def __init__(self, d, p, n_layers=2, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.proj = nn.Linear(d, p)
        with torch.no_grad():
            self.proj.weight.copy_(torch.randn(p, d, generator=g) / math.sqrt(d))
        self.eval()
        for q in self.parameters():
            q.requires_grad_(False)

    def forward(self, h, m=None):
        h = self.enc(h)
        return self.proj(self.ln(h[:, 1:].mean(1)))


# ----------------------------------------------------------------------------- readouts
class Readout(nn.Module):
    def __init__(self, p, kind, mu, sd, hidden=256):
        super().__init__()
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)
        self.kind = kind
        self.net = nn.Linear(p, 1) if kind == "linear" else nn.Sequential(
            nn.Linear(p, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, z):
        return self.net((z - self.mu) / self.sd).squeeze(-1)


def train_readout(Z, y, kind, wd, seed, mu, sd, steps=400):
    torch.manual_seed(seed)
    r = Readout(Z.shape[1], kind, mu, sd)
    opt = torch.optim.Adam(r.net.parameters(), lr=1e-2 if kind == "linear" else 1e-3)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(steps):
        opt.zero_grad()
        loss = lossf(r(Z), y) + wd * sum((w ** 2).sum() for n, w in r.net.named_parameters() if "weight" in n)
        loss.backward()
        opt.step()
    r.eval()
    for q in r.parameters():
        q.requires_grad_(False)
    return r


def auroc(r, Z, y):
    with torch.no_grad():
        s = r(Z).numpy()
    return roc_auc_score(y.numpy(), s)


# ----------------------------------------------------------------------------- helpers
def edit_mask(N, T, mode, rois=None):
    """(N, T) bool mask of edited tokens. 'roi': per-sample ROI patch tokens (roi index + 1)."""
    m = torch.zeros(N, T, dtype=torch.bool)
    if mode == "all":
        m[:] = True
    elif mode == "patches":
        m[:, 1:] = True
    elif mode == "roi":
        for i, r in enumerate(rois):
            m[i, torch.as_tensor(r, dtype=torch.long) + 1] = True
    else:
        raise ValueError(mode)
    return m


def batches(idx, bs):
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]


DEV = "cpu"


def get_h(H, ix):
    return torch.as_tensor(np.asarray(H[ix], dtype=np.float32), device=DEV)


def features(D, H, idx, bs, mask):
    out = []
    with torch.no_grad():
        for b in batches(idx, bs):
            out.append(D(get_h(H, b), mask[b].to(DEV)).cpu())
    return torch.cat(out)


def mean_gradients(D, readouts, H, idx, mask, bs):
    G = torch.zeros(len(readouts), H.shape[2])
    rd = [r.to(DEV) for r in readouts]
    for b in batches(idx, bs):
        h = get_h(H, b).requires_grad_(True)
        m = mask[b].to(DEV)
        z = D(h, m)
        for k, r in enumerate(rd):
            g, = torch.autograd.grad(r(z).sum(), h, retain_graph=k < len(rd) - 1)
            G[k] += (g * m.unsqueeze(-1).to(g.dtype)).sum(dim=(0, 1)).cpu()
    for r in readouts:
        r.to("cpu")
    return (G / len(idx)).numpy().astype(np.float64)


def orth_basis(vectors):
    A = np.stack(vectors, 1)
    Q, R = np.linalg.qr(A)
    keep = np.abs(np.diag(R)) > 1e-10 * np.abs(np.diag(R)).max()
    return Q[:, keep]


def perp(Q, x):
    return x - Q @ (Q.T @ x)


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def null_stats(c, n):
    """c = cos(r, v_perp); controls' cosines ~ (1+c)/2 ~ Beta((n-1)/2,(n-1)/2) exactly."""
    if not np.isfinite(c):
        return dict(cos=None, percentile=None, p_one_sided=None, z=None, degenerate=True)
    a = (n - 1) / 2
    pct = float(beta_dist.cdf((1 + c) / 2, a, a))
    return dict(cos=c, percentile=100 * pct, p_one_sided=1 - pct, z=c * math.sqrt(n), degenerate=False)


def audit_direction(name, v, built_on, G, meta_r, nuis, d):
    v = v / np.linalg.norm(v)
    fams = [m["family"] for m in meta_r]
    vals = [m["val_auroc"] for m in meta_r]
    anchor_fam = built_on if built_on in ("A", "B") else "all"
    cand = [k for k in range(len(G)) if fams[k] == anchor_fam]
    a = max(cand, key=lambda k: vals[k])
    res = {"built_on": built_on, "anchor": meta_r[a]["name"]}
    for tag, extra in (("gradient_matched", []), ("gradient_and_nuisance_matched", list(nuis.values()))):
        if tag.endswith("nuisance_matched") and not nuis:
            continue
        Q = orth_basis([G[a]] + extra)
        n = d - Q.shape[1]
        vp = perp(Q, v)
        out = {"n_dims": n, "v_perp_norm": float(np.linalg.norm(vp)),
               "cos_v_anchorgrad": cos(v, G[a])}
        if np.linalg.norm(vp) < 1e-6:
            out["note"] = "v lies inside the matched subspace: controls == v, test undefined"
            res[tag] = out
            continue
        # Proposition 1: evaluator = anchor
        out["self_eval_r_norm"] = float(np.linalg.norm(perp(Q, G[a])))
        # per-evaluator tests
        per = {}
        for k in range(len(G)):
            if k == a:
                continue
            per[meta_r[k]["name"]] = dict(family=fams[k], **null_stats(cos(perp(Q, G[k]), vp), n))
        out["per_evaluator"] = per
        same = [s for s in per.values() if s["family"] == anchor_fam and not s["degenerate"]]
        if same:
            out["same_data_rashomon"] = {
                "n_evaluators": len(same),
                "verdict_pass_rate_p05": float(np.mean([s["p_one_sided"] < 0.05 for s in same])),
                "percentile_range": [min(s["percentile"] for s in same), max(s["percentile"] for s in same)],
                "caveat": "same training data as v -> shared sample noise; descriptive only"}
        disj_fam = {"A": "B", "B": "A"}.get(built_on)
        if disj_fam:
            dk = [k for k in range(len(G)) if fams[k] == disj_fam]
            m = np.mean([G[k] / np.linalg.norm(G[k]) for k in dk], 0)
            out["disjoint_consensus"] = dict(evaluator_family=disj_fam, n_readouts=len(dk),
                                             **null_stats(cos(perp(Q, m), vp), n))
            ds = [per[meta_r[k]["name"]] for k in dk]
            out["disjoint_pass_rate_p05"] = float(np.mean([s["p_one_sided"] < 0.05 for s in ds]))
        else:
            out["disjoint_consensus"] = "v built on all train data: no disjoint readouts exist"
        res[tag] = out
    return res


def empirical_check(D, H, idx, mask, v, G, a, k, readouts, alpha, n_ctrl, bs, seed):
    """Sample controls, run the edits through D, compare to first order and to Beta null."""
    rng = np.random.default_rng(seed)
    d = G.shape[1]
    v = v / np.linalg.norm(v)
    Q = orth_basis([G[a]])
    vp = perp(Q, v)
    vpar = v - vp
    dirs = [v]
    for _ in range(n_ctrl):
        w = perp(Q, rng.standard_normal(d))
        dirs.append(vpar + w / np.linalg.norm(w) * np.linalg.norm(vp))
    fk = readouts[k].to(DEV)
    eff = np.zeros(len(dirs))
    with torch.no_grad():
        for b in batches(idx, bs):
            h = get_h(H, b)
            m = mask[b].to(DEV)
            mf = m.unsqueeze(-1).float()
            base = fk(D(h, m))
            for j, u in enumerate(dirs):
                he = h + alpha * mf * torch.as_tensor(u, dtype=torch.float32, device=DEV)
                eff[j] += (fk(D(he, m)) - base).sum().item()
    readouts[k].to("cpu")
    eff /= len(idx)
    pred = alpha * np.array([G[k] @ u for u in dirs])
    ss = ((eff - pred) ** 2).sum(); st = ((eff - eff.mean()) ** 2).sum()
    emp_pct = 100 * np.mean(eff[1:] < eff[0])
    an = null_stats(cos(perp(Q, G[k]), vp), d - Q.shape[1])
    return dict(alpha=alpha, n_controls=n_ctrl, effect_v=float(eff[0]), first_order_v=float(pred[0]),
                r2_first_order=float(1 - ss / st) if st > 0 else None,
                ctrl_mean=float(eff[1:].mean()), ctrl_sd=float(eff[1:].std()),
                empirical_percentile=float(emp_pct), analytic_percentile=an["percentile"])


# ----------------------------------------------------------------------------- data
def make_synthetic(seed=0, N=3000, T=17, d=64, n_videos=60):
    rng = np.random.default_rng(seed)
    c = rng.standard_normal(d); c /= np.linalg.norm(c)
    s = rng.standard_normal(d); s -= (s @ c) * c; s /= np.linalg.norm(s)
    vid = rng.integers(0, n_videos, N)
    voff = rng.standard_normal((n_videos, d)) * 0.5
    y = rng.integers(0, 2, N)
    shortcut = (2 * y - 1) * 0.8 + rng.standard_normal(N)          # label-correlated nuisance
    H = rng.standard_normal((N, T, d)) + voff[vid][:, None, :]
    H[:, 1:, :] += 0.6 * (2 * y - 1)[:, None, None] * c             # real concept on patches
    H[:, 1:, :] += 0.6 * shortcut[:, None, None] * s                # shortcut on patches
    order = rng.permutation(n_videos)
    split = np.array(["train"] * n_videos, dtype=object)
    split[order[40:50]] = "val"; split[order[50:]] = "test"
    fold = np.array([""] * n_videos, dtype=object)
    fold[order[:20]] = "A"; fold[order[20:40]] = "B"
    meta = pd.DataFrame(dict(split=split[vid], video_id=vid, label=y, fold=fold[vid], shortcut=shortcut))
    return H.astype(np.float32), meta, {"concept_c": c, "shortcut_s": s}, {"shortcut_s": s}


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--h8"); ap.add_argument("--meta"); ap.add_argument("--label-col", default="label")
    ap.add_argument("--directions"); ap.add_argument("--directions-meta"); ap.add_argument("--nuisance")
    ap.add_argument("--hf-model", default="openai/clip-vit-base-patch16")
    ap.add_argument("--start-layer", type=int, default=8)
    ap.add_argument("--pool", default="cls_proj", choices=["cls", "cls_proj", "patch_mean", "roi_mean"])
    ap.add_argument("--edit-tokens", default="patches", choices=["patches", "all", "roi"])
    ap.add_argument("--roi-json", help="JSON list (aligned with --h8 rows) of ROI patch indices (0..195) per sample")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--eval-split", default="val")
    ap.add_argument("--eps", type=float, default=0.01, help="val-AUROC tolerance for Rashomon membership")
    ap.add_argument("--n-boot", type=int, default=8)
    ap.add_argument("--wd", default="1e-4,1e-3,1e-2")
    ap.add_argument("--empirical", type=int, default=0, help="N controls for the forward-pass check (0=skip)")
    ap.add_argument("--alpha-frac", type=float, default=0.05, help="alpha as a fraction of median edited-token norm")
    ap.add_argument("--n-random", type=int, default=200, help="random directions for null calibration")
    ap.add_argument("--confounds", default="", help="comma-separated numeric meta columns (e.g. action,box_h,y_center,context) for the Theorem-1 confound decomposition")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="rashomon_audit.json")
    args = ap.parse_args()
    if args.eval_split == "test":
        sys.exit("refusing --eval-split test: the test split stays sealed")
    global DEV
    DEV = args.device
    rng = np.random.default_rng(args.seed)

    user_dirs, user_meta, nuis = {}, {}, {}
    if args.synthetic:
        H, meta, planted, nuis = make_synthetic(args.seed)
        D = SynthDownstream(H.shape[2], 32, seed=args.seed)
        user_dirs = dict(planted); user_meta = {k: "none" for k in planted}
    else:
        H = np.load(args.h8, mmap_mode="r")
        meta = pd.read_csv(args.meta)
        assert len(meta) == H.shape[0], "meta rows must align with h8"
        D = HFClipDownstream(args.hf_model, args.start_layer, args.pool).to(DEV)
        assert "test" not in set(meta.split), "meta contains test rows; pass train+val rows only"
        if args.directions:
            user_dirs = dict(np.load(args.directions))
            user_meta = json.load(open(args.directions_meta)) if args.directions_meta else {}
        if args.nuisance:
            nuis = dict(np.load(args.nuisance))
    N, T, d = H.shape
    rois = json.load(open(args.roi_json)) if args.roi_json else None
    mask = edit_mask(N, T, args.edit_tokens, rois)
    pool_mask = edit_mask(N, T, "roi", rois) if args.pool == "roi_mean" else mask
    if args.pool == "roi_mean":
        assert torch.equal(pool_mask, mask) or args.edit_tokens != "roi"
    y_all = meta[args.label_col].to_numpy().astype(np.float32)

    if "fold" not in meta or meta.loc[meta.split == "train", "fold"].isin(["A", "B"]).mean() < 1:
        vids = meta.loc[meta.split == "train", "video_id"].unique()
        rng.shuffle(vids)
        fA = set(vids[: len(vids) // 2])
        meta["fold"] = np.where(meta.split != "train", "", np.where(meta.video_id.isin(fA), "A", "B"))
        print("[info] built video-level folds A/B inside train")

    tr = np.where(meta.split == "train")[0]
    va = np.where(meta.split == "val")[0]
    ev = np.where(meta.split == args.eval_split)[0]
    print(f"[data] N={N} T={T} d={d} train={len(tr)} val={len(va)} eval({args.eval_split})={len(ev)}")

    # features
    Z = features(D, H, np.arange(N), args.bs, pool_mask)
    Zt = Z[tr]; mu = Zt.mean(0); sd = Zt.std(0) + 1e-6
    Y = torch.as_tensor(y_all)

    # Rashomon set
    wds = [float(x) for x in args.wd.split(",")]
    readouts, meta_r = [], []
    for fam in ("all", "A", "B"):
        rows = tr if fam == "all" else tr[meta.fold.to_numpy()[tr] == fam]
        vids = meta.video_id.to_numpy()[rows]
        uv = np.unique(vids)
        fam_r = []
        for bi in range(args.n_boot if fam == "all" else max(2, args.n_boot // 2)):
            if bi == 0:
                rb = rows
            else:
                pick = rng.choice(uv, len(uv), replace=True)
                rb = np.concatenate([rows[vids == u] for u in pick])
            for kind in ("linear", "mlp"):
                for wd in wds:
                    r = train_readout(Z[rb], Y[rb], kind, wd, args.seed + bi, mu, sd)
                    fam_r.append((r, dict(name=f"{fam}|{kind}|wd{wd}|b{bi}", family=fam, kind=kind,
                                          val_auroc=auroc(r, Z[va], Y[va]))))
        best = max(m["val_auroc"] for _, m in fam_r)
        kept = [(r, m) for r, m in fam_r if m["val_auroc"] >= best - args.eps]
        print(f"[rashomon] family {fam}: trained {len(fam_r)}, best val AUROC {best:.3f}, kept {len(kept)}")
        for r, m in kept:
            readouts.append(r); meta_r.append(m)

    G = mean_gradients(D, readouts, H, ev, mask, args.bs)

    # geometry
    Gn = G / np.linalg.norm(G, axis=1, keepdims=True)
    C = Gn @ Gn.T
    geom = {}
    for fam in ("all", "A", "B"):
        ix = [k for k, m in enumerate(meta_r) if m["family"] == fam]
        if len(ix) > 1:
            cc = C[np.ix_(ix, ix)][np.triu_indices(len(ix), 1)]
            sv = np.linalg.svd(Gn[ix], compute_uv=False) ** 2
            geom[fam] = dict(n=len(ix), cos_median=float(np.median(cc)), cos_min=float(cc.min()),
                             cos_q05=float(np.quantile(cc, 0.05)),
                             effective_rank=float(sv.sum() ** 2 / (sv ** 2).sum()))
    ixA = [k for k, m in enumerate(meta_r) if m["family"] == "A"]
    ixB = [k for k, m in enumerate(meta_r) if m["family"] == "B"]
    geom["cross_fold_cos_median"] = float(np.median(C[np.ix_(ixA, ixB)]))
    kill = geom.get("all", {}).get("cos_median", 0) > 0.9
    print(f"[geometry] {json.dumps(geom, indent=1)}")
    print("[geometry] KILL FLAG: same-data readouts near-identical" if kill
          else "[geometry] readout gradients disagree enough for the test to have power")

    # directions
    def edit_mean(ix):
        acc = []
        for b in batches(ix, 512):
            m = mask[b].numpy()[..., None].astype(np.float32)
            acc.append((np.asarray(H[b], np.float32) * m).sum(1) / m.sum(1))
        return np.concatenate(acc)
    dirs, built = {}, {}
    for f in ("A", "B"):
        ix = tr[meta.fold.to_numpy()[tr] == f]
        E = edit_mean(ix); yy = y_all[ix]
        dirs[f"classmean_{f}"] = E[yy == 1].mean(0) - E[yy == 0].mean(0); built[f"classmean_{f}"] = f
    dirs["random"] = rng.standard_normal(d); built["random"] = "A"
    a_all = max([k for k, m in enumerate(meta_r) if m["family"] == "all"], key=lambda k: meta_r[k]["val_auroc"])
    dirs["anchor_gradient_all"] = G[a_all].copy(); built["anchor_gradient_all"] = "all"
    for k, v in user_dirs.items():
        dirs[k] = np.asarray(v, np.float64); built[k] = user_meta.get(k, "all")
        if built[k] == "none":  # planted synthetic directions: built on no labels; treat as fold-A
            built[k] = "A"

    results = {}
    for name, v in dirs.items():
        results[name] = audit_direction(name, v, built[name], G, meta_r, nuis, d)

    # decodability identity: for mu = class-mean difference (edited-token means) on the EVAL set,
    #   first-order steering effect along mu  = <g_k, mu>   vs   readout margin E[F|1]-E[F|0].
    # If F were linear in h these are identical: mean-difference steering re-measures decoding.
    Ee = edit_mean(ev); ye = y_all[ev]
    mu_ev = (Ee[ye == 1].mean(0) - Ee[ye == 0].mean(0)).astype(np.float64)
    ident = []
    with torch.no_grad():
        for k, r in enumerate(readouts):
            s = r(Z[ev]).numpy()
            margin = float(s[ye == 1].mean() - s[ye == 0].mean())
            ident.append(dict(readout=meta_r[k]["name"], margin=margin,
                              steer_first_order=float(G[k] @ mu_ev), ratio=float(G[k] @ mu_ev) / margin))
    rat = np.array([i["ratio"] for i in ident])
    print(f"[identity] <g_k, mu_eval> / margin_k over {len(rat)} readouts: median={np.median(rat):.3f} "
          f"range=[{rat.min():.3f}, {rat.max():.3f}]  (1.0 = steering along the class mean == decoding)")

    # Theorem 1 (confound replay), regression form. On train rows, regress the edited-token mean m (d-dim)
    # on [1, c, z_1..z_J] by OLS. Exact algebra: raw mean difference M_c = beta_c + sum_j delta_j * beta_j,
    # delta_j = E[z_j|c=1] - E[z_j|c=0]. First-order steering is linear, so for every readout k:
    #   e_k(M_c) = e_k(beta_c) + sum_j delta_j * e_k(beta_j),   e_k(M) = <g_k, M>.
    # beta_c is the confound-adjusted field (valid if c and the z's act additively on m).
    confound_report = None
    if args.confounds:
        cols = [c.strip() for c in args.confounds.split(",") if c.strip()]
        Etr = edit_mean(tr).astype(np.float64)
        c_tr = y_all[tr].astype(np.float64)
        Zc = meta.iloc[tr][cols].to_numpy(np.float64)
        Xd = np.column_stack([np.ones(len(tr)), c_tr, Zc])
        B, *_ = np.linalg.lstsq(Xd, Etr, rcond=None)            # (2+J, d)
        M_raw = Etr[c_tr == 1].mean(0) - Etr[c_tr == 0].mean(0)
        beta_c = B[1]; betas = B[2:]
        deltas = Zc[c_tr == 1].mean(0) - Zc[c_tr == 0].mean(0)
        assert np.allclose(M_raw, beta_c + deltas @ betas, atol=1e-6 * max(1, np.abs(M_raw).max())), "OLS identity failed"
        confound_report = []
        for k, mr in enumerate(meta_r):
            e_raw, e_adj = float(G[k] @ M_raw), float(G[k] @ beta_c)
            terms = {col: float(deltas[j] * (G[k] @ betas[j])) for j, col in enumerate(cols)}
            confound_report.append(dict(readout=mr["name"], e_raw=e_raw, e_adjusted=e_adj,
                                        confound_terms=terms, deltas=dict(zip(cols, map(float, deltas))),
                                        share_confounds=float(sum(terms.values()) / e_raw) if e_raw else None))
        sh = np.array([r["share_confounds"] for r in confound_report], float)
        print(f"[confounds] {cols}: deltas={dict(zip(cols, np.round(deltas, 3)))}")
        print(f"[confounds] share of first-order steering effect replayed from confounds, across readouts: "
              f"median={np.nanmedian(sh):.3f} range=[{np.nanmin(sh):.3f}, {np.nanmax(sh):.3f}]")
        best = max(range(len(meta_r)), key=lambda k: meta_r[k]["val_auroc"])
        r = confound_report[best]
        print(f"[confounds] best readout {r['readout']}: raw={r['e_raw']:.4f} adjusted={r['e_adjusted']:.4f} "
              f"terms={ {c: round(v, 4) for c, v in r['confound_terms'].items()} }")

    # null calibration: many isotropic random directions should give Uniform percentiles
    from scipy.stats import kstest
    cal = []
    for _ in range(args.n_random):
        rr = audit_direction("rand", rng.standard_normal(d), "A", G, meta_r, {}, d)
        cal.append(rr["gradient_matched"]["disjoint_consensus"]["percentile"] / 100)
    if cal:
        ks = kstest(cal, "uniform")
        print(f"[calibration] {len(cal)} random dirs: frac>95th={np.mean(np.array(cal)>0.95):.3f} "
              f"frac<5th={np.mean(np.array(cal)<0.05):.3f} KS p={ks.pvalue:.3g}")

    # empirical forward-pass check
    if args.empirical > 0:
        with torch.no_grad():
            norms = torch.cat([get_h(H, b)[mask[b].to(DEV)].norm(dim=-1).flatten().cpu() for b in batches(ev[:256], args.bs)])
        alpha = args.alpha_frac * float(norms.median())
        aA = max(ixA, key=lambda k: meta_r[k]["val_auroc"])
        kB = max(ixB, key=lambda k: meta_r[k]["val_auroc"])
        for name in ("classmean_A", "random"):
            results[name]["empirical_check"] = empirical_check(
                D, H, ev, mask, dirs[name], G, aA, kB, readouts, alpha, args.empirical, args.bs, args.seed)

    # report
    print("\n================ DIRECTION AUDIT ================")
    for name, r in results.items():
        gm = r["gradient_matched"]
        line = f"{name:24s} built_on={r['built_on']:3s} cos(v,g_anchor)={gm['cos_v_anchorgrad']:+.3f} |v_perp|={gm['v_perp_norm']:.3f}"
        if "note" in gm:
            print(line + "  -> " + gm["note"]); continue
        dc = gm["disjoint_consensus"]
        s = gm.get("same_data_rashomon", {})
        line += f"  self-eval |r|={gm['self_eval_r_norm']:.2e}"
        if isinstance(dc, dict):
            line += f"  DISJOINT pct={dc['percentile']:.1f} p={dc['p_one_sided']:.3g} pass_rate={gm['disjoint_pass_rate_p05']:.2f}"
        if s:
            line += f"  same-data pass_rate={s['verdict_pass_rate_p05']:.2f}"
        print(line)
        if "gradient_and_nuisance_matched" in r:
            gn = r["gradient_and_nuisance_matched"]
            if "note" in gn:
                print(f"{'':24s} +nuisance: {gn['note']}")
            elif isinstance(gn["disjoint_consensus"], dict):
                print(f"{'':24s} +nuisance: DISJOINT pct={gn['disjoint_consensus']['percentile']:.1f} p={gn['disjoint_consensus']['p_one_sided']:.3g}")
        if "empirical_check" in r:
            e = r["empirical_check"]
            print(f"{'':24s} empirical: R2(first order)={e['r2_first_order']:.4f} pct emp={e['empirical_percentile']:.1f} vs analytic={e['analytic_percentile']:.1f}")

    json.dump(dict(args=vars(args), geometry=geom, kill_flag=bool(kill), readouts=meta_r, directions=results,
                   decodability_identity=ident, null_calibration=cal, confound_decomposition=confound_report),
              open(args.out, "w"), indent=1)
    print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()

"""Stage-2 readouts and gate analyses G1-G5 for the LIA-JEPA pilot (pilot.md §2 Day 3-4, §3)."""
import itertools
import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from common import ClusterBootstrap, auroc, ci
from lia import Adapter, Block, PastTokens, horizon_weights, infer
from pie_data import decel_plan, norm_plan


# =========================================================================================== helpers
def ped_subsets(win_train, frac, n_sub, seed):
    """Random subsets of train pedestrians (by pedestrian, each containing both classes)."""
    peds = win_train.groupby("pid")["label"].first()
    if frac >= 1.0:
        return [set(peds.index)]
    rng = np.random.default_rng(seed)
    n = max(2, int(round(frac * len(peds))))
    pos, neg = peds[peds == 1].index.values, peds[peds == 0].index.values
    out = []
    for _ in range(n_sub):
        while True:
            pick = set(rng.choice(peds.index.values, n, replace=False))
            if any(p in pick for p in pos) and any(p in pick for p in neg):
                break
            if n < 2:
                break
        out.append(pick)
    return out


def logreg_fit(Xtr, ytr, Xva=None, yva=None, Cs=(1.0,), max_iter=2000):
    sc = StandardScaler().fit(Xtr)
    best, best_auc = None, -1
    for C in Cs:
        m = LogisticRegression(C=C, max_iter=max_iter).fit(sc.transform(Xtr), ytr)
        a = auroc(yva, m.decision_function(sc.transform(Xva))) if Xva is not None and len(Cs) > 1 else 0
        if a > best_auc:
            best, best_auc = m, a
    return lambda X: best.decision_function(sc.transform(X))


def knn_scores(Xlab, ylab, Xq, k=20, tau=0.07):
    """UnPIE-style weighted kNN (cosine similarity, exp(sim/tau) weights)."""
    A = torch.nn.functional.normalize(torch.as_tensor(Xlab, dtype=torch.float32), dim=1)
    Q = torch.nn.functional.normalize(torch.as_tensor(Xq, dtype=torch.float32), dim=1)
    S = Q @ A.T
    kk = min(k, A.shape[0])
    v, i = S.topk(kk, dim=1)
    w = (v / tau).exp()
    y = torch.as_tensor(ylab, dtype=torch.float32)[i]
    return ((w * y).sum(1) / w.sum(1)).numpy()


def boot_mean_diff(groups, a_list, b_list, y, n, seed=0, metric="auc"):
    """Paired pedestrian-clustered bootstrap of mean-over-runs metric(a) - mean-over-runs metric(b)."""
    cb = ClusterBootstrap(groups, n, seed)
    if metric == "auc":
        f = lambda idx: np.nanmean([auroc(y[idx], s[idx]) for s in a_list]) - (np.nanmean([auroc(y[idx], s[idx]) for s in b_list]) if b_list else 0)
    return cb.run(f)


def boot_stat(groups, fn, n, seed=0):
    return ClusterBootstrap(groups, n, seed).run(fn)


# =========================================================================================== kappa
def fit_kappa(Ztr, Ptr, ytr, Zva, Pva, yva, seed, dev, steps=300, lr=1e-2, wd=1e-4, eval_every=25):
    """kappa: linear on mean-pooled predicted tokens; p = sum_k pi_k sigmoid(kappa(s_k)); BCE; best by val AUC."""
    g = torch.Generator().manual_seed(seed)
    d = Ztr.shape[-1]
    W = (torch.randn(d, generator=g) * 0.01).to(dev).requires_grad_(True)
    b = torch.zeros(1, device=dev, requires_grad=True)
    Zt, Pt, yt = [torch.as_tensor(x, dtype=torch.float32, device=dev) for x in (Ztr, Ptr, ytr)]
    Zv, Pv = [torch.as_tensor(x, dtype=torch.float32, device=dev) for x in (Zva, Pva)]
    mu, sd = Zt.reshape(-1, d).mean(0), Zt.reshape(-1, d).std(0) + 1e-6
    opt = torch.optim.Adam([W, b], lr=lr, weight_decay=wd)
    best = (-1.0, W.detach().clone(), b.detach().clone())
    for t in range(1, steps + 1):
        p = (Pt * torch.sigmoid(((Zt - mu) / sd) @ W + b)).sum(1).clamp(1e-6, 1 - 1e-6)
        loss = F.binary_cross_entropy(p, yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if t % eval_every == 0 or t == steps:
            with torch.no_grad():
                pv = (Pv * torch.sigmoid(((Zv - mu) / sd) @ W + b)).sum(1)
            a = auroc(yva, pv.cpu().numpy())
            if a > best[0]:
                best = (a, W.detach().clone(), b.detach().clone())
    return dict(W=best[1], b=best[2], mu=mu, sd=sd, val_auc=best[0])


def kappa_rho(kp, Z):
    """Per-mode response sigma(kappa(s_k)): Z (M,K,d) -> (M,K)."""
    with torch.no_grad():
        Z = torch.as_tensor(Z, dtype=torch.float32, device=kp["W"].device)
        return torch.sigmoid(((Z - kp["mu"]) / kp["sd"]) @ kp["W"] + kp["b"]).cpu().numpy()


def kappa_p(kp, Z, P):
    return (np.asarray(P) * kappa_rho(kp, Z)).sum(1)


def finetune_posterior(model, kp, tr, va, dev, seed, epochs=30, lr_q=3e-5, lr_k=1e-3, bs=256, patience=6):
    """LIA-kappa-ft: fine-tune Q_phi (low LR) together with kappa. tr/va: dict(ap (M,Tp,8,d), box, Z (M,K,d), y)."""
    import copy

    torch.manual_seed(seed)
    post = copy.deepcopy(model.posterior).to(dev).train()
    W = kp["W"].clone().requires_grad_(True)
    b = kp["b"].clone().requires_grad_(True)
    mu, sd = kp["mu"], kp["sd"]
    opt = torch.optim.AdamW([{"params": post.parameters(), "lr": lr_q}, {"params": [W, b], "lr": lr_k}], weight_decay=1e-4)
    T = {k: torch.as_tensor(v, device=dev, dtype=torch.float32) for k, v in tr.items()}
    V = {k: torch.as_tensor(v, device=dev, dtype=torch.float32) for k, v in va.items()}

    def predict(D, net):
        out = []
        with torch.no_grad():
            for i in range(0, len(D["y"]), 1024):
                lg, _ = net(D["ap"][i : i + 1024], D["box"][i : i + 1024])
                out.append((lg.softmax(-1) * torch.sigmoid(((D["Z"][i : i + 1024] - mu) / sd) @ W + b)).sum(1))
        return torch.cat(out).cpu().numpy()

    post.eval()
    best = (auroc(va["y"], predict(V, post)), copy.deepcopy(post.state_dict()), W.detach().clone(), b.detach().clone())
    bad = 0
    n = len(tr["y"])
    for ep in range(epochs):
        post.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            j = perm[i : i + bs]
            lg, _ = post(T["ap"][j], T["box"][j])
            p = (lg.softmax(-1) * torch.sigmoid(((T["Z"][j] - mu) / sd) @ W + b)).sum(1).clamp(1e-6, 1 - 1e-6)
            loss = F.binary_cross_entropy(p, T["y"][j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        post.eval()
        a = auroc(va["y"], predict(V, post))
        if a > best[0]:
            best, bad = (a, copy.deepcopy(post.state_dict()), W.detach().clone(), b.detach().clone()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    post.load_state_dict(best[1])
    post.eval()
    W.data, b.data = best[2], best[3]
    return lambda D: predict({k: torch.as_tensor(v, device=dev, dtype=torch.float32) for k, v in D.items()}, post)


# =========================================================================================== present heads
class PresentHead(nn.Module):
    """R-present-head: adapter + 2-layer transformer (CLS) on the past segments' tokens + box (+ ego speed token)."""

    def __init__(self, d=384, layers=2, Tp=2, speed=False):
        super().__init__()
        self.adapter = Adapter(1024, d)
        self.past = PastTokens(d, Tp)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.speed = nn.Linear(2 * Tp, d) if speed else None
        self.blocks = nn.ModuleList([Block(d, 6) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, f, box, ego=None):
        x = self.past(self.adapter(f), box)
        toks = [self.cls.expand(x.shape[0], -1, -1), x]
        if self.speed is not None:
            toks.append(self.speed(ego.flatten(1))[:, None])
        x = torch.cat(toks, 1)
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln(x[:, 0]))[:, 0]


def train_classifier(net, Xtr, ytr, Xva, yva, dev, seed, lr=3e-4, wd=0.05, bs=128, epochs=40, patience=6):
    """Generic supervised training with early stopping on val AUC. X* are tuples of tensors on dev."""
    import copy

    torch.manual_seed(seed)
    net = net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    yt = torch.as_tensor(ytr, dtype=torch.float32, device=dev)
    pw = torch.tensor((len(ytr) - ytr.sum()) / max(ytr.sum(), 1), device=dev, dtype=torch.float32)

    def predict(X):
        net.eval()
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(X[0]), 1024):
                out.append(net(*[x[i : i + 1024] for x in X]).float())
        return torch.cat(out).cpu().numpy()

    best, bad = (-1, None), 0
    n = len(ytr)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            j = perm[i : i + bs]
            with torch.autocast("cuda", dtype=torch.float16):
                lg = net(*[x[j] for x in Xtr]).float()
            loss = F.binary_cross_entropy_with_logits(lg, yt[j], pos_weight=pw)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        a = auroc(yva, predict(Xva))
        if a > best[0]:
            best, bad = (a, copy.deepcopy(net.state_dict())), 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best[1])
    return predict, best[0]


class MTP(nn.Module):
    """R-MTP: compact re-implementation of a mode-aware CVAE (Where Will They Go?-style) on box tracks with
    crossing / non-crossing modes; crossing readout = mode probability."""

    def __init__(self, hid=128, z=16, Tf=30):
        super().__init__()
        self.enc = nn.GRU(8, hid, batch_first=True)
        self.fenc = nn.GRU(4, hid, batch_first=True)
        self.mode = nn.Sequential(nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, 2))
        self.prior = nn.Linear(hid + 2, 2 * z)
        self.post = nn.Linear(2 * hid + 2, 2 * z)
        self.dec = nn.Sequential(nn.Linear(hid + z + 2, 256), nn.GELU(), nn.Linear(256, Tf * 4))
        self.z, self.Tf = z, Tf

    def forward(self, obs, fut=None, y=None):
        _, h = self.enc(obs)
        h = h[0]
        logits = self.mode(h)
        if fut is None:
            return logits[:, 1] - logits[:, 0]
        m = F.one_hot(y.long(), 2).float()
        _, hf = self.fenc(fut)
        mp, lp = self.prior(torch.cat([h, m], 1)).chunk(2, 1)
        mq, lq = self.post(torch.cat([h, hf[0], m], 1)).chunk(2, 1)
        zz = mq + torch.randn_like(mq) * (0.5 * lq).exp()
        rec = self.dec(torch.cat([h, zz, m], 1)).reshape(-1, self.Tf, 4)
        kl = 0.5 * (lp - lq + (lq.exp() + (mq - mp) ** 2) / lp.exp() - 1).sum(1).mean()
        return logits, rec, kl


def train_mtp(obs_tr, fut_tr, ytr, obs_va, yva, dev, seed, epochs=60, patience=8, bs=128):
    import copy

    torch.manual_seed(seed)
    net = MTP(Tf=fut_tr.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    O, Fu, Y = [torch.as_tensor(x, dtype=torch.float32, device=dev) for x in (obs_tr, fut_tr, ytr)]
    Ov = torch.as_tensor(obs_va, dtype=torch.float32, device=dev)

    def predict(o):
        net.eval()
        with torch.no_grad():
            return net(torch.as_tensor(o, dtype=torch.float32, device=dev)).cpu().numpy()

    best, bad = (-1, None), 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Y), device=dev)
        for i in range(0, len(Y), bs):
            j = perm[i : i + bs]
            logits, rec, kl = net(O[j], Fu[j], Y[j])
            loss = F.cross_entropy(logits, Y[j].long()) + F.smooth_l1_loss(rec, Fu[j]) + 0.1 * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
        a = auroc(yva, predict(Ov))
        if a > best[0]:
            best, bad = (a, copy.deepcopy(net.state_dict())), 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best[1])
    return predict, best[0]


def param_count(m):
    return sum(p.numel() for p in m.parameters())


# =========================================================================================== context
class Ctx:
    """Holds everything the gate analyses need. Built in the notebook."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def model(self, variant, seed):
        return self.models[(variant, seed)]


def win_arrays(ctx, w):
    past = torch.as_tensor(np.stack(w["past_segs"].values), device=ctx.dev)
    return past


def present_targets(model, ctx, idx):
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(idx), 2048):
            out.append(model.targets(ctx.feats[idx[i : i + 2048]]).float())
    return torch.cat(out)


# =========================================================================================== G1
def gate_g1(ctx):
    cfg, th = ctx.cfg, ctx.cfg["thresholds"]["G1"]
    H = cfg["H"]
    pres, past, fut = ctx.seq["test"]
    groups = ctx.segs["pid"].values[pres]
    w = horizon_weights(H, cfg["stage1"]["h_decay"]).numpy()
    E = {k: [] for k in ("model_null", "model_logged", "copy_last", "cv_spec", "cv_h")}
    probe_rows = []
    probe_scores = {}
    trp, trpa, trf = ctx.seq["train"]
    rng = np.random.default_rng(0)
    sub = rng.choice(len(trp), min(len(trp), cfg["probe_max_train"]), replace=False)
    for seed in cfg["seeds"]:
        m = ctx.model("full", seed)
        P = torch.as_tensor(past, device=ctx.dev)
        Fu = torch.as_tensor(fut, device=ctx.dev)
        r_null = infer(m, ctx.feats, ctx.box, P, None, Fu, want=("pi", "err", "hpooled"))
        r_log = infer(m, ctx.feats, ctx.box, P, ctx.plan_norm[P[:, -1]], Fu, want=("err",))
        E["model_null"].append(r_null["err"].min(1))  # M,H (best mode per horizon step)
        E["model_logged"].append(r_log["err"].min(1))
        s_t = present_targets(m, ctx, P[:, -1])  # M,8,d
        s_tm1 = present_targets(m, ctx, P[:, -2])
        cl, cs, ch = [], [], []
        for h in range(H):
            tg = present_targets(m, ctx, Fu[:, h])
            cl.append((s_t - tg).abs().mean((-1, -2)).cpu().numpy())
            cs.append((2 * s_t - s_tm1 - tg).abs().mean((-1, -2)).cpu().numpy())
            ch.append((s_t + (h + 1) * (s_t - s_tm1) - tg).abs().mean((-1, -2)).cpu().numpy())
        E["copy_last"].append(np.stack(cl, 1)); E["cv_spec"].append(np.stack(cs, 1)); E["cv_h"].append(np.stack(ch, 1))
        # ---- probes: predicted future (mode argmax pi) vs present latent
        Ptr = torch.as_tensor(trpa[sub], device=ctx.dev)
        Ftr = torch.as_tensor(trf[sub], device=ctx.dev)
        r_tr = infer(m, ctx.feats, ctx.box, Ptr, None, Ftr, want=("pi", "hpooled", "err"))
        pres_tr = present_targets(m, ctx, Ptr[:, -1]).mean(1).cpu().numpy()
        pres_te = s_t.mean(1).cpu().numpy()
        for h in range(H):
            ytr_w = ctx.segs["walk_end"].values[trf[sub, h]]
            yte_w = ctx.segs["walk_end"].values[fut[:, h]]
            dtr = disp(ctx, trpa[sub, -1], trf[sub, h]); dte = disp(ctx, past[:, -1], fut[:, h])
            for sel in ("argmax_pi", "oracle"):
                ktr = r_tr["pi"].argmax(1) if sel == "argmax_pi" else r_tr["err"][:, :, h].argmin(1)
                kte = r_null["pi"].argmax(1) if sel == "argmax_pi" else r_null["err"][:, :, h].argmin(1)
                Xtr = r_tr["hpooled"][np.arange(len(ktr)), ktr, h].astype(np.float32)
                Xte = r_null["hpooled"][np.arange(len(kte)), kte, h].astype(np.float32)
                f = logreg_fit(Xtr, ytr_w)
                s_pred = f(Xte)
                probe_scores[(seed, h, sel)] = s_pred
                rd = Ridge(1.0).fit(Xtr, dtr)
                probe_rows.append(dict(seed=seed, h=h + 1, input=f"predicted_{sel}", walk_auroc=auroc(yte_w, s_pred), disp_r2=r2(dte, rd.predict(Xte))))
            f = logreg_fit(pres_tr, ytr_w)
            s_pres = f(pres_te)
            probe_scores[(seed, h, "present")] = s_pres
            rd = Ridge(1.0).fit(pres_tr, dtr)
            probe_rows.append(dict(seed=seed, h=h + 1, input="present_latent", walk_auroc=auroc(yte_w, s_pres), disp_r2=r2(dte, rd.predict(pres_te))))
    E = {k: np.mean(v, 0) for k, v in E.items()}  # seed-averaged per-sample errors (M,H)
    rows = []
    nb = cfg["n_boot"]
    cb = ClusterBootstrap(groups, nb, 1)
    for h in range(H):
        for k in E:
            mdiff = cb.run(lambda idx: E["copy_last"][idx, h].mean() - E[k][idx, h].mean())
            rat = cb.run(lambda idx: E[k][idx, h].mean() / E["copy_last"][idx, h].mean())
            rows.append(dict(h=h + 1, method=k, err=E[k][:, h].mean(), ratio_vs_copy=E[k][:, h].mean() / E["copy_last"][:, h].mean(),
                             ratio_ci_lo=ci(rat)[0], ratio_ci_hi=ci(rat)[1], diff_copy_minus=E["copy_last"][:, h].mean() - E[k][:, h].mean(),
                             diff_ci_lo=ci(mdiff)[0], diff_ci_hi=ci(mdiff)[1], n=len(groups)))
    g1 = pd.DataFrame(rows)
    pr = pd.DataFrame(probe_rows)
    # probe gate at h = H: predicted (argmax pi) vs present walking AUROC, paired, mean over seeds
    yH = ctx.segs["walk_end"].values[fut[:, H - 1]]
    a_list = [probe_scores[(s, H - 1, "argmax_pi")] for s in cfg["seeds"]]
    b_list = [probe_scores[(s, H - 1, "present")] for s in cfg["seeds"]]
    d = boot_mean_diff(groups, a_list, b_list, yH, nb, 2)
    dpt = np.mean([auroc(yH, a) for a in a_list]) - np.mean([auroc(yH, b) for b in b_list])
    probe_sum = dict(h=H, walk_auc_pred=np.mean([auroc(yH, a) for a in a_list]), walk_auc_present=np.mean([auroc(yH, b) for b in b_list]),
                     diff=dpt, ci_lo=ci(d)[0], ci_hi=ci(d)[1])
    pr = pd.concat([pr, pd.DataFrame([dict(seed="mean", h=H, input="GATE pred-minus-present", walk_auroc=dpt, disp_r2=np.nan, ci_lo=ci(d)[0], ci_hi=ci(d)[1])])], ignore_index=True)
    mn = g1[g1["method"] == "model_null"]
    cond_err = all(((1 - r.ratio_vs_copy) >= th["min_rel_reduction"]) and r.diff_ci_lo > 0 for r in mn[mn["h"] >= th["from_h"]].itertuples())
    cond_probe = probe_sum["diff"] >= th["probe_auc_gain"] and probe_sum["ci_lo"] > 0
    res = dict(pass_=bool(cond_err and cond_probe), cond_err=bool(cond_err), cond_probe=bool(cond_probe), probe=probe_sum,
               ratios={int(r.h): float(r.ratio_vs_copy) for r in mn.itertuples()})
    return g1, pr, res


def disp(ctx, pres_ids, fut_ids):
    b0 = ctx.seg_boxes_raw[pres_ids, -1]
    b1 = ctx.seg_boxes_raw[fut_ids, -1]
    h0 = np.maximum(b0[:, 3] - b0[:, 1], 1.0)
    c0 = np.stack([(b0[:, 0] + b0[:, 2]) / 2, (b0[:, 1] + b0[:, 3]) / 2], 1)
    c1 = np.stack([(b1[:, 0] + b1[:, 2]) / 2, (b1[:, 1] + b1[:, 3]) / 2], 1)
    return (c1 - c0) / h0[:, None]


def r2(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(1 - ((y - p) ** 2).sum() / max(((y - y.mean(0)) ** 2).sum(), 1e-12))


# =========================================================================================== window features
def window_feats(ctx, variant, seed, w, plan="null"):
    """pi, pooled futures (M,K,d), h_Q for windows w under plan: 'null' | 'logged' | ndarray (M,H,2) raw."""
    m = ctx.model(variant, seed)
    P = win_arrays(ctx, w)
    if isinstance(plan, str) and plan == "null":
        pl = None
    elif isinstance(plan, str) and plan == "logged":
        pl = ctx.plan_norm[P[:, -1]]
    else:
        pl = torch.as_tensor(norm_plan(plan), device=ctx.dev)
    return infer(m, ctx.feats, ctx.box, P, pl, want=("pi", "pooled", "hq"))


# =========================================================================================== G3
def gate_g3(ctx):
    cfg, th = ctx.cfg, ctx.cfg["thresholds"]["G3"]
    W = ctx.win
    tr, va, te = W[W.split == "train"], W[W.split == "val"], W[W.split == "test"]
    yte, groups = te["label"].values, te["pid"].values
    subs = ped_subsets(tr, cfg["g3_label_frac"], cfg["n_label_subsets"], 101)
    rows, usage_rows, knn_rows = [], [], []
    s_best, s_map, s_knn = [], [], []
    walk_best, walk_map = [], []
    for seed in cfg["seeds"]:
        f_tr, f_va, f_te = (window_feats(ctx, "full", seed, x) for x in (tr, va, te))
        K = f_te["pi"].shape[1]
        aucs_va = [auroc(va["label"].values, f_va["pi"][:, k]) for k in range(K)]
        kb = int(np.nanargmax(aucs_va))
        s_best.append(f_te["pi"][:, kb])
        rows.append(dict(seed=seed, method="best_mode_pi", subset=-1, mode=kb, val_auc=aucs_va[kb], test_auc=auroc(yte, f_te["pi"][:, kb])))
        kw = int(np.nanargmax([auroc(va["walk"].values, f_va["pi"][:, k]) for k in range(K)]))
        walk_best.append(f_te["pi"][:, kw])
        rows.append(dict(seed=seed, method="walking_best_mode_pi", subset=-1, mode=kw, val_auc=np.nan, test_auc=auroc(te["walk"].values, f_te["pi"][:, kw])))
        for si, S in enumerate(subs):
            msk = tr["pid"].isin(S).values
            lp = lambda f: np.log(f["pi"] + 1e-6)
            fn = logreg_fit(lp(f_tr)[msk], tr["label"].values[msk])
            s = fn(lp(f_te)); s_map.append(s)
            rows.append(dict(seed=seed, method="logistic_pi_1pct", subset=si, mode=-1, val_auc=np.nan, test_auc=auroc(yte, s)))
            if len(np.unique(tr["walk"].values[msk])) == 2:
                fw = logreg_fit(lp(f_tr)[msk], tr["walk"].values[msk])
                sw = fw(lp(f_te)); walk_map.append(sw)
                rows.append(dict(seed=seed, method="walking_logistic_pi_1pct", subset=si, mode=-1, val_auc=np.nan, test_auc=auroc(te["walk"].values, sw)))
        u = np.bincount(f_te["pi"].argmax(1), minlength=K) / len(te)
        # WTA assignments on test segment sequences
        pres, past, fut = ctx.seq["test"]
        r = infer(ctx.model("full", seed), ctx.feats, ctx.box, torch.as_tensor(past, device=ctx.dev), ctx.plan_norm[torch.as_tensor(past[:, -1], device=ctx.dev)],
                  torch.as_tensor(fut, device=ctx.dev), want=("err",))
        wh = horizon_weights(cfg["H"], cfg["stage1"]["h_decay"]).numpy()
        uk = np.bincount((r["err"] * wh).sum(-1).argmin(1), minlength=K) / len(pres)
        for k in range(K):
            usage_rows.append(dict(seed=seed, mode=k, usage_argmax_pi_test_windows=u[k], usage_wta_test_segments=uk[k]))
    # kNN control on present frozen V-JEPA tokens, same 1% subsets
    Xtr = ctx.feats_np[tr["present_seg"].values].reshape(len(tr), -1).astype(np.float32)
    Xte = ctx.feats_np[te["present_seg"].values].reshape(len(te), -1).astype(np.float32)
    for si, S in enumerate(subs):
        msk = tr["pid"].isin(S).values
        s = knn_scores(Xtr[msk], tr["label"].values[msk], Xte, k=cfg["knn_k"], tau=cfg["knn_tau"])
        s_knn.append(s)
        knn_rows.append(dict(subset=si, n_ped=len(S), n_windows=int(msk.sum()), test_auc=auroc(yte, s)))
    nb = cfg["n_boot"]
    cb = ClusterBootstrap(groups, nb, 3)
    d_best = cb.run(lambda i: np.nanmean([auroc(yte[i], s[i]) for s in s_best]))
    d_map = cb.run(lambda i: np.nanmean([auroc(yte[i], s[i]) for s in s_map]))
    d_diff = cb.run(lambda i: np.nanmean([auroc(yte[i], s[i]) for s in s_map]) - np.nanmean([auroc(yte[i], s[i]) for s in s_knn]))
    A_best = np.nanmean([auroc(yte, s) for s in s_best]); A_map = np.nanmean([auroc(yte, s) for s in s_map]); A_knn = np.nanmean([auroc(yte, s) for s in s_knn])
    summ = dict(auc_best_mode=A_best, ci_best=ci(d_best), auc_logistic_1pct=A_map, ci_map=ci(d_map), auc_knn=A_knn,
                diff_map_minus_knn=A_map - A_knn, ci_diff=ci(d_diff),
                walk_auc_best_mode=np.nanmean([auroc(te["walk"].values, s) for s in walk_best]),
                walk_auc_logistic=np.nanmean([auroc(te["walk"].values, s) for s in walk_map]) if walk_map else np.nan)
    c_i = A_best >= th["best_mode_auc"] and ci(d_best)[0] > th["ci_lo"]
    c_ii = A_map >= th["logistic_auc"] and ci(d_map)[0] > th["ci_lo"]
    thr_pass = c_i or c_ii
    knn_pass = (A_map - A_knn) >= th["beat_knn_by"] and ci(d_diff)[0] > 0
    usage = pd.DataFrame(usage_rows)
    dead = bool((usage.groupby("seed")["usage_wta_test_segments"].min() <= cfg["active_usage"]).any())
    status = "pass" if (thr_pass and knn_pass) else ("fail (feature-level)" if thr_pass else "fail")
    res = dict(pass_=bool(thr_pass and knn_pass), status=status, cond_i=bool(c_i), cond_ii=bool(c_ii), beats_knn=bool(knn_pass), dead_modes=dead, **summ)
    summary_rows = pd.DataFrame([dict(seed="mean", method=k, test_auc=v if not isinstance(v, tuple) else np.nan,
                                      ci_lo=v[0] if isinstance(v, tuple) else np.nan, ci_hi=v[1] if isinstance(v, tuple) else np.nan)
                                 for k, v in summ.items()])
    return pd.concat([pd.DataFrame(rows), summary_rows], ignore_index=True), usage, pd.DataFrame(knn_rows), res


# =========================================================================================== G2
def window_box_tracks(ctx, w):
    """R-MTP inputs: raw observed boxes (16) + deltas -> (M,16,8); future 30 boxes relative to last obs."""
    obs = ctx.win_obs_boxes[w.index.values]  # M,16,4
    fut = ctx.win_fut_boxes[w.index.values]  # M,30,4
    sc = np.array([1920, 1080, 1920, 1080], np.float32)
    o = obs / sc
    d = np.diff(o, axis=1, prepend=o[:, :1]) * 10
    f = (fut - obs[:, -1:]) / sc * 10
    return np.concatenate([o, d], -1).astype(np.float32), f.astype(np.float32)


def gate_g2(ctx, log=print):
    cfg, th = ctx.cfg, ctx.cfg["thresholds"]["G2"]
    W, PM = ctx.win, ctx.win_pm
    tr, va, te = W[W.split == "train"], W[W.split == "val"], W[W.split == "test"]
    yva, yte, ypm = va["label"].values, te["label"].values, PM["label"].values
    fracs = {"100%": ped_subsets(tr, 1.0, 1, 0), "10%": ped_subsets(tr, cfg["g2_low_frac"], cfg["n_label_subsets"], 202)}
    dev = ctx.dev
    rows = []
    scores = {}  # (model, frac) -> list of (test_scores, pm_scores)
    kappas = {}  # (variant, seed, frac, subset) -> kappa (used by G4/G5)

    def add(model, frac, si, seed, s_te, s_pm, val_auc, extra=None):
        scores.setdefault((model, frac), []).append((s_te, s_pm))
        rows.append(dict(model=model, fraction=frac, subset=si, seed=seed, val_auc=val_auc, test_auc=auroc(yte, s_te), test_auc_phase_matched=auroc(ypm, s_pm), **(extra or {})))

    def T(x):
        return torch.as_tensor(x, device=dev)

    def seg_inputs(w):
        P = win_arrays(ctx, w)
        return ctx.feats[P], ctx.box[P], torch.as_tensor(ctx.past_ego[w["present_seg"].values] / np.array([10.0, 2.0], np.float32), device=dev)

    Xtr_all, Xva, Xte, Xpm = seg_inputs(tr), seg_inputs(va), seg_inputs(te), seg_inputs(PM)
    lin = lambda w: np.concatenate([ctx.feats_np[w["present_seg"].values].reshape(len(w), -1).astype(np.float32), ctx.boxfeat[w["present_seg"].values]], 1)
    Ltr, Lva, Lte, Lpm = lin(tr), lin(va), lin(te), lin(PM)
    Btr, Ftr = window_box_tracks(ctx, tr); Bva, _ = window_box_tracks(ctx, va); Bte, _ = window_box_tracks(ctx, te); Bpm, _ = window_box_tracks(ctx, PM)
    # LIA features per seed (train: logged plan; eval: null plan)
    lia = {}
    for variant in ("full", "K1", "add"):
        for seed in cfg["seeds"]:
            lia[(variant, seed)] = dict(tr=window_feats(ctx, variant, seed, tr, "logged"), va=window_feats(ctx, variant, seed, va), te=window_feats(ctx, variant, seed, te), pm=window_feats(ctx, variant, seed, PM))
    n_head = param_count(PresentHead()); m0 = ctx.model("full", cfg["seeds"][0])
    n_lia = param_count(m0.adapter) + param_count(m0.posterior) + m0.d + 1
    ctx.param_counts = dict(R_present_head=n_head, R_present_head_speed=param_count(PresentHead(speed=True)), LIA_adapter_posterior_kappa=n_lia)
    for frac, subs in fracs.items():
        for si, S in enumerate(subs):
            msk = tr["pid"].isin(S).values
            ytr = tr["label"].values[msk]
            log(f"[G2] fraction {frac} subset {si}: {msk.sum()} train windows, {len(S)} pedestrians")
            # R-present-lin (deterministic -> fitted once, replicated over seeds)
            f = logreg_fit(Ltr[msk], ytr, Lva, yva, Cs=cfg["lin_Cs"])
            for seed in cfg["seeds"]:
                add("R-present-lin", frac, si, seed, f(Lte), f(Lpm), auroc(yva, f(Lva)))
            for seed in cfg["seeds"]:
                Xtr = tuple(x[T(np.where(msk)[0])] for x in Xtr_all)
                # R-present-head / +speed
                for name, speed in (("R-present-head", False), ("R-present-head+speed", True)):
                    net = PresentHead(speed=speed)
                    ins = (lambda X: X if speed else X[:2])
                    pred, va_auc = train_classifier(net, ins(Xtr), ytr, ins(Xva), yva, dev, seed)
                    add(name, frac, si, seed, pred(ins(Xte)), pred(ins(Xpm)), va_auc)
                # R-MTP
                pred, va_auc = train_mtp(Btr[msk], Ftr[msk], ytr, Bva, yva, dev, seed)
                add("R-MTP", frac, si, seed, pred(Bte), pred(Bpm), va_auc)
                # LIA-kappa, LIA-kappa-ft, LIA-K1-kappa (+ M-add kappa for G5)
                for variant, name in (("full", "LIA-κ"), ("K1", "LIA-K1-κ"), ("add", "LIA-add-κ")):
                    L = lia[(variant, seed)]
                    kp = fit_kappa(L["tr"]["pooled"][msk], L["tr"]["pi"][msk], ytr, L["va"]["pooled"], L["va"]["pi"], yva, seed, dev,
                                   steps=cfg["kappa_steps"], eval_every=cfg["kappa_eval_every"])
                    kappas[(variant, seed, frac, si)] = kp
                    if variant != "add":
                        add(name, frac, si, seed, kappa_p(kp, L["te"]["pooled"], L["te"]["pi"]), kappa_p(kp, L["pm"]["pooled"], L["pm"]["pi"]), kp["val_auc"])
                    if variant == "full":
                        m = ctx.model("full", seed)
                        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                            aps = {k: m.encode_past(X[0]).float() for k, X in (("tr", Xtr), ("va", Xva), ("te", Xte), ("pm", Xpm))}
                        D = lambda k, Lk, X, y: dict(ap=aps[k], box=X[1], Z=Lk["pooled"], y=y)
                        fpred = finetune_posterior(m, kp, D("tr", dict(pooled=L["tr"]["pooled"][msk]), Xtr, ytr), D("va", L["va"], Xva, yva), dev, seed)
                        add("LIA-κ-ft", frac, si, seed, fpred(D("te", L["te"], Xte, yte)), fpred(D("pm", L["pm"], Xpm, ypm)), np.nan)
    res_df = pd.DataFrame(rows)
    # summary with paired CIs vs R-present-head
    nb = cfg["n_boot"]
    summ = []
    for frac in fracs:
        ref = [s[0] for s in scores[("R-present-head", frac)]]
        for (model, fr), lst in scores.items():
            if fr != frac:
                continue
            a = [s[0] for s in lst]
            d = boot_mean_diff(te["pid"].values, a, ref, yte, nb, 4)
            apm = [s[1] for s in lst]; rpm = [s[1] for s in scores[("R-present-head", frac)]]
            summ.append(dict(model=model, fraction=frac, n_runs=len(a), test_auc=np.nanmean([auroc(yte, s) for s in a]),
                             test_auc_phase_matched=np.nanmean([auroc(ypm, s) for s in apm]),
                             diff_vs_present_head=np.nanmean([auroc(yte, s) for s in a]) - np.nanmean([auroc(yte, s) for s in ref]),
                             diff_ci_lo=ci(d)[0], diff_ci_hi=ci(d)[1],
                             diff_pm_vs_present_head=np.nanmean([auroc(ypm, s) for s in apm]) - np.nanmean([auroc(ypm, s) for s in rpm])))
    summ = pd.DataFrame(summ)
    S = lambda m, f: summ[(summ.model == m) & (summ.fraction == f)].iloc[0]
    out = {}
    for cand in ("LIA-κ", "LIA-κ-ft"):
        c100 = S(cand, "100%").diff_vs_present_head >= -th["noninferiority_margin"]
        c10 = S(cand, "10%").diff_vs_present_head >= th["low_label_gain"] and S(cand, "10%").diff_ci_lo > 0
        cK1 = any(S(cand, f).test_auc > S("LIA-K1-κ", f).test_auc for f in fracs)
        mtp_le = all(S(cand, f).test_auc <= S("R-MTP", f).test_auc for f in fracs)
        out[cand] = dict(noninferior_100=bool(c100), gain_10=bool(c10), beats_K1=bool(cK1), le_mtp_both=bool(mtp_le), pass_=bool(c100 and c10 and cK1 and not mtp_le))
    res = dict(pass_=any(v["pass_"] for v in out.values()), per_candidate=out, param_counts=ctx.param_counts)
    ctx.kappas, ctx.lia_win = kappas, lia
    return pd.concat([res_df, summ.assign(seed="mean")], ignore_index=True), res


# =========================================================================================== G4
def gate_g4(ctx):
    cfg, th = ctx.cfg, ctx.cfg["thresholds"]["G4"]
    pres, past, fut = ctx.seq["test"]
    groups = ctx.segs["pid"].values[pres]
    wh = horizon_weights(cfg["H"], cfg["stage1"]["h_decay"]).numpy()
    P, Fu = torch.as_tensor(past, device=ctx.dev), torch.as_tensor(fut, device=ctx.dev)
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(pres))
    same = groups[perm] == groups
    for _ in range(20):  # re-draw collisions so the shuffled plan comes from another track
        if not same.any():
            break
        idx = np.where(same)[0]
        perm[idx] = rng.permutation(perm[idx]) if len(idx) > 1 else rng.integers(0, len(pres), 1)
        same = groups[perm] == groups
    pl_log = ctx.plan_norm[P[:, -1]]
    pl_shuf = pl_log[torch.as_tensor(perm, device=ctx.dev)]
    E = {k: [] for k in ("full_logged", "full_shuffled", "full_null", "noego")}
    for seed in cfg["seeds"]:
        m = ctx.model("full", seed)
        for k, pl in (("full_logged", pl_log), ("full_shuffled", pl_shuf), ("full_null", None)):
            E[k].append((infer(m, ctx.feats, ctx.box, P, pl, Fu, want=("err",))["err"] * wh).sum(-1).min(1))
        E["noego"].append((infer(ctx.model("noego", seed), ctx.feats, ctx.box, P, None, Fu, want=("err",))["err"] * wh).sum(-1).min(1))
    E = {k: np.mean(v, 0) for k, v in E.items()}
    nb = cfg["n_boot"]
    cb = ClusterBootstrap(groups, nb, 5)
    rows = []
    for name, a, b in (("shuffled_minus_logged", "full_shuffled", "full_logged"), ("noego_minus_full_logged", "noego", "full_logged"),
                       ("plan_gain_Ga_null_minus_logged", "full_null", "full_logged"), ("noego_minus_full_null", "noego", "full_null")):
        d = cb.run(lambda i: E[a][i].mean() - E[b][i].mean())
        rows.append(dict(comparison=name, mean_a=E[a].mean(), mean_b=E[b].mean(), diff=E[a].mean() - E[b].mean(), ci_lo=ci(d)[0], ci_hi=ci(d)[1], n=len(groups)))
    ego = pd.DataFrame(rows)
    c1 = ego.iloc[0].ci_lo > 0 and ego.iloc[1].ci_lo > 0
    gain = ego[ego.comparison == "plan_gain_Ga_null_minus_logged"].copy()
    # ---- (2) counterfactual direction on test windows with a moving ego (kappa from LIA-kappa, 100% labels)
    W = ctx.win
    te = W[W.split == "test"]
    v0 = ctx.v0[te["present_seg"].values]
    mv = te[v0 > cfg["moving_speed"]]
    v0m = ctx.v0[mv["present_seg"].values]
    diffs, cf_rows = [], []
    for seed in cfg["seeds"]:
        kp = ctx.kappas[("full", seed, "100%", 0)]
        fy = window_feats(ctx, "full", seed, mv, decel_plan(v0m, cfg["yield_decel"], cfg["H"]))
        fm = window_feats(ctx, "full", seed, mv, decel_plan(v0m, 0.0, cfg["H"]))
        py, pm = kappa_p(kp, fy["pooled"], fy["pi"]), kappa_p(kp, fm["pooled"], fm["pi"])
        diffs.append(py - pm)
        cf_rows.append(dict(seed=seed, n_windows=len(mv), share_windows_yield_gt_maintain=float((py > pm).mean()), median_diff=float(np.median(py - pm))))
    dd = np.mean(diffs, 0)
    dfp = pd.DataFrame(dict(pid=mv["pid"].values, d=dd)).groupby("pid")["d"].mean()
    share = float((dfp > 0).mean())
    cbp = ClusterBootstrap(dfp.index.values, nb, 6)
    dv = dfp.values
    sh = cbp.run(lambda i: (dv[i] > 0).mean())
    cf = pd.concat([pd.DataFrame(cf_rows), pd.DataFrame([dict(seed="mean", n_windows=len(mv), n_pedestrians=len(dfp), share_ped_yield_gt_maintain=share,
                                                               share_ci_lo=ci(sh)[0], share_ci_hi=ci(sh)[1], median_diff=float(np.median(dd)))])], ignore_index=True)
    c2 = share >= th["cf_share"] and ci(sh)[0] > 0.5
    # ---- (3) posterior free of ego: probe h_Q -> ego decelerating in the past window
    trp, trpa, _ = ctx.seq["train"]
    sub = np.random.default_rng(0).choice(len(trp), min(len(trp), cfg["probe_max_train"]), replace=False)
    ytr = (ctx.dec_past[trp[sub]] < cfg["decel_thr"]).astype(int)
    yte = (ctx.dec_past[pres] < cfg["decel_thr"]).astype(int)
    pr_rows, sc = [], {}
    for variant in ("full", "noego"):
        for seed in cfg["seeds"]:
            m = ctx.model(variant, seed)
            htr = infer(m, ctx.feats, ctx.box, torch.as_tensor(trpa[sub], device=ctx.dev), want=("hq",))["hq"]
            hte = infer(m, ctx.feats, ctx.box, P, want=("hq",))["hq"]
            s = logreg_fit(htr, ytr)(hte)
            sc[(variant, seed)] = s
            pr_rows.append(dict(variant=variant, seed=seed, auroc_ego_decel=auroc(yte, s), pos_rate_test=yte.mean()))
    d = boot_mean_diff(groups, [sc[("noego", s)] for s in cfg["seeds"]], [sc[("full", s)] for s in cfg["seeds"]], yte, nb, 8)
    pr = pd.DataFrame(pr_rows)
    pr = pd.concat([pr, pd.DataFrame([dict(variant="noego_minus_full", seed="mean", auroc_ego_decel=pr[pr.variant == "noego"].auroc_ego_decel.mean() - pr[pr.variant == "full"].auroc_ego_decel.mean(), ci_lo=ci(d)[0], ci_hi=ci(d)[1])])], ignore_index=True)
    res = dict(pass_=bool(c1 and c2), uses_plan=bool(c1), cf_direction=bool(c2), cf_share=share, cf_share_ci=ci(sh),
               posterior_probe_full=float(pr[pr.variant == "full"].auroc_ego_decel.mean()), posterior_probe_noego=float(pr[pr.variant == "noego"].auroc_ego_decel.mean()),
               Ga=float(gain.iloc[0]["diff"]), Ga_ci=(float(gain.iloc[0].ci_lo), float(gain.iloc[0].ci_hi)))
    return ego, cf, pr, gain, res


# =========================================================================================== G5
def gate_g5(ctx, log=print):
    cfg, th = ctx.cfg, ctx.cfg["thresholds"]["G5"]
    W = ctx.win
    tr, va, te = W[W.split == "train"], W[W.split == "val"], W[W.split == "test"]
    mv = te[ctx.v0[te["present_seg"].values] > cfg["moving_speed"]]
    v0m = ctx.v0[mv["present_seg"].values]
    decels = cfg["g5_decels"]
    nb = cfg["n_boot"]
    curve_rows, het_rows = [], []
    sd_obs = {"full": [], "add": []}
    sd_null = {"full": [], "add": []}
    pair_ok = {"full": [], "add": []}
    rng = np.random.default_rng(55)
    perms = [rng.permutation(len(tr)) for _ in range(cfg["g5_null_perms"])]
    yva, ytr = va["label"].values, tr["label"].values
    Ptr = win_arrays(ctx, tr)
    for variant in ("full", "add"):
        for seed in cfg["seeds"]:
            m = ctx.model(variant, seed)
            L = ctx.lia_win[(variant, seed)]
            kp = ctx.kappas[(variant, seed, "100%", 0)]
            Zd = {d: window_feats(ctx, variant, seed, mv, decel_plan(v0m, d, cfg["H"])) for d in decels}
            pi = Zd[decels[0]]["pi"]
            K = pi.shape[1]
            usage = np.bincount(pi.argmax(1), minlength=K) / len(mv)
            active = [k for k in range(K) if usage[k] > cfg["active_usage"]]

            def slopes_from(kp_):
                r0, r3 = kappa_rho(kp_, Zd[decels[0]]["pooled"]), kappa_rho(kp_, Zd[decels[-1]]["pooled"])
                per = pd.DataFrame(r3 - r0).groupby(mv["pid"].values).mean()
                return per  # (n_ped, K)

            per = slopes_from(kp)
            sl = per.mean(0).values
            for d in decels:
                rho = kappa_rho(kp, Zd[d]["pooled"])
                for k in range(K):
                    curve_rows.append(dict(model=variant, seed=seed, type=k, usage=usage[k], active=k in active, decel=d, rho_mean=float(rho[:, k].mean()),
                                           p_cross_marginal_over_types=float((pi * rho).sum(1).mean())))
            sdo = float(np.std(sl[active])) if len(active) >= 2 else 0.0
            # null: kappa refits with plans permuted across tracks
            nulls = []
            base_plan = ctx.plan_norm[Ptr[:, -1]]
            for pp in perms:
                Zp = infer(m, ctx.feats, ctx.box, Ptr, base_plan[torch.as_tensor(pp, device=ctx.dev)], want=("pi", "pooled"))
                kpn = fit_kappa(Zp["pooled"], Zp["pi"], ytr, L["va"]["pooled"], L["va"]["pi"], yva, seed, ctx.dev,
                                steps=cfg["kappa_steps"], eval_every=cfg["kappa_eval_every"])
                sln = slopes_from(kpn).mean(0).values
                nulls.append(float(np.std(sln[active])) if len(active) >= 2 else 0.0)
            sd_obs[variant].append(sdo)
            sd_null[variant].append(nulls)
            # pairwise slope differences with pedestrian-bootstrap CIs
            sig_pairs = []
            pv = per.values
            cbp = ClusterBootstrap(per.index.values, nb, 9)
            for k, l in itertools.combinations(active, 2):
                dk = cbp.run(lambda i: pv[i, k].mean() - pv[i, l].mean())
                lo, hi = ci(dk)
                if lo > 0 or hi < 0:
                    sig_pairs.append((k, l, float(pv[:, k].mean() - pv[:, l].mean()), lo, hi))
            pair_ok[variant].append(len(sig_pairs) > 0)
            het_rows.append(dict(model=variant, seed=seed, n_active=len(active), active=str(active), slopes=str(np.round(sl, 4).tolist()), sd_slopes=sdo,
                                 null_p95=float(np.quantile(nulls, 0.95)), null_mean=float(np.mean(nulls)), p_value=float((np.sum(np.array(nulls) >= sdo) + 1) / (len(nulls) + 1)),
                                 n_sig_pairs=len(sig_pairs), sig_pairs=str(sig_pairs)))
            log(f"[G5] {variant} seed {seed}: active={active} sd={sdo:.4f} null95={np.quantile(nulls, .95):.4f} sig_pairs={len(sig_pairs)}")
    res = {}
    for variant in ("full", "add"):
        obs = float(np.mean(sd_obs[variant]))
        null = np.mean(np.array(sd_null[variant]), 0)  # seed-averaged null replicate
        p95 = float(np.quantile(null, 0.95))
        npair = int(np.sum(pair_ok[variant]))
        res[variant] = dict(sd_obs_mean=obs, null_p95=p95, pairs_seeds=npair,
                            pass_=bool(obs > p95 and npair >= th["min_seeds_with_sig_pair"]))
        het_rows.append(dict(model=variant, seed="mean", sd_slopes=obs, null_p95=p95, n_sig_pairs=npair, pass_=res[variant]["pass_"]))
    out = dict(pass_=res["full"]["pass_"], full=res["full"], add=res["add"])
    return pd.DataFrame(curve_rows), pd.DataFrame(het_rows), out


# =========================================================================================== decision
def decide(G):
    g1, g2, g3, g4, g5 = (G[k]["pass_"] for k in ("G1", "G2", "G3", "G4", "G5"))
    mtp_fail = all(v["le_mtp_both"] for v in G["G2"]["per_candidate"].values())
    lines = []
    if not g1:
        return "STOP", ["G1 failed: the latent predictor does not forecast pedestrian futures better than copying the present. "
                        "Spend 2-3 h debugging once (target EMA, collapse, horizon); if it still fails, abandon the world-model approach on PIE."]
    if not g2:
        why = "G2 failed" + (" (LIA-κ ≤ R-MTP at both label fractions counts as a G2 failure)" if mtp_fail else "")
        if g3 and g4:
            return "NARROW SCOPE", [why + "; G3 and G4 pass -> proceed with the narrowed paper: emergent intent modes + counterfactual queries "
                                    "(LIA-JEPA as a representation and counterfactual tool, not a better classifier)."]
        return "STOP", [why + f"; G3={'pass' if g3 else 'fail'}, G4={'pass' if g4 else 'fail'} -> narrowing requires both, so stop."]
    dec = "GO"
    if not g3:
        lines.append("G3 failed: proceed, but drop the 'emergent intent' claim; lead with label efficiency and leakage resistance.")
        dec = "PROCEED (reduced claims)"
    if not g4:
        lines.append("G4 failed: proceed with counterfactual and explaining-away claims demoted to future work; check GPS timing first.")
        dec = "PROCEED (reduced claims)"
    if g4 and not g5:
        lines.append("G5 failed: drop the response-type claim; lead with latent world model + ego separation + label efficiency, and beat R-MTP on B1/B4.")
        dec = "PROCEED (reduced claims)"
    if g1 and g2 and g3 and g4 and g5:
        lines.append("All gates pass: FULL GO. Run experiment_design.md with the full headline set.")
        dec = "FULL GO"
    return dec, lines

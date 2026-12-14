"""G1 debugging pass (pilot.md §3: 'Check 2-3 hours of debugging (target EMA, collapse, horizon) once').

Diagnostics only: gate thresholds are NOT changed. Reads a finished pilot output directory.
  A. Is the latent-error gain over copy-last just smoothing? (shrinkage / two-segment-average baselines,
     non-oracle mode selection, K=1 model)
  B. Why does the walking probe not improve? (persistence baseline, walking-transition subset,
     present + predicted concatenation)
  C. EMA target: drift between the online and EMA-target adapters; collapse statistics.
python debug_g1.py --out <pilot dir> [--seeds 0 1 2]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import ClusterBootstrap, auroc, ci
from gates import logreg_fit
from lia import horizon_weights, infer, load_model


def targets(m, feats, idx, bs=4096):
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(idx), bs):
            out.append(m.targets(feats[idx[i : i + bs]]).float())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--probe_max_train", type=int, default=20000)
    a = ap.parse_args()
    dev = "cuda:0"
    O = a.out
    segs = pd.read_parquet(os.path.join(O, "segments.parquet"))
    side = np.load(os.path.join(O, "side.npz"))
    feats = torch.from_numpy(np.load(os.path.join(O, "feats_vjepa21L.npy"))).to(dev)
    box = torch.as_tensor(side["boxfeat"], device=dev)
    walk = segs["walk_end"].values
    te_pres, te_past, te_fut = side["test_pres"], side["test_past"], side["test_fut"]
    tr_pres, tr_past, tr_fut = side["train_pres"], side["train_past"], side["train_fut"]
    sub = np.random.default_rng(0).choice(len(tr_pres), min(len(tr_pres), a.probe_max_train), replace=False)
    groups = segs["pid"].values[te_pres]
    H = te_fut.shape[1]
    T = lambda x: torch.as_tensor(x, device=dev)
    rowsA, rowsB, rowsC = [], [], []
    E = {}  # method -> list over seeds of (M,H) per-sample errors
    probe_scores = {}
    for seed in a.seeds:
        m = load_model(os.path.join(O, f"stage1_full_seed{seed}.pt"), dev)
        mk1 = load_model(os.path.join(O, f"stage1_K1_seed{seed}.pt"), dev)
        P, Fu = T(te_past), T(te_fut)
        r = infer(m, feats, box, P, None, Fu, want=("pi", "err", "hpooled"))
        rk1 = infer(mk1, feats, box, P, None, Fu, want=("err",))
        s_t = targets(m, feats, P[:, -1])
        s_tm1 = targets(m, feats, P[:, -2])
        # ---- A: baselines in M-full's target space
        # shrinkage toward the train mean token, alpha_h fitted on train (least squares)
        Ptr, Ftr = T(tr_past[sub]), T(tr_fut[sub])
        str_t = targets(m, feats, Ptr[:, -1])
        mu = str_t.mean(0, keepdim=True)
        err = {k: [] for k in ("copy_last", "mean_last2", "shrink_to_mean", "model_min_k(oracle)", "model_argmax_pi", "model_pi_weighted_err", "K1_model")}
        kh = r["pi"].argmax(1)
        for h in range(H):
            tg = targets(m, feats, Fu[:, h])
            tgtr = targets(m, feats, Ftr[:, h])
            x, y = (str_t - mu).flatten(1), (tgtr - mu).flatten(1)
            alpha = float((x * y).sum() / (x * x).sum())
            err["copy_last"].append((s_t - tg).abs().mean((-1, -2)).cpu().numpy())
            err["mean_last2"].append(((s_t + s_tm1) / 2 - tg).abs().mean((-1, -2)).cpu().numpy())
            err["shrink_to_mean"].append((mu + alpha * (s_t - mu) - tg).abs().mean((-1, -2)).cpu().numpy())
            err["model_min_k(oracle)"].append(r["err"][:, :, h].min(1))
            err["model_argmax_pi"].append(r["err"][np.arange(len(kh)), kh, h])
            err["model_pi_weighted_err"].append((r["pi"] * r["err"][:, :, h]).sum(1))
            err["K1_model"].append(rk1["err"][:, 0, h])
            rowsC.append(dict(seed=seed, h=h + 1, shrink_alpha=alpha))
        for k, v in err.items():
            E.setdefault(k, []).append(np.stack(v, 1))
        # ---- B: probes for future walking
        rtr = infer(m, feats, box, Ptr, None, Ftr, want=("pi", "hpooled"))
        pres_tr, pres_te = str_t.mean(1).cpu().numpy(), s_t.mean(1).cpu().numpy()
        ktr = rtr["pi"].argmax(1)
        for h in range(H):
            ytr, yte = walk[tr_fut[sub, h]], walk[te_fut[:, h]]
            wnow = walk[te_pres]
            Xtr = rtr["hpooled"][np.arange(len(ktr)), ktr, h].astype(np.float32)
            Xte = r["hpooled"][np.arange(len(kh)), kh, h].astype(np.float32)
            s_pred = logreg_fit(Xtr, ytr)(Xte)
            s_pres = logreg_fit(pres_tr, ytr)(pres_te)
            s_cat = logreg_fit(np.concatenate([pres_tr, Xtr], 1), ytr)(np.concatenate([pres_te, Xte], 1))
            trans = wnow != yte
            probe_scores[(seed, h)] = (s_pred, s_pres, s_cat, trans, yte, wnow)
            rowsB.append(dict(seed=seed, h=h + 1, frac_transitions=float(trans.mean()),
                              auc_persistence_label=auroc(yte, wnow), auc_present=auroc(yte, s_pres), auc_predicted=auroc(yte, s_pred),
                              auc_present_plus_predicted=auroc(yte, s_cat),
                              trans_auc_present=auroc(yte[trans], s_pres[trans]), trans_auc_predicted=auroc(yte[trans], s_pred[trans]),
                              trans_auc_present_plus_predicted=auroc(yte[trans], s_cat[trans])))
        # ---- C: EMA target / collapse
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            on = F.layer_norm(m.adapter(feats[P[:, -1]]).float(), (m.d,))
        cos = F.cosine_similarity(on, s_t, dim=-1).mean().item()
        rowsC.append(dict(seed=seed, h=0, online_vs_ema_target_cos=cos, target_std_over_samples=float(s_t.std(0).mean()),
                          target_mean_pairwise_cos=float((lambda z: (z @ z.T).mean())(F.normalize(s_t.flatten(1)[:2000], dim=1)))))
        del m, mk1
        torch.cuda.empty_cache()
        print(f"[debug] seed {seed} done", flush=True)
    # aggregate A with CIs (seed-averaged per-sample errors, pedestrian bootstrap)
    E = {k: np.mean(v, 0) for k, v in E.items()}
    cb = ClusterBootstrap(groups, a.n_boot, 11)
    for h in range(H):
        for k in E:
            rat = cb.run(lambda i: E[k][i, h].mean() / E["copy_last"][i, h].mean())
            rowsA.append(dict(h=h + 1, method=k, err=E[k][:, h].mean(), ratio_vs_copy=E[k][:, h].mean() / E["copy_last"][:, h].mean(), ci_lo=ci(rat)[0], ci_hi=ci(rat)[1]))
    A = pd.DataFrame(rowsA)
    # model vs best smoothing baseline, per h
    for h in range(H):
        best = min(("mean_last2", "shrink_to_mean"), key=lambda k: E[k][:, h].mean())
        d = cb.run(lambda i: E[best][i, h].mean() - E["model_argmax_pi"][i, h].mean())
        A = pd.concat([A, pd.DataFrame([dict(h=h + 1, method=f"GAIN model_argmax_pi vs {best} (err diff)", err=E[best][:, h].mean() - E["model_argmax_pi"][:, h].mean(), ci_lo=ci(d)[0], ci_hi=ci(d)[1])])], ignore_index=True)
    B = pd.DataFrame(rowsB)
    # transition-subset gain (pred - present) at each h with CIs
    for h in range(H):
        sc = [probe_scores[(s, h)] for s in a.seeds]
        tr_mask, y = sc[0][3], sc[0][4]
        idx = np.where(tr_mask)[0]
        if len(idx) > 20 and len(np.unique(y[idx])) == 2:
            cbt = ClusterBootstrap(groups[idx], a.n_boot, 12)
            d = cbt.run(lambda i: np.mean([auroc(y[idx][i], s[0][idx][i]) - auroc(y[idx][i], s[1][idx][i]) for s in sc]))
            dc = cbt.run(lambda i: np.mean([auroc(y[idx][i], s[2][idx][i]) - auroc(y[idx][i], s[1][idx][i]) for s in sc]))
            B = pd.concat([B, pd.DataFrame([dict(seed="mean", h=h + 1, n_transitions=len(idx),
                                                 trans_gain_pred_minus_present=np.mean([auroc(y[idx], s[0][idx]) - auroc(y[idx], s[1][idx]) for s in sc]), ci_lo=ci(d)[0], ci_hi=ci(d)[1],
                                                 trans_gain_concat_minus_present=np.mean([auroc(y[idx], s[2][idx]) - auroc(y[idx], s[1][idx]) for s in sc]), ci_concat_lo=ci(dc)[0], ci_concat_hi=ci(dc)[1])])], ignore_index=True)
    C = pd.DataFrame(rowsC)
    A.to_csv(os.path.join(O, "g1_debug_smoothing.csv"), index=False)
    B.to_csv(os.path.join(O, "g1_debug_probe.csv"), index=False)
    C.to_csv(os.path.join(O, "g1_debug_target.csv"), index=False)
    pd.set_option("display.width", 250)
    print(A.round(4).to_string(index=False))
    print(B.round(4).to_string(index=False))
    print(C.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

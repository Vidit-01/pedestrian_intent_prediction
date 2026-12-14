"""Gate 1b: one replicate (a fresh synthetic population) trains every model and reports held-out results.
python ice_gate1b.py --cfg cfg.json --out DIR --jobs n_part:replicate,... --gpu 0"""
import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

import ice_models as M
import ice_sim as S

VEL = np.array([0.0, 0.05, 0.4, 0.8, 1.2])
GROUPS = {"train_levels": S.TRAIN_LEVELS, "interp": (S.INTERP,), "extrap": (S.EXTRAP,), "heldout": (S.INTERP, S.EXTRAP)}


def filt(d):
    """Keep trials where the pedestrian has not started crossing at the prediction time (the target is defined before onset)."""
    k = d["s0"] < 3
    return {a: (v[k] if isinstance(v, np.ndarray) and len(v) == len(k) else v) for a, v in d.items()}


def tensors(d, dev):
    h = torch.as_tensor(d["hist"], device=dev)
    oh = torch.nn.functional.one_hot(torch.as_tensor(d["hist_states"], device=dev), S.N_STATES).float()
    h = torch.cat([h, oh], -1)
    prof_all = torch.as_tensor(d["prof_all"], device=dev)
    lv = torch.as_tensor(d["level"], device=dev)
    prof_fact = prof_all[torch.arange(len(lv), device=dev), lv]
    return h, prof_all, prof_fact, torch.as_tensor(d["S"], device=dev), torch.as_tensor(d["y"].astype(np.float32), device=dev), torch.as_tensor(-VEL[d["S"]] * S.DT, device=dev, dtype=torch.float32)


def train_model(kind, D, seed, cfg, dev):
    torch.manual_seed(seed)
    m = M.ICEModel(kind).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    h, pa, pf, Sf, y, dx = tensors(D, dev)
    pa_c = pa[:, list(S.TRAIN_LEVELS)]
    n = len(y)
    edges = cfg["_ttc_edges"]
    st = torch.as_tensor(S.strata(D, edges), device=dev)
    ob, ok = S.observed_contrasts(D, edges, cfg["_n_strata"])
    ob_t = torch.as_tensor(ob[:, list(S.TRAIN_LEVELS)], device=dev)
    ok_t = torch.as_tensor(ok[:, list(S.TRAIN_LEVELS)], device=dev)
    g = torch.Generator(device=dev).manual_seed(seed)
    for _ in range(cfg["steps"]):
        ix = torch.randint(0, n, (cfg["batch"],), device=dev, generator=g)
        lg, P, x, cand = m(h[ix], pa_c[ix], pf[ix])
        loss, _ = M.losses(kind, (lg, y[ix]), P, x, Sf[ix], dx[ix], cand, st[ix], ob_t, ok_t, cfg["lambda_resp"])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    return m.eval()


@torch.no_grad()
def evaluate(m, T, dev, truth):
    h, pa, pf, Sf, y, _ = tensors(T, dev)
    lg, P, _, _ = m(h, pa[:, list(S.TRAIN_LEVELS)], pf)
    nll = -torch.log(torch.gather(P.clamp_min(1e-6), 2, Sf[..., None])[..., 0]).mean(1).cpu().numpy()
    p_y = torch.sigmoid(lg).cpu().numpy()
    z0 = m.encode(h)
    Ps = torch.stack([m.roll(z0, pa[:, l])[0] for l in range(len(S.LEVELS))], 1).cpu().numpy()  # (n,6,K,S)
    pred = Ps - Ps[:, S.REFERENCE : S.REFERENCE + 1]
    tr = truth - truth[:, S.REFERENCE : S.REFERENCE + 1]
    rec = {}
    for g, ls in GROUPS.items():
        a, b = pred[:, list(ls)].ravel(), tr[:, list(ls)].ravel()
        rec[g] = dict(pearson=float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 else float("nan"), mae=float(np.abs(a - b).mean()), truth_mean_abs=float(np.abs(b).mean()))
    return dict(nll=nll, p_y=p_y, contrast=rec)


def m5_crossing(D, T):
    """M5: discrete-time hazard from a gap-acceptance GLM (time-to-arrival, deceleration, speed, baseline state)."""

    def feats(d):
        prof = d["prof_all"][np.arange(len(d["level"])), d["level"]]  # (n,K,3)
        tta = np.minimum(prof[..., 2] * 60 / np.maximum(prof[..., 0] * 15, 0.1), 20.0) / 20
        X = np.concatenate([tta[..., None], prof[..., 1:2], prof[..., :1]], -1)
        s0 = np.eye(S.N_STATES)[d["s0"]]
        return np.concatenate([X, np.broadcast_to(s0[:, None], X.shape[:2] + (S.N_STATES,))], -1)

    Xtr = feats(D)
    y = D["S"]
    before = np.cumsum(y >= 3, axis=1) == 0  # before initiation, at this step
    at_risk = np.concatenate([np.ones((len(y), 1), bool), before[:, :-1]], 1)
    lab = y == 3
    clf = LogisticRegression(C=1.0, max_iter=1000).fit(Xtr[at_risk], lab[at_risk].astype(int))
    h = clf.predict_proba(feats(T).reshape(-1, Xtr.shape[-1]))[:, 1].reshape(len(T["level"]), S.K)
    return 1 - np.prod(1 - h, 1)


def replicate(n_part, rep, cfg, dev):
    seed = 1000 * rep + n_part
    rng = np.random.default_rng(seed)
    D = filt(S.make_dataset(rng, n_part, cfg["trials_train"], S.TRAIN_LEVELS))
    T = filt(S.make_dataset(rng, cfg["n_test_participants"], cfg["trials_test"], tuple(range(len(S.LEVELS)))))
    truth = S.mc_truth(T, tuple(range(len(S.LEVELS))), rng, cfg["mc_draws"])
    edges = np.quantile(D["ttc0"], [1 / 3, 2 / 3])
    cfg = dict(cfg, _ttc_edges=edges, _n_strata=3 * S.N_STATES)
    res, params = {}, {}
    gm = {g: np.isin(T["level"], ls) for g, ls in GROUPS.items()}
    y = T["y"].astype(float)
    t0 = time.time()
    for kind in cfg["models"]:
        m = train_model(kind, D, seed, cfg, dev)
        params[kind] = M.nparams(m)
        ev = evaluate(m, T, dev, truth)
        res[kind] = dict(contrast=ev["contrast"], nll={g: float(ev["nll"][mask].mean()) for g, mask in gm.items()}, crossing={})
        for g, mask in gm.items():
            pp = np.clip(ev["p_y"][mask], 1e-5, 1 - 1e-5)
            res[kind]["crossing"][g] = dict(auroc=float(roc_auc_score(y[mask], pp)), brier=float(brier_score_loss(y[mask], pp)), log_loss=float(log_loss(y[mask], pp, labels=[0, 1])))
        res[kind]["_nll_all"] = ev["nll"].tolist()
    p5 = np.clip(m5_crossing(D, T), 1e-5, 1 - 1e-5)
    res["M5"] = dict(crossing={g: dict(auroc=float(roc_auc_score(y[mask], p5[mask])), brier=float(brier_score_loss(y[mask], p5[mask])), log_loss=float(log_loss(y[mask], p5[mask], labels=[0, 1]))) for g, mask in gm.items()})
    return dict(n_part=n_part, rep=rep, seed=seed, n_train_trials=len(D["y"]), n_test_trials=len(y), y_rate=float(y.mean()), pid=T["pid"].tolist(), level=T["level"].tolist(), params=params, models=res, sec=time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for x in ("cfg", "out", "jobs"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    cfg = json.load(open(a.cfg))
    dev = f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    os.makedirs(a.out, exist_ok=True)
    for j in a.jobs.split(","):
        n, r = map(int, j.split(":"))
        p = os.path.join(a.out, f"rep_{n}_{r}.json")
        if os.path.exists(p):
            continue
        res = replicate(n, r, cfg, dev)
        json.dump(res, open(p, "w"))
        print(f"[done] n={n} rep={r} {res['sec']:.0f}s", flush=True)

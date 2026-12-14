"""Gate 1 baselines B0-B3 on PIE / JAAD and their evaluation (pilot.md §Gate 1).   python ice_obs_models.py --data DIR --ds pie --cfg cfg.json --out DIR --seed 0 --gpu 0"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, log_loss, precision_recall_fscore_support, roc_auc_score

N_EV, K = 5, 9


class Baseline(nn.Module):
    """B0: pedestrian features, direct classifier. B1: + ego and context. B2: + future event prediction (5 classes). B2c: 2-class.
    B3: B2 + the observed future ego profile (a conditional prediction, not a causal model)."""

    def __init__(self, kind, d_ped, d_int, d_stat, d_ego, d=64):
        super().__init__()
        self.kind = kind
        din = d_ped + (d_int + d_stat if kind != "B0" else 0)
        self.gru = nn.GRU(din, d, batch_first=True)
        self.nev = 2 if kind == "B2c" else N_EV
        if kind in ("B2", "B2c", "B3"):
            self.cell = nn.GRUCell(d_ego + 16, d)
            self.step_in = nn.Linear(self.nev + 2, 16)
            self.ev = nn.Linear(d, self.nev)
            self.box = nn.Linear(d, 2)
        self.head = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 1))
        self.d_ego = d_ego

    def forward(self, ped, inter, stat, ego_f):
        B = len(ped)
        if self.kind == "B0":
            x = ped
        else:
            x = torch.cat([ped, inter, stat[:, None].expand(-1, ped.shape[1], -1)], -1)
        z = self.gru(x)[1][0]
        if self.kind not in ("B2", "B2c", "B3"):
            return self.head(z)[:, 0], None, None
        pe, pb = torch.ones(B, self.nev, device=z.device) / self.nev, torch.zeros(B, 2, device=z.device)
        h = z
        evs, bxs = [], []
        for k in range(K):
            e = ego_f[:, k] if self.kind == "B3" else torch.zeros(B, self.d_ego, device=z.device)
            h = self.cell(torch.cat([e, self.step_in(torch.cat([pe, pb], -1))], -1), h)
            pe = F.softmax(self.ev(h), -1)
            pb = self.box(h)
            evs.append(self.ev(h))
            bxs.append(pb)
        return self.head(z + h)[:, 0], torch.stack(evs, 1), torch.stack(bxs, 1)


def collapse(ev):
    """5-class proxy -> 2-class (crossing-related vs not), keeping -1."""
    return torch.where(ev < 0, ev, (ev >= 3).long())


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    t = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b if b < 1 else p <= b)
        if m.any():
            t += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(t)


def crossing_metrics(y, p, thr):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return dict(auroc=float(roc_auc_score(y, p)), auprc=float(average_precision_score(y, p)), brier=float(brier_score_loss(y, p)), log_loss=float(log_loss(y, p, labels=[0, 1])), ece=ece(y, p), f1=float(f1_score(y, p >= thr)), threshold=float(thr))


def train_one(kind, D, cfg, seed, dev):
    torch.manual_seed(seed)
    t = {k: torch.as_tensor(D[k], device=dev) for k in ("ped", "inter", "stat", "ego_f", "fut_ev", "fut_box", "y")}
    sp = D["split"]
    tr, va, te = np.where(sp == "train")[0], np.where(sp == "val")[0], np.where(sp == "test")[0]
    m = Baseline(kind, D["ped"].shape[-1], D["inter"].shape[-1], D["stat"].shape[-1], D["ego_f"].shape[-1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    pw = torch.tensor((D["y"][tr] == 0).sum() / max((D["y"][tr] == 1).sum(), 1), device=dev, dtype=torch.float32)
    tri = torch.as_tensor(tr, device=dev)

    def predict(ix):
        m.eval()
        ps, es, bs = [], [], []
        with torch.no_grad():
            for i in range(0, len(ix), 2048):
                j = torch.as_tensor(ix[i : i + 2048], device=dev)
                p, e, b = m(t["ped"][j], t["inter"][j], t["stat"][j], t["ego_f"][j])
                ps.append(torch.sigmoid(p).cpu())
                if e is not None:
                    es.append(F.softmax(e, -1).cpu())
                    bs.append(b.cpu())
        return torch.cat(ps).numpy(), (torch.cat(es).numpy() if es else None), (torch.cat(bs).numpy() if bs else None)

    best, bad, state = -1, 0, None
    for ep in range(cfg["epochs"]):
        m.train()
        perm = tri[torch.randperm(len(tri), device=dev)]
        for i in range(0, len(perm), cfg["batch"]):
            j = perm[i : i + cfg["batch"]]
            p, e, b = m(t["ped"][j], t["inter"][j], t["stat"][j], t["ego_f"][j])
            loss = F.binary_cross_entropy_with_logits(p, t["y"][j], pos_weight=pw)
            if e is not None:
                tgt = collapse(t["fut_ev"][j]) if kind == "B2c" else t["fut_ev"][j]
                loss = loss + F.cross_entropy(e.flatten(0, 1), tgt.flatten(), ignore_index=-1) + F.smooth_l1_loss(b, t["fut_box"][j] * 20)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        a = roc_auc_score(D["y"][va], predict(va)[0])
        if a > best + 1e-4:
            best, bad, state = a, 0, {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    m.load_state_dict(state)
    pv, _, _ = predict(va)
    grid = np.linspace(0.05, 0.95, 37)
    thr = float(grid[np.argmax([f1_score(D["y"][va], pv >= g) for g in grid])])
    pt, et, bt = predict(te)
    res = dict(kind=kind, seed=seed, val_auroc=best, crossing=crossing_metrics(D["y"][te], pt, thr), p_test=pt.tolist())
    if et is not None:
        y_ev = collapse(torch.as_tensor(D["fut_ev"][te])).numpy() if kind == "B2c" else D["fut_ev"][te]
        ok = y_ev >= 0
        p_flat, y_flat = et[ok], y_ev[ok]
        res["event"] = dict(nll=float(-np.log(np.clip(p_flat[np.arange(len(y_flat)), y_flat], 1e-6, 1)).mean()))
        pred = p_flat.argmax(1)
        pr = precision_recall_fscore_support(y_flat, pred, labels=list(range(et.shape[-1])), zero_division=0)
        res["event"].update(macro_f1=float(np.mean(pr[2])), precision=pr[0].tolist(), recall=pr[1].tolist(), n=[int((y_flat == c).sum()) for c in range(et.shape[-1])])
        res["physical"] = dict(ade_px=float(np.linalg.norm((bt / 20 - D["fut_box"][te]) * [1920, 1080], axis=-1).mean()), fde_px=float(np.linalg.norm((bt[:, -1] / 20 - D["fut_box"][te][:, -1]) * [1920, 1080], axis=-1).mean()))
        if kind != "B2c":
            has = D["onset"][te] > 0
            ci = et[:, :, 3:].sum(-1)  # P(initiating or crossing)
            first = np.where((ci >= 0.5).any(1), (ci >= 0.5).argmax(1) * 5 + 5, -1)[has]
            tru = D["onset"][te][has]
            hit = first >= 0
            res["event"]["onset_mae_frames"] = float(np.abs(first[hit] - tru[hit]).mean()) if hit.any() else None
            res["event"]["onset_detected_frac"] = float(hit.mean())
    return res


def markov_baselines(D):
    """Persistence-style: P(s_k | current s) from train, per step (Laplace +1); and the per-step marginal."""
    sp = D["split"]
    tr, te = sp == "train", sp == "test"
    cur = D["ev"][:, -1]
    fut = D["fut_ev"]
    T = np.ones((K, N_EV, N_EV), np.float64)
    M = np.ones((K, N_EV), np.float64)
    for k in range(K):
        for c, f in zip(cur[tr], fut[tr, k]):
            if c >= 0 and f >= 0:
                T[k, c, f] += 1
                M[k, f] += 1
    T /= T.sum(-1, keepdims=True)
    M /= M.sum(-1, keepdims=True)
    ok = (fut[te] >= 0) & (cur[te, None] >= 0)
    k_i, s_i = np.nonzero(ok)
    ks = s_i
    c = cur[te][k_i]
    f = fut[te][k_i, s_i]
    return dict(markov_nll=float(-np.log(T[ks, c, f]).mean()), marginal_nll=float(-np.log(M[ks, f]).mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for x in ("data", "ds", "cfg", "out"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    cfg = json.load(open(a.cfg))
    D = dict(np.load(a.data))
    dev = f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    os.makedirs(a.out, exist_ok=True)
    for k in cfg["baselines"]:
        t0 = time.time()
        r = train_one(k, D, cfg, a.seed, dev)
        json.dump(r, open(os.path.join(a.out, f"{a.ds}_{k}_seed{a.seed}.json"), "w"))
        print(f"[done] {a.ds} {k} seed{a.seed} val {r['val_auroc']:.3f} test {r['crossing']['auroc']:.3f} {time.time()-t0:.0f}s", flush=True)

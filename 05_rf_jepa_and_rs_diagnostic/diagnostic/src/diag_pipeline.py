"""Diagnostic-phase orchestration: dataset generation, precondition V, GT-state control, job scheduler."""
import json
import os
import subprocess
import sys
import time
from multiprocessing import get_context

import numpy as np

import rs_env as E

HERE = os.path.dirname(os.path.abspath(__file__))


def _gen(args):
    name, Ep, T, sigma, seed, d, cfg = args
    te = int(Ep * 0.9)
    data = E.generate(Ep, T, sigma, seed, look=True, keep_state_from=te)
    np.save(os.path.join(d, f"{name}_frames.npy"), data["frames"])
    np.savez(os.path.join(d, f"{name}.npz"), act=data["act"], pos=data["pos"], types=data["types"], kap=data["kap"], cat=data["cat"])
    if name == "main":
        np.savez(os.path.join(d, "cf_main.npz"), **E.counterfactual_set(data, cfg["cf_states"], cfg["H"], seed + 7, K=cfg["noise_draws"]))
    return name


def generate_all(d, cfg, workers=4, log=print):
    os.makedirs(d, exist_ok=True)
    T = cfg["episode_len"]
    jobs = [("main", cfg["main"]["episodes"], T, cfg["main"]["sigma"], cfg["main"]["seed"], d, cfg)]
    jobs += [(x["name"], x["episodes"], T, x["sigma"], x["seed"], d, cfg) for x in cfg["exploration"]]
    with get_context("spawn").Pool(min(workers, len(jobs))) as p:
        for n in p.imap_unordered(_gen, jobs):
            log(f"[data] {n} done")


def validate(d, cfg):
    """Precondition V: simulator ground truth for each category."""
    cf = np.load(os.path.join(d, "cf_main.npz"))
    Rv, Uv = E.gt_quantities(cf["truth"])
    cat = cf["cat"]
    rows = {n: dict(R=float(Rv[cat == c].mean()), U=float(Uv[cat == c].mean()), n=int((cat == c).sum())) for c, n in enumerate(E.CATS)}
    V = cfg["validation"]
    checks = dict(
        R_low=all(rows[c]["R"] < V["R_low_max"] for c in V["R_low_cats"]),
        R_followers=all(rows[c]["R"] >= V["R_followers_min"] for c in V["R_followers"]),
        R_yielders=all(rows[c]["R"] >= V["R_yielders_min"] for c in V["R_yielders"]),
        U_low=all(rows[c]["U"] < V["U_low_max"] for c in V["U_low_cats"]),
        U_high=all(rows[c]["U"] >= V["U_high_min"] for c in V["U_high_cats"]),
        crn_exact=E.test_crn_exact(),
    )
    return dict(categories=rows, checks=checks, passed=all(checks.values()))


def gt_mlp(d, cfg, out, seed, dev):
    """Deterministic ground-truth-state MLP with category labels, the capacity control."""
    import torch
    import torch.nn as nn

    z = np.load(os.path.join(d, "main.npz"))
    pos, act = torch.from_numpy(z["pos"]).to(dev), torch.from_numpy(z["act"]).to(dev)
    cat = torch.from_numpy(z["cat"]).long().to(dev)
    Ep, T = pos.shape[:2]
    n_tr = int(0.8 * Ep)
    torch.manual_seed(seed)

    def feats(p, q, a, c):
        rel = p[:, 1:] - p[:, :1]
        v = p[:, 1:] - q[:, 1:]
        ag_v = (p[:, :1] - q[:, :1]).expand(-1, 6, -1)
        return torch.cat([p[:, 1:] / 64, rel / 32, v / 2, ag_v / 2, a[:, None].expand(-1, 6, -1), nn.functional.one_hot(c, 6).float()], -1)

    net = nn.Sequential(nn.Linear(16, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, 2)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3)
    g = torch.Generator(device=dev).manual_seed(seed)
    for _ in range(cfg["gt_mlp_steps"]):
        ep = torch.randint(0, n_tr, (4096,), device=dev, generator=g)
        t = torch.randint(1, T - 1, (4096,), device=dev, generator=g)
        loss = ((net(feats(pos[ep, t], pos[ep, t - 1], act[ep, t], cat[ep])) - (pos[ep, t + 1, 1:] - pos[ep, t, 1:])) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    cf = np.load(os.path.join(d, "cf_main.npz"))
    te = int(0.9 * Ep)
    ep, t = torch.as_tensor(cf["ep"] + te, device=dev), torch.as_tensor(cf["t"], device=dev)
    ct = torch.as_tensor(cf["cat"], device=dev).long()
    plans = torch.as_tensor(cf["plans"], device=dev)
    S, J, H = plans.shape[0], plans.shape[1], plans.shape[2]
    pred = np.empty((S, J, 1, H, 7, 2), np.float32)
    with torch.no_grad():
        for j in range(J):
            p, q = pos[ep, t].clone(), pos[ep, t - 1].clone()
            for h in range(H):
                a = plans[:, j, h]
                nxt = p.clone()
                nxt[:, 1:] = p[:, 1:] + net(feats(p, q, a, ct))
                nxt[:, 0] = (p[:, 0] + a.clamp(-1, 1) * 2.0).clamp(3, 61)
                q, p = p, nxt
                pred[:, j, 0, h] = p.cpu().numpy()
    os.makedirs(os.path.join(out, "runs"), exist_ok=True)
    np.savez_compressed(os.path.join(out, "runs", f"gtmlp_main_seed{seed}.npz"), pred=pred)


def job_list(cfg):
    S = cfg["seeds"]
    jobs = [f"{k}:main:{s}" for s in S for k in cfg["models_main"]]
    jobs += [f"{k}:{x['name']}:{s}" for s in S for x in cfg["exploration"] for k in cfg["models_exploration"]]
    return jobs


def run_jobs(data, out, cfg_path, jobs, n_gpu, deadline, log=print):
    procs = []
    for g in range(n_gpu):
        js = jobs[g::n_gpu]
        if js:
            lf = open(os.path.join(out, f"train_gpu{g}.log"), "w")
            procs.append((subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "diag_run.py"), "--data", data, "--out", out, "--cfg", cfg_path, "--jobs", ",".join(js), "--gpu", str(g), "--deadline", str(deadline)],
                                           stdout=lf, stderr=subprocess.STDOUT, cwd=HERE), lf, g))
    t0 = time.time()
    while any(p.poll() is None for p, _, _ in procs):
        time.sleep(60)
        for _, _, g in procs:
            tail = open(os.path.join(out, f"train_gpu{g}.log")).read().strip().splitlines()[-1:]
            if tail:
                log(f"[gpu{g} {(time.time()-t0)/60:.0f}m] {tail[0][:170]}")
    fails = [g for p, _, g in procs if p.returncode != 0]
    for _, lf, _ in procs:
        lf.close()
    for g in fails:
        log("FAILED\n" + open(os.path.join(out, f"train_gpu{g}.log")).read()[-3000:])
    return fails

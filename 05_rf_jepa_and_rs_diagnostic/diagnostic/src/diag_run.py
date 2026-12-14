"""Training and evaluation for the diagnostic phase. Reuses the pilot's models and training loop unchanged.

python diag_run.py --data DIR --out DIR --cfg frozen_config.json --jobs kind:cond:seed,... --gpu 0 --deadline T
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

import models as M
from train import Cond, eval_gradnorm, eval_reactivity, fit_probes, train


@torch.no_grad()
def eval_cf(m, c, cf, cfg, dev):
    """Predicted positions for all held-out states and the 9 plans."""
    te = c.test_start
    ep = torch.as_tensor(cf["ep"] + te, device=dev)
    t = torch.as_tensor(cf["t"], device=dev)
    plans = torch.as_tensor(cf["plans"], device=dev)  # (S,9,H,2)
    types = torch.as_tensor(cf["types"], device=dev).long()
    S, J, H = len(ep), plans.shape[1], plans.shape[2]
    M_s = cfg["eval"]["M"] if getattr(m, "is_rf", False) else 1
    pred = np.empty((S, J, M_s, H, 7, 2), np.float32)
    bs = cfg["eval"]["batch"]
    for i in range(0, S, bs):
        ii = torch.arange(i, min(i + bs, S), device=dev)
        w = c.window(ep[ii], t[ii] - 7, 8)
        for j in range(J):
            with torch.autocast("cuda", dtype=torch.float16):
                p = m.rollout_eval(w["frames"], w["pos"], plans[ii, j], M=M_s, types=types[ii])
            pred[i : i + len(ii), j] = p.float().cpu().numpy()
    return pred


def main():
    ap = argparse.ArgumentParser()
    for x in ("data", "out", "cfg", "jobs"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--deadline", type=float, default=1e18)
    a = ap.parse_args()
    cfg = json.load(open(a.cfg))
    dev = f"cuda:{a.gpu}"
    torch.cuda.set_device(a.gpu)
    os.makedirs(os.path.join(a.out, "models"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "runs"), exist_ok=True)
    cache = {}

    def get(name):
        if name not in cache:
            for k in [k for k in cache if k not in ("main", name)]:
                cache.pop(k)
            torch.cuda.empty_cache()
            cache[name] = Cond(a.data, name, dev)
        return cache[name]

    cf = dict(np.load(os.path.join(a.data, "cf_main.npz")))
    for job in a.jobs.split(","):
        kind, cond, seed = job.split(":")
        seed = int(seed)
        tag = f"{kind}_{cond}_seed{seed}"
        p = os.path.join(a.out, "runs", tag + ".npz")
        if os.path.exists(p):
            continue
        if time.time() > a.deadline:
            print(f"[deadline] skipping {tag}", flush=True)
            continue
        c = get(cond)
        m, sec = train(kind, c, seed, cfg, dev, lambda s: print(s, flush=True))
        fit_probes(m, c, cfg, seed)
        m.eval()
        ev = get("main")  # every model is scored on the same main held-out states
        out = dict(pred=eval_cf(m, ev, cf, cfg, dev), train_sec=sec, params=M.param_count(m))
        if kind == "rf":
            r, g = eval_reactivity(m, ev)
            out.update(r=r, gamma=g)
        if kind in ("cf", "cfa", "lewm"):
            out["gradnorm"] = eval_gradnorm(m, ev)
        np.savez_compressed(p, **out)
        torch.save(m.state_dict(), os.path.join(a.out, "models", tag + ".pt"))
        print(f"[done] {tag} {sec/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

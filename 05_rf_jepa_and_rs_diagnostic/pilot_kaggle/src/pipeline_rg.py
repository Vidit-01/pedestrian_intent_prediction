"""ReactGrid part of the RF-JEPA pilot: config, data generation, unit tests, training scheduler."""
import hashlib
import json
import os
import subprocess
import sys
import time
from multiprocessing import get_context

import numpy as np

import reactgrid as R

HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLDS = {
    "G1": {"min_ratio": 1.5},
    "G2": {"max_ratio": 0.8, "exo_tolerance": 0.05},
    "G3": {"max_ratio": 0.85},
    "G4": {"min_auroc": 0.85, "ci_lo": 0.8},
    "G5": {"min_gap": 0.1},
    "G6": {"non_inferiority_points": 5, "repro_tolerance_points": 5},
}


def make_config(out, smoke, steps=None, overrides=None):
    cfg = dict(
        pilot="RF-JEPA minimum pilot (Sukuna/pilot.md)", smoke=smoke,
        seeds=[0] if smoke else [0, 1, 2],
        env=dict(size=64, entities=6, kappa=0.8, types=["exo", "follower", "avoider", "yielder"], yielder=R.YIELD),
        n_episodes=40 if smoke else 1000, n_extra=30 if smoke else 500, episode_len=200, n_graded=20 if smoke else 100,
        cf_states=20 if smoke else 300, H=8,
        train=dict(steps=steps or (60 if smoke else 5000), steps_global=steps or (60 if smoke else 5000), batch=8 if smoke else 64, lr=3e-4, wd=1e-3, probe_batches=8 if smoke else 40),
        eval=dict(M=16, batch=32), n_boot=100 if smoke else 2000, p0_steps=200 if smoke else 4000, thresholds=THRESHOLDS,
    )
    for k, v in (overrides or {}).items():
        if isinstance(v, dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, "pilot_config.json")
    json.dump(cfg, open(p, "w"), indent=1)
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    open(os.path.join(out, "pilot_config.sha256"), "w").write(h + "\n")
    return cfg, h


CONDITIONS = {"mixed": ("mixed", 0.3), "all_exo": ("all_exo", 0.3), "all_reactive": ("all_reactive", 0.3), "lookalike": ("lookalike", 0.3),
              "mixed_s0": ("mixed", 0.0), "mixed_s01": ("mixed", 0.1), "mixed_s1": ("mixed", 1.0)}


def _gen(args):
    name, comp, sigma, E, T, seed, H, n_cf, d, grid = args
    te = int(E * 0.9)
    data = R.generate(E, T, comp, sigma, seed, kappa_grid=grid, keep_state_from=None if grid is not None else te)
    np.save(os.path.join(d, f"{name}_frames.npy"), data["frames"])
    np.savez(os.path.join(d, f"{name}.npz"), act=data["act"], pos=data["pos"], types=data["types"], kap=data["kap"])
    if grid is None:
        np.savez(os.path.join(d, f"cf_{name}.npz"), **R.counterfactual_set(data, n_cf, H, seed + 7))
    return name


def generate_all(d, cfg, workers=4, log=print):
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    jobs = [(name, comp, sigma, cfg["n_extra"] if name.startswith("mixed_s") else cfg["n_episodes"], cfg["episode_len"], 100 + i, cfg["H"], cfg["cf_states"], d, None)
            for i, (name, (comp, sigma)) in enumerate(CONDITIONS.items())]
    jobs.append(("graded", "mixed", 0.3, cfg["n_graded"], cfg["episode_len"], 200, cfg["H"], cfg["cf_states"], d, (0.2, 0.4, 0.6, 0.8, 1.0)))
    with get_context("spawn").Pool(min(workers, len(jobs))) as p:
        for name in p.imap_unordered(_gen, jobs):
            log(f"[data] {name} done ({(time.time()-t0)/60:.1f} min)")


def unit_tests(out):
    res = dict(reset_exact=R.test_reset(), reactivity_mi=R.test_reactivity_mi(), yielder_logistic=R.test_yielder_logistic())
    mi = res["reactivity_mi"]
    res["pass"] = bool(res["reset_exact"] and mi["follower"] > 0.05 and mi["avoider"] > 0.05 and abs(mi["exo"]) < 0.02 and res["yielder_logistic"]["max_abs_gap"] < 0.03)
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "unit_tests.json"), "w"), indent=1)
    return res


def job_list(cfg):
    """Gate-critical runs first, so a time-out only costs the reference runs."""
    S = cfg["seeds"]
    jobs = [f"{k}:mixed:{s}" for s in S for k in ("rf", "cfa", "lewm", "cf", "rf_shared", "rf_exo", "oracle")]
    jobs += [f"{k}:lookalike:{s}" for s in S for k in ("rf", "rf_shared")]
    jobs += [f"rf:{c}:{s}" for s in S for c in ("mixed_s0", "mixed_s01", "mixed_s1")]
    jobs += [f"{k}:{c}:{s}" for s in S for c in ("all_exo", "all_reactive") for k in ("lewm", "cf", "rf")]
    jobs += [f"{k}:mixed:{s}" for s in S for k in ("lewmg", "cfg")]
    return jobs


def run_jobs(data, out, cfg_path, jobs, n_gpu, deadline, log=print):
    """One worker per GPU; jobs alternated between GPUs."""
    procs = []
    for g in range(n_gpu):
        js = jobs[g::n_gpu]
        if not js:
            continue
        lf = open(os.path.join(out, f"train_gpu{g}.log"), "w")
        procs.append((subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "train.py"), "--data", data, "--out", out, "--cfg", cfg_path, "--jobs", ",".join(js), "--gpu", str(g), "--deadline", str(deadline)],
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
        log(f"[gpu{g}] FAILED\n" + open(os.path.join(out, f"train_gpu{g}.log")).read()[-3000:])
    return fails

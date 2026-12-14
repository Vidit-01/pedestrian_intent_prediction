"""Gate 1b synthetic ground truth (pilot.md): pedestrians from a known evidence-accumulation / gap-acceptance model with
heterogeneous participants, and randomised, parameterised vehicle profiles sharing a pre-divergence phase.

Steps are dt = 0.25 s. L history steps precede the divergence point, K future steps follow; prediction time is the divergence.
States: 0 waiting, 1 assessing, 2 preparing, 3 initiating, 4 crossing. Evidence crosses fixed thresholds; once initiated it is absorbing.
"""
import numpy as np

DT = 0.25
L, K = 8, 8
N_STATES = 5
THRESH = (0.35, 0.70, 1.00)
# (family, deceleration m/s^2, speed floor as a fraction of the initial speed)
LEVELS = (("maintain", 0.0, 1.0), ("gradual", 1.0, 0.5), ("gradual", 2.0, 0.5), ("gradual", 3.0, 0.5), ("yield", 2.5, 0.0), ("yield", 4.0, 0.0))
TRAIN_LEVELS = (0, 1, 3, 4)
INTERP = 2
EXTRAP = 5
REFERENCE = 0


def sample_participants(rng, n):
    return dict(theta=rng.normal(4.0, 0.8, n), beta=np.exp(rng.normal(np.log(0.8), 0.3, n)), gamma=np.exp(rng.normal(np.log(1.2), 0.5, n)))


def vehicle_future(v0, d0, level):
    """Non-adaptive vehicle after divergence. Returns speed, acceleration and distance over K future steps."""
    fam, dec, floor = LEVELS[level]
    n = len(v0)
    v = np.empty((n, K))
    a = np.empty((n, K))
    d = np.empty((n, K))
    cv, cd = v0.copy(), d0.copy()
    fl = floor * v0
    for k in range(K):
        nv = np.maximum(cv - dec * DT, fl)
        a[:, k] = (nv - cv) / DT
        cd = np.maximum(cd - (cv + nv) / 2 * DT, 0.0)
        cv = nv
        v[:, k] = cv
        d[:, k] = cd
    return v, a, d


def _tta(d, v):
    return np.minimum(d / np.maximum(v, 0.1), 20.0)


def _state(e, crossed):
    s = np.where(e < THRESH[0], 0, np.where(e < THRESH[1], 1, np.where(e < THRESH[2], 2, 3)))
    return np.where(crossed, 4, s)


def _evidence_step(e, tta, acc, v, th, be, ga, rng, noise=None):
    yld = np.maximum(-acc, 0.0) / 3.0 + (v < 1.0) * 1.0
    drift = be * np.tanh((tta - th) / 1.5) + ga * yld
    eps = rng.standard_normal(e.shape) if noise is None else noise
    return e + DT * drift + np.sqrt(DT) * 0.15 * eps


def simulate_future(e, crossed, v0, d0, level, th, be, ga, rng):
    """Roll the future under one profile from a given evidence state."""
    v, a, d = vehicle_future(v0, d0, level)
    S = np.empty((len(e), K), np.int64)
    e, crossed = e.copy(), crossed.copy()
    for k in range(K):
        e = np.where(crossed, e, _evidence_step(e, _tta(d[:, k], v[:, k]), a[:, k], v[:, k], th, be, ga, rng))
        s = _state(e, crossed)
        S[:, k] = s
        crossed = crossed | (s == 3)
    return S, v, a, d


def make_dataset(rng, n_part, trials_per_level, levels):
    """Randomised trials for n_part participants, the given profile levels with trials_per_level each."""
    pp = sample_participants(rng, n_part)
    pid, lev = [], []
    for p in range(n_part):
        for l in levels:
            pid += [p] * trials_per_level
            lev += [l] * trials_per_level
    order = rng.permutation(len(pid))
    pid, lev = np.array(pid)[order], np.array(lev)[order]
    n = len(pid)
    d0 = rng.uniform(35, 70, n)
    v0 = rng.uniform(9, 13, n)
    th, be, ga = pp["theta"][pid], pp["beta"][pid], pp["gamma"][pid]
    # shared pre-divergence phase: constant speed; pedestrian history simulated identically for every assigned profile
    d_hist = np.stack([d0 - v0 * DT * i for i in range(L)], 1)
    e = rng.normal(0.0, 0.05, n)
    crossed = np.zeros(n, bool)
    Sh = np.empty((n, L), np.int64)
    curb = np.empty((n, L))
    x = rng.uniform(1.5, 2.5, n)
    vel = {0: 0.0, 1: 0.05, 2: 0.4, 3: 0.8, 4: 1.2}
    for t in range(L):
        e = np.where(crossed, e, _evidence_step(e, _tta(d_hist[:, t], v0), np.zeros(n), v0, th, be, ga, rng))
        s = _state(e, crossed)
        Sh[:, t] = s
        crossed = crossed | (s == 3)
        x = x - np.vectorize(vel.get)(s) * DT + rng.normal(0, 0.02, n)
        curb[:, t] = x
    look = (rng.random((n, L)) < np.where(Sh >= 1, 0.85, 0.15)).astype(np.float32)
    S, v, a, d = np.empty((n, K), np.int64), np.empty((n, K)), np.empty((n, K)), np.empty((n, K))
    for l in np.unique(lev):
        m = lev == l
        S[m], v[m], a[m], d[m] = simulate_future(e[m], crossed[m], v0[m], d_hist[m, -1], int(l), th[m], be[m], ga[m], rng)
    # candidate profile inputs for every level, per trial
    prof_all = np.empty((n, len(LEVELS), K, 3), np.float32)
    for l in range(len(LEVELS)):
        pv, pa, pd = vehicle_future(v0, d_hist[:, -1], l)
        prof_all[:, l] = np.stack([pv / 15, pa / 4, pd / 60], -1)
    hist = np.stack([curb / 3.0, np.gradient(curb, axis=1) / DT, look, d_hist / 60, np.broadcast_to(v0[:, None] / 15, curb.shape), _tta(d_hist, v0[:, None]) / 20], -1).astype(np.float32)
    s0 = Sh[:, -1]
    return dict(pid=pid, level=lev, hist=hist, hist_states=Sh, S=S, prof_all=prof_all, y=(S == 3).any(1) | (S == 4).any(1), s0=s0, ttc0=_tta(d_hist[:, -1], v0), e=e, crossed=crossed, th=th, be=be, ga=ga, v0=v0, d_t0=d_hist[:, -1], curb_end=curb[:, -1])


def mc_truth(data, levels, rng, draws=200):
    """Simulator P(S_{t+k} = s) per trial, per level, from the trial's true evidence state: (n, n_levels, K, N_STATES)."""
    n = len(data["pid"])
    P = np.empty((n, len(levels), K, N_STATES), np.float32)
    for li, l in enumerate(levels):
        idx = np.repeat(np.arange(n), draws)
        S, *_ = simulate_future(data["e"][idx], data["crossed"][idx], data["v0"][idx], data["d_t0"][idx], l, data["th"][idx], data["be"][idx], data["ga"][idx], rng)
        S = S.reshape(n, draws, K)
        for s in range(N_STATES):
            P[:, li, :, s] = (S == s).mean(1)
    return P


def strata(data, ttc_edges):
    """Stratum id = baseline state x tertile of initial TTC, the granularity used for the observed response contrasts."""
    return np.digitize(data["ttc0"], ttc_edges) * N_STATES + data["s0"]


def observed_contrasts(data, ttc_edges, n_strata, min_n=8):
    """Observed P_{a,k}(s) from randomised trials, per stratum: per (stratum, level, step, state), plus a validity mask."""
    st = strata(data, ttc_edges)
    tot = np.zeros((n_strata, len(LEVELS)), np.float32)
    cnt = np.zeros((n_strata, len(LEVELS), K, N_STATES), np.float32)
    for sid, l, s in zip(st, data["level"], data["S"]):
        tot[sid, l] += 1
        for k, x in enumerate(s):
            cnt[sid, l, k, x] += 1
    return cnt / np.maximum(tot, 1)[..., None, None], (tot >= min_n)

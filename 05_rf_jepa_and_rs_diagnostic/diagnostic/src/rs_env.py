"""ReactGrid-RS: the smallest controlled extension of ReactGrid needed for the responsiveness-vs-stochasticity diagnostic.

The original simulator (pilot_kaggle/src/reactgrid.py) is imported and left unchanged. This module adds a 2x3 design, where
responsiveness and intrinsic stochasticity vary independently, each entity having a behaviour (exo / follower / yielder) and a
stochasticity flag nu (0 deterministic, 1 stochastic):

    E0  predictable exogenous walker    constant velocity, walls reflect
    E1  random exogenous walker         same policy + momentum noise
    F0  deterministic follower          follows the agent with speed proportional to the agent's speed
    F1  stochastic follower             same rule + the same momentum noise as E1
    Y0  deterministic yielder           crosses when the logistic score exceeds a threshold
    Y1  stochastic yielder              same score, crossing drawn from the logistic

All randomness comes from pre-drawn per-entity noise (eps, uni), so common random numbers (CRN) are exact.
"""
import sys

import numpy as np

import reactgrid as R

N = R.N_ENT
CATS = ("E0", "E1", "F0", "F1", "Y0", "Y1")
# code convention shared with the training code: 0 exo, 1 follower, 3 yielder
TYPE_OF_CAT = np.array([0, 0, 1, 1, 3, 3], np.int8)
NU_OF_CAT = np.array([0, 1, 0, 1, 0, 1], np.int8)
Y = dict(c0=-1.9, c1=0.03, c2=2.0, threshold=-2.0)  # score = c0 + c1*gap - c2*closing; Y0 crosses when score > threshold
NOISE = dict(momentum=0.85, scale=0.4, max_speed=1.5)
HIGH_R_CATS = ("F0", "F1", "Y0", "Y1")
HIGH_U_CATS = ("E1", "F1", "Y1")


def init_state(rng, E):
    cat = rng.integers(0, 6, (E, N)).astype(np.int8)
    types = TYPE_OF_CAT[cat]
    pos = rng.uniform(6, R.SIZE - 6, (E, N, 2)).astype(np.float64)
    side = rng.choice([-1, 1], (E, N)).astype(np.float64)
    ys = types == 3
    pos[..., 1][ys] = np.where(side[ys] < 0, R.CURB[-1], R.CURB[1])
    th = rng.uniform(0, 2 * np.pi, (E, N))
    walk = np.stack([np.cos(th), np.sin(th)], -1) * rng.uniform(0.5, 1.2, (E, N, 1))  # initial velocity, used by E0/E1
    return dict(ag=rng.uniform(6, R.SIZE - 6, (E, 2)), pos=pos, walk=walk, type=types, cat=cat, nu=NU_OF_CAT[cat].astype(np.float64),
                crossing=np.zeros((E, N), bool), side=side)


def copy_state(s):
    return {k: v.copy() for k, v in s.items()}


def step(s, a, eps, uni):
    s = copy_state(s)
    v_ag = np.clip(a, -1, 1) * R.A_SPEED
    d = s["ag"][:, None] - s["pos"]
    dist = np.maximum(np.linalg.norm(d, axis=-1), 1e-6)
    dhat = d / dist[..., None]
    t, nu = s["type"], s["nu"][..., None]
    w = np.where(nu > 0, NOISE["momentum"] * s["walk"] + NOISE["scale"] * eps, s["walk"])  # deterministic walkers keep their velocity
    sp = np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-6)
    w = w * np.minimum(1.0, NOISE["max_speed"] / sp)
    s["walk"] = w
    ag_speed = np.linalg.norm(v_ag, axis=-1)[:, None, None]
    closing = np.maximum(0.0, -(v_ag[:, None] * dhat).sum(-1))
    v = np.where((t == 1)[..., None], dhat * 1.2 * ag_speed + nu * w, w)
    y = t == 3
    score = Y["c0"] + Y["c1"] * dist - Y["c2"] * closing
    go = np.where(s["nu"] > 0, uni < R.logistic(score), score > Y["threshold"])
    start = y & ~s["crossing"] & go
    s["crossing"] = s["crossing"] | start
    cr = y & s["crossing"]
    wait = y & ~s["crossing"]
    v[wait] = np.stack([0.3 * (nu[wait][:, 0]) * w[wait][:, 0], np.zeros(wait.sum())], -1)
    v[cr] = np.stack([np.zeros(cr.sum()), -s["side"][cr] * 1.5], -1)
    pos = s["pos"] + v
    far = np.where(s["side"] < 0, R.CURB[1], R.CURB[-1])
    done = cr & (((s["side"] < 0) & (pos[..., 1] >= far)) | ((s["side"] > 0) & (pos[..., 1] <= far)))
    pos[..., 1][done] = far[done]
    s["crossing"] = s["crossing"] & ~done
    s["side"] = np.where(done, -s["side"], s["side"])
    out = (pos < R.MARGIN) | (pos > R.SIZE - R.MARGIN)
    s["walk"] = np.where(out, -s["walk"], s["walk"])
    s["pos"] = np.clip(pos, R.MARGIN, R.SIZE - R.MARGIN)
    s["ag"] = np.clip(s["ag"] + v_ag, R.MARGIN, R.SIZE - R.MARGIN)
    return s


def generate(E, T, sigma, seed, look=True, keep_state_from=None):
    rng = np.random.default_rng(seed)
    s = init_state(rng, E)
    frames = np.empty((E, T, R.SIZE, R.SIZE, 3), np.uint8)
    act = np.empty((E, T, 2), np.float32)
    pos = np.empty((E, T, N + 1, 2), np.float32)
    goals = rng.uniform(6, R.SIZE - 6, (E, 2))
    tleft = np.zeros(E, np.int64)
    eps = rng.standard_normal((E, T + 16, N, 2)).astype(np.float32)
    uni = rng.random((E, T + 16, N)).astype(np.float32)
    snaps = []
    for t in range(T):
        frames[:, t] = R.render(dict(ag=s["ag"], pos=s["pos"], type=s["type"]), look)
        pos[:, t, 0] = s["ag"]
        pos[:, t, 1:] = s["pos"]
        if keep_state_from is not None:
            snaps.append({k: v[keep_state_from:].copy() for k, v in s.items()})
        act[:, t] = R.goal_policy(s, goals, sigma, rng, tleft)
        s = step(s, act[:, t], eps[:, t], uni[:, t])
    out = dict(frames=frames, act=act, pos=pos, types=s["type"].astype(np.int8), cat=s["cat"], kap=np.ones_like(s["nu"], np.float32))
    if keep_state_from is not None:
        out.update(snaps=snaps, eps=eps[keep_state_from:], uni=uni[keep_state_from:])
    return out


def make_plans(s0, H, rng):
    """Plan 0 is filled with the logged actions by the caller; plans 1-8 are approach, retreat, stop, circle and 4 random."""
    d = np.linalg.norm(s0["pos"] - s0["ag"][:, None], axis=-1)
    nn = np.take_along_axis(s0["pos"], d.argmin(1)[:, None, None].repeat(2, -1), 1)[:, 0]
    return R.make_plans(s0, H, rng, nn)


def counterfactual_set(data, n_states, H, seed, K=16):
    """Held-out states x 9 plans (0 = logged, 1-8 intervened) x K noise draws.
    The K noise draws are shared across the 9 plans (common random numbers); noise draw 0 is the logged noise."""
    rng = np.random.default_rng(seed)
    n_ep = len(data["eps"])
    T = data["act"].shape[1]
    te0 = data["act"].shape[0] - n_ep
    ep = rng.integers(0, n_ep, n_states)
    t = rng.integers(16, T - H - 1, n_states)
    keys = data["snaps"][0].keys()
    s0 = {k: np.stack([data["snaps"][int(tt)][k][e] for e, tt in zip(ep, t)]) for k in keys}
    plans8 = make_plans(s0, H, rng)
    plans = np.empty((n_states, 9, H, 2), np.float32)
    plans[:, 0] = np.stack([data["act"][te0 + e, tt : tt + H] for e, tt in zip(ep, t)])
    plans[:, 1:] = plans8
    truth = np.empty((n_states, 9, K, H, N + 1, 2), np.float32)
    eps_k = np.empty((K, n_states, H, N, 2), np.float32)
    uni_k = np.empty((K, n_states, H, N), np.float32)
    eps_k[0] = np.stack([data["eps"][e, tt : tt + H] for e, tt in zip(ep, t)])
    uni_k[0] = np.stack([data["uni"][e, tt : tt + H] for e, tt in zip(ep, t)])
    eps_k[1:] = rng.standard_normal(eps_k[1:].shape)
    uni_k[1:] = rng.random(uni_k[1:].shape)
    for j in range(9):
        for k in range(K):
            s = copy_state(s0)
            for h in range(H):
                s = step(s, plans[:, j, h], eps_k[k, :, h], uni_k[k, :, h])
                truth[:, j, k, h, 0] = s["ag"]
                truth[:, j, k, h, 1:] = s["pos"]
    return dict(ep=ep, t=t, plans=plans, truth=truth, cat=s0["cat"].astype(np.int8), types=s0["type"].astype(np.int8))


def gt_quantities(truth):
    """Simulator ground truth at h = H, per state and entity (6 non-agent entities).
    R: mean over plan pairs of the CRN-paired displacement E_w |x_j(w) - x_j'(w)|.
    U: mean over plans of the RMS pairwise dispersion across noise draws, sqrt(E_{w,w'} |x_j(w) - x_j(w')|^2 / 2)."""
    x = truth[:, :, :, -1, 1:]  # (S,J,K,6,2)
    S, J, K, Ne, _ = x.shape
    iu = np.triu_indices(J, 1)
    Rv = np.linalg.norm(x[:, iu[0]] - x[:, iu[1]], axis=-1).mean((1, 2))  # (S,6)
    ku = np.triu_indices(K, 1)
    Uv = np.sqrt((((x[:, :, ku[0]] - x[:, :, ku[1]]) ** 2).sum(-1)).mean(2) / 2.0).mean(1)  # (S,6)
    return Rv, Uv


def test_crn_exact():
    """Replaying a stored state with the same noise and actions reproduces the logged trajectory."""
    d = generate(8, 60, 0.3, 3, look=True, keep_state_from=0)
    s = copy_state(d["snaps"][20])
    for t in range(20, 59):
        s = step(s, d["act"][:, t], d["eps"][:, t], d["uni"][:, t])
        if not np.array_equal(s["pos"], d["snaps"][t + 1]["pos"]):
            return False
    return True

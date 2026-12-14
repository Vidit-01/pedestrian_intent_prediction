"""ReactGrid (pilot.md §1, exp_design.md §1.1): 64x64 top-down 2D world, agent + 6 entities.

Everything is batched over episodes. All randomness after reset comes from pre-drawn per-entity noise
(`eps` for walks, `uni` for yielder decisions), so replaying a state with the same noise is exactly reproducible
and replaying with fresh noise gives independent samples of the stochastic outcome.
Entity types: 0 exo-walker, 1 follower, 2 avoider, 3 yielder.
"""
import numpy as np

SIZE = 64
N_ENT = 6
A_SPEED = 2.0
MARGIN = 3.0
ROAD_Y = (24.0, 40.0)
CURB = {-1: 22.0, 1: 42.0}
AVOID_R = 18.0
COMPOSITIONS = ("all_exo", "all_reactive", "mixed", "lookalike")
YIELD = dict(c0=-5.0, c1=0.1, c2=1.5)  # P(cross now) = logistic(c0 + c1*gap - c2*approach)
TYPE_NAMES = {0: "exo", 1: "follower", 2: "avoider", 3: "yielder"}
COLORS = {0: (230, 90, 60), 1: (60, 200, 90), 2: (70, 120, 240), 3: (240, 220, 60)}
LOOK_COLOR = (200, 120, 200)
AGENT_COLOR = (255, 255, 255)


def logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def sample_types(rng, E, comp):
    if comp == "all_exo":
        return np.zeros((E, N_ENT), np.int8)
    if comp == "all_reactive":
        return rng.integers(1, 4, (E, N_ENT)).astype(np.int8)
    t = rng.integers(0, 4, (E, N_ENT)).astype(np.int8)  # mixed / lookalike: at least one exo and one reactive
    for e in range(E):
        while (t[e] == 0).sum() == 0 or (t[e] != 0).sum() == 0:
            t[e] = rng.integers(0, 4, N_ENT)
    return t


def init_state(rng, E, comp, kappa=0.8, types=None, kappa_arr=None):
    types = sample_types(rng, E, comp) if types is None else types
    pos = rng.uniform(6, SIZE - 6, (E, N_ENT, 2)).astype(np.float64)
    side = rng.choice([-1, 1], (E, N_ENT)).astype(np.float64)
    ysel = types == 3
    pos[..., 1][ysel] = np.where(side[ysel] < 0, CURB[-1], CURB[1])
    kap = np.where(types == 0, 0.0, kappa) if kappa_arr is None else kappa_arr
    return dict(ag=rng.uniform(6, SIZE - 6, (E, 2)), pos=pos, walk=np.zeros((E, N_ENT, 2)), type=types, kap=kap.astype(np.float64),
                crossing=np.zeros((E, N_ENT), bool), side=side)


def copy_state(s):
    return {k: v.copy() for k, v in s.items()}


def index_state(s, idx):
    return {k: v[idx].copy() for k, v in s.items()}


def step(s, a, eps, uni):
    """Advance one step in place on a copy. a (E,2) in [-1,1]; eps (E,6,2) ~ N(0,1); uni (E,6) ~ U(0,1)."""
    s = copy_state(s)
    v_ag = np.clip(a, -1, 1) * A_SPEED
    d = s["ag"][:, None] - s["pos"]
    dist = np.maximum(np.linalg.norm(d, axis=-1), 1e-6)
    dhat = d / dist[..., None]
    w = 0.9 * s["walk"] + 0.15 * eps  # momentum walk
    sp = np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-6)
    w = w * np.minimum(1.0, 1.5 / sp)
    s["walk"] = w
    kap = s["kap"][..., None]
    t = s["type"]
    ag_speed = np.linalg.norm(v_ag, axis=-1)[:, None, None]
    follow = dhat * 1.2 * ag_speed
    closing = np.maximum(0.0, -(v_ag[:, None] * dhat).sum(-1))  # agent's speed component toward the entity
    flee = (dist < AVOID_R) & (closing > 0.1)
    avoid = np.where(flee[..., None], -dhat * 1.2 * closing[..., None], w)
    v = np.where((t == 1)[..., None], kap * follow + (1 - kap) * w, w)
    v = np.where((t == 2)[..., None], kap * avoid + (1 - kap) * w, v)
    # yielders: wait at a curb, P(cross now) = logistic(gap - approach speed), then cross at constant speed
    y = t == 3
    gap = dist
    approach = closing
    p_rule = logistic(YIELD["c0"] + YIELD["c1"] * gap - YIELD["c2"] * approach)
    p0 = logistic(YIELD["c0"] + YIELD["c1"] * 20.0)
    p = s["kap"] * p_rule + (1 - s["kap"]) * p0
    start = y & ~s["crossing"] & (uni < p)
    s["crossing"] = s["crossing"] | start
    cr = y & s["crossing"]
    wait = y & ~s["crossing"]
    v[wait] = np.stack([0.3 * w[wait][:, 0], np.zeros(wait.sum())], -1)
    v[cr] = np.stack([np.zeros(cr.sum()), -s["side"][cr] * 1.5], -1)
    pos = s["pos"] + v
    # finish a crossing at the far curb
    far = np.where(s["side"] < 0, CURB[1], CURB[-1])
    done = cr & (((s["side"] < 0) & (pos[..., 1] >= far)) | ((s["side"] > 0) & (pos[..., 1] <= far)))
    pos[..., 1][done] = far[done]
    s["crossing"] = s["crossing"] & ~done
    s["side"] = np.where(done, -s["side"], s["side"])
    # walls: reflect the walk component, clip positions
    out = (pos < MARGIN) | (pos > SIZE - MARGIN)
    s["walk"] = np.where(out, -s["walk"], s["walk"])
    s["pos"] = np.clip(pos, MARGIN, SIZE - MARGIN)
    s["ag"] = np.clip(s["ag"] + v_ag, MARGIN, SIZE - MARGIN)
    return s


# ------------------------------------------------------------------------------------------ logging policy
def goal_policy(s, goals, sigma, rng, tleft):
    """Scripted goal-seeker + Gaussian exploration noise sigma. Mutates goals/tleft."""
    E = len(s["ag"])
    d = goals - s["ag"]
    dist = np.linalg.norm(d, axis=-1)
    rs = (dist < 3.0) | (tleft <= 0)
    if rs.any():
        goals[rs] = rng.uniform(6, SIZE - 6, (rs.sum(), 2))
        tleft[rs] = 40
        d = goals - s["ag"]
        dist = np.linalg.norm(d, axis=-1)
    tleft -= 1
    a = d / np.maximum(dist, 1e-6)[:, None]
    return np.clip(a + sigma * rng.standard_normal((E, 2)), -1, 1)


# ------------------------------------------------------------------------------------------ rendering
def _alpha(dx, dy, shape, r=3.0):
    if shape == 0:  # disc
        return np.clip(r + 0.5 - np.sqrt(dx**2 + dy**2), 0, 1)
    if shape == 1:  # diamond
        return np.clip(r + 1.0 - (np.abs(dx) + np.abs(dy)) / 1.2, 0, 1)
    if shape == 2:  # square
        return np.clip(r + 0.2 - np.maximum(np.abs(dx), np.abs(dy)), 0, 1)
    return np.clip(r + 0.5 - np.maximum(np.abs(dx) * 1.3 + dy * 0.7, -dy), 0, 1)  # triangle


OFF = np.arange(-6, 7)
_OX, _OY = np.meshgrid(OFF, OFF)


def _stamp(img, xy, shape, color, r=3.0):
    if len(xy) == 0:
        return
    e = xy[0]
    p = xy[1]
    cx = np.floor(p[:, 0]).astype(np.int64)
    cy = np.floor(p[:, 1]).astype(np.int64)
    xs = cx[:, None, None] + _OX
    ys = cy[:, None, None] + _OY
    a = _alpha(xs + 0.5 - p[:, 0][:, None, None], ys + 0.5 - p[:, 1][:, None, None], shape, r)
    ok = (xs >= 0) & (xs < SIZE) & (ys >= 0) & (ys < SIZE) & (a > 0)
    n, ix, iy = np.nonzero(ok)
    ee = e[n]
    aa = a[n, ix, iy][:, None]
    yy, xx = ys[n, ix, iy], xs[n, ix, iy]
    img[ee, yy, xx] = (1 - aa) * img[ee, yy, xx] + aa * np.array(color, np.float32)


_BG = np.full((SIZE, SIZE, 3), 25, np.float32)
_BG[int(ROAD_Y[0]) : int(ROAD_Y[1])] = 60


def render(s, look):
    E = len(s["ag"])
    img = np.broadcast_to(_BG, (E, SIZE, SIZE, 3)).copy()
    for k in range(N_ENT):
        for tp in range(4):
            sel = np.nonzero(s["type"][:, k] == tp)[0]
            if len(sel):
                _stamp(img, (sel, s["pos"][sel, k]), 0 if look else [0, 1, 2, 3][tp], LOOK_COLOR if look else COLORS[tp])
    _stamp(img, (np.arange(E), s["ag"]), 0, AGENT_COLOR, r=4.0)
    return img.round().astype(np.uint8)


# ------------------------------------------------------------------------------------------ dataset generation
def generate(E, T, comp, sigma, seed, kappa=0.8, kappa_grid=None, keep_state_from=None):
    """Roll out E episodes. Returns frames, actions, positions (agent first), types, kappas and,
    for episodes >= keep_state_from, per-step state snapshots + the noise needed for exact replay."""
    rng = np.random.default_rng(seed)
    types = sample_types(rng, E, comp)
    kap = None
    if kappa_grid is not None:
        kap = np.where(types == 0, 0.0, rng.choice(kappa_grid, types.shape))
    s = init_state(rng, E, comp, kappa, types, kap)
    look = comp == "lookalike"
    frames = np.empty((E, T, SIZE, SIZE, 3), np.uint8)
    act = np.empty((E, T, 2), np.float32)
    pos = np.empty((E, T, N_ENT + 1, 2), np.float32)
    goals = rng.uniform(6, SIZE - 6, (E, 2))
    tleft = np.zeros(E, np.int64)
    eps = rng.standard_normal((E, T + 16, N_ENT, 2)).astype(np.float32)
    uni = rng.random((E, T + 16, N_ENT)).astype(np.float32)
    snaps = []
    for t in range(T):
        frames[:, t] = render(s, look)
        pos[:, t, 0] = s["ag"]
        pos[:, t, 1:] = s["pos"]
        if keep_state_from is not None:
            snaps.append(index_state(s, np.arange(keep_state_from, E)))
        act[:, t] = goal_policy(s, goals, sigma, rng, tleft)  # float32, so replay from the stored actions is exact
        s = step(s, act[:, t], eps[:, t], uni[:, t])
    out = dict(frames=frames, act=act, pos=pos, types=types, kap=s["kap"].astype(np.float32))
    if keep_state_from is not None:
        out["snaps"] = snaps
        out["eps"] = eps[keep_state_from:]
        out["uni"] = uni[keep_state_from:]
    return out


# ------------------------------------------------------------------------------------------ counterfactual sets
def make_plans(s, H, rng, nearest_pos):
    """8 intervened action sequences (approach, retreat, stop, circle, 4 random) for E states: (E,8,H,2)."""
    E = len(s["ag"])
    plans = np.zeros((E, 8, H, 2), np.float32)
    ag0 = s["ag"]
    d = nearest_pos - ag0
    u = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-6)
    plans[:, 0] = u[:, None]
    plans[:, 1] = -u[:, None]
    # plans[:, 2] stays zero (stop)
    th0 = np.arctan2(u[:, 1], u[:, 0])
    ks = np.arange(H) * (np.pi / 6) + np.pi / 2
    plans[:, 3, :, 0] = np.cos(th0[:, None] + ks)
    plans[:, 3, :, 1] = np.sin(th0[:, None] + ks)
    for j in range(4, 8):
        n = rng.standard_normal((E, H, 2))
        for h in range(1, H):
            n[:, h] = 0.7 * n[:, h - 1] + 0.3 * n[:, h]
        plans[:, j] = np.clip(n, -1, 1)
    return plans


def counterfactual_set(data, n_states, H, seed, n_samples=16):
    """data: output of generate(...) with snaps from the test episodes. Returns held-out states and true futures:
    positions (n_states, 8, n_samples, H, 7, 2); sample 0 uses the logged noise, the rest fresh noise."""
    rng = np.random.default_rng(seed)
    n_ep = len(data["eps"])
    T = data["act"].shape[1]
    ep = rng.integers(0, n_ep, n_states)
    t = rng.integers(16, T - H - 1, n_states)
    keys = data["snaps"][0].keys()
    s0 = {k: np.stack([data["snaps"][int(tt)][k][e] for e, tt in zip(ep, t)]) for k in keys}
    d = np.linalg.norm(s0["pos"] - s0["ag"][:, None], axis=-1)
    nn = np.take_along_axis(s0["pos"], d.argmin(1)[:, None, None].repeat(2, -1), 1)[:, 0]
    plans = make_plans(s0, H, rng, nn)
    truth = np.empty((n_states, 8, n_samples, H, N_ENT + 1, 2), np.float32)
    for j in range(8):
        for m in range(n_samples):
            s = copy_state(s0)
            for h in range(H):
                if m == 0:
                    eps = data["eps"][ep, t + h]
                    uni = data["uni"][ep, t + h]
                else:
                    eps = rng.standard_normal((n_states, N_ENT, 2))
                    uni = rng.random((n_states, N_ENT))
                s = step(s, plans[:, j, h], eps, uni)
                truth[:, j, m, h, 0] = s["ag"]
                truth[:, j, m, h, 1:] = s["pos"]
    return dict(ep=ep, t=t, plans=plans, truth=truth, types=s0["type"].astype(np.int8), kap=s0["kap"].astype(np.float32))


# ------------------------------------------------------------------------------------------ unit tests (pilot.md Step 1)
def _binned_mi(actions, moves, n_shuffle=20, rng=None):
    """Plug-in I(move bin; action bin), corrected by shuffling actions (removes the finite-sample bias)."""
    rng = rng or np.random.default_rng(0)

    def mi(a, m):
        J = np.zeros((a.max() + 1, m.max() + 1))
        np.add.at(J, (a, m), 1)
        J /= J.sum()
        pa, pm = J.sum(1, keepdims=True), J.sum(0, keepdims=True)
        nz = J > 0
        return float((J[nz] * np.log(J[nz] / (pa @ pm)[nz])).sum())

    raw = mi(actions, moves)
    return raw - np.mean([mi(rng.permutation(actions), moves) for _ in range(n_shuffle)])


def test_reactivity_mi(n_states=120, n_actions=9, n_rep=10, seed=0):
    """Empirical I(entity move; a | state) from ~10k random-action one-step rollouts (avoiders placed near the agent)."""
    rng = np.random.default_rng(seed)
    res = {}
    ang = np.linspace(0, 2 * np.pi, n_actions - 1, endpoint=False)
    A = np.vstack([[0.0, 0.0], np.c_[np.cos(ang), np.sin(ang)]])
    for tp, name in ((0, "exo"), (1, "follower"), (2, "avoider")):
        mis = []
        for st in range(n_states):
            s0 = init_state(rng, 1, "mixed", 1.0, np.full((1, N_ENT), tp, np.int8))
            if tp == 2:  # within the avoidance radius, where the reaction is defined
                s0["pos"][0] = s0["ag"][0] + rng.normal(0, 5, (N_ENT, 2))
            for k in (0,):
                act, mv = [], []
                for ai in range(n_actions):
                    for r in range(n_rep):
                        s = step(s0, A[ai][None], rng.standard_normal((1, N_ENT, 2)), rng.random((1, N_ENT)))
                        dm = s["pos"][0, k] - s0["pos"][0, k]
                        mv.append(int(np.floor((np.arctan2(dm[1], dm[0]) + np.pi) / (2 * np.pi) * 8)) % 8 * 2 + int(np.linalg.norm(dm) > 0.75))
                        act.append(ai)
                mis.append(_binned_mi(np.array(act), np.array(mv), 5, rng))
        res[name] = float(np.mean(mis))
    return res


def test_yielder_logistic(n=40000, seed=1):
    """Empirical P(start crossing) in bins of the logistic score vs. the specified logistic (kappa = 1)."""
    rng = np.random.default_rng(seed)
    types = np.full((n, N_ENT), 3, np.int8)
    s = init_state(rng, n, "mixed", 1.0, types)
    a = rng.uniform(-1, 1, (n, 2))
    n2 = step(s, a, rng.standard_normal((n, N_ENT, 2)), rng.random((n, N_ENT)))
    started = n2["crossing"][:, 0] | (n2["side"][:, 0] != s["side"][:, 0])
    d = s["ag"] - s["pos"][:, 0]
    dist = np.maximum(np.linalg.norm(d, axis=-1), 1e-6)
    v_ag = np.clip(a, -1, 1) * A_SPEED
    approach = np.maximum(0.0, -(v_ag * (d / dist[:, None])).sum(-1))
    score = YIELD["c0"] + YIELD["c1"] * dist - YIELD["c2"] * approach
    p = logistic(score)
    edges = np.quantile(p, np.linspace(0, 1, 11))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p <= hi)
        rows.append((float(p[m].mean()), float(started[m].mean()), int(m.sum())))
    emp, pred = np.array([r[1] for r in rows]), np.array([r[0] for r in rows])
    return dict(bins=rows, max_abs_gap=float(np.abs(emp - pred).max()), corr=float(np.corrcoef(emp, pred)[0, 1]))


def test_reset(seed=2, T=60):
    """Replaying from a snapshot with the same noise reproduces the trajectory exactly."""
    data = generate(8, T, "mixed", 0.3, seed, keep_state_from=0)
    t0 = 20
    s = copy_state(data["snaps"][t0])
    for t in range(t0, T):
        s = step(s, data["act"][:, t], data["eps"][:, t], data["uni"][:, t])
        if t + 1 < T:
            if not (np.array_equal(s["pos"], data["snaps"][t + 1]["pos"]) and np.array_equal(s["ag"], data["snaps"][t + 1]["ag"])):
                return False
    return True

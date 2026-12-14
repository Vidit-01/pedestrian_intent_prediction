"""Shared statistics for the "Seeing or Reasoning?" study.
AUC with clip-cluster bootstrap (primary, 2,000 resamples), track bootstrap and DeLong (sensitivity)."""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

B = 2000
SEED = 0


def auc(y, s):
    """Mann–Whitney AUC with average ranks for ties (identical to sklearn's roc_auc_score)."""
    y, s = np.asarray(y), np.asarray(s, float)
    m = ~np.isnan(s)
    y, s = y[m].astype(bool), s[m]
    npos = int(y.sum()); nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return np.nan
    r = stats.rankdata(s)
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def _delong_comps(y, s):
    pos, neg = s[y], s[~y]
    cmp = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    return cmp.mean(), cmp.mean(1), cmp.mean(0)


def delong_ci(y, s):
    y = np.asarray(y).astype(bool); s = np.asarray(s, float)
    if y.sum() < 2 or (~y).sum() < 2:
        return [np.nan, np.nan]
    A, V, W = _delong_comps(y, s)
    se = np.sqrt(np.var(V, ddof=1) / len(V) + np.var(W, ddof=1) / len(W))
    return [float(A - 1.96 * se), float(A + 1.96 * se)]


def delong_diff(y, a, b):
    y = np.asarray(y).astype(bool)
    A, Va, Wa = _delong_comps(y, np.asarray(a, float)); Bb, Vb, Wb = _delong_comps(y, np.asarray(b, float))
    S = np.cov(np.vstack([Va, Vb])) / len(Va) + np.cov(np.vstack([Wa, Wb])) / len(Wa)
    se = np.sqrt(max(S[0, 0] + S[1, 1] - 2 * S[0, 1], 1e-12))
    d = A - Bb
    return dict(ci=[float(d - 1.96 * se), float(d + 1.96 * se)], p=float(2 * stats.norm.sf(abs(d / se))))


def _pct(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) > 20 else [np.nan, np.nan]


def _boot_idx(clips, kind, rng):
    clips = np.asarray(clips)
    if kind == "track":
        n = len(clips)
        return [rng.integers(0, n, n) for _ in range(B)]
    uc = np.unique(clips)
    members = {c: np.flatnonzero(clips == c) for c in uc}
    return [np.concatenate([members[c] for c in rng.choice(uc, len(uc))]) for _ in range(B)]


def auc_ci(y, s, clips):
    """Point AUC + clip-cluster CI (primary) + track-bootstrap CI + DeLong CI, with n / positives / clips."""
    y = np.asarray(y); s = np.asarray(s, float); clips = np.asarray(clips)
    m = ~np.isnan(s)
    y, s, clips = y[m], s[m], clips[m]
    out = dict(auc=auc(y, s), n=int(len(y)), pos=int(y.sum()), clips=int(len(np.unique(clips))),
               pos_rate=round(float(y.mean()), 4) if len(y) else np.nan)
    if len(y) == 0 or y.min() == y.max():
        return {**out, "ci_clip": [np.nan] * 2, "ci_track": [np.nan] * 2, "ci_delong": [np.nan] * 2}
    for kind in ("clip", "track"):
        rng = np.random.default_rng(SEED)
        out[f"ci_{kind}"] = _pct([auc(y[i], s[i]) for i in _boot_idx(clips, kind, rng)])
    out["ci_delong"] = delong_ci(y, s)
    return out


def diff_ci(y, a, b, clips):
    """Paired AUC(a) − AUC(b) on the same tracks: clip-cluster CI (primary), track CI, DeLong CI and p."""
    y = np.asarray(y); a = np.asarray(a, float); b = np.asarray(b, float); clips = np.asarray(clips)
    m = ~(np.isnan(a) | np.isnan(b))
    y, a, b, clips = y[m], a[m], b[m], clips[m]
    out = dict(diff=auc(y, a) - auc(y, b), n=int(len(y)), pos=int(y.sum()), clips=int(len(np.unique(clips))))
    if len(y) == 0 or y.min() == y.max():
        return out
    for kind in ("clip", "track"):
        rng = np.random.default_rng(SEED)
        out[f"ci_{kind}"] = _pct([auc(y[i], a[i]) - auc(y[i], b[i]) for i in _boot_idx(clips, kind, rng)])
    dl = delong_diff(y, a, b)
    out["ci_delong"], out["p_delong"] = dl["ci"], dl["p"]
    return out


def fmt(r, key="auc"):
    """'0.712 [0.60, 0.81]' using the clip-cluster CI."""
    v = r.get(key, np.nan)
    if v is None or np.isnan(v):
        return "n/a"
    c = r.get("ci_clip", [np.nan, np.nan])
    return f"{v:+.3f} [{c[0]:+.2f}, {c[1]:+.2f}]" if key == "diff" else f"{v:.3f} [{c[0]:.2f}, {c[1]:.2f}]"

"""Combination of the three model families, its prediction ranges and the reconciled version.

FM = mean of the three foundation-model medians; combination = (ridge + LightGBM + FM) / 3, always in logs.
"""
import numpy as np

import analysis
import core
import run_local as R

SMALL = ("chronos2", "timesfm3", "chronos3s")
PRED = R.OUT


def load(target, model, level, what="P"):
    f = PRED / f"{target}_{model}_{level}.npz"
    small = core.RESULTS / "forecasts" / f.name
    if what == "P" and not f.exists() and small.exists():               # a fresh copy of the repository has only these, rounded to 0.01 %
        with np.load(small) as z:
            return np.where(z["step"] == -32768, np.nan, z["ref"][:, :, None].astype(float) + z["step"] * 1e-4)
    with np.load(f) as z:
        return z[what].astype(float)


def fm(target, level, what="P"):
    """Mean of the three medians, or (what='Q') of the three sets of deciles."""
    return np.mean([load(target, m, level, what) for m in SMALL], axis=0)


def combination(target, level):
    if not (PRED / f"{target}_ridge_{level}.npz").exists():
        return load(target, "combination", level)
    return (load(target, "ridge", level) + load(target, "gbm", level) + fm(target, level)) / 3


def reconcile(F, P, every=28, window=365, least=150):
    """Energy only: moves the 40 forecasts so that areas add up to regions and to India (minimum-trace projection).

    The covariance of the errors (in GWh) comes from forecasts whose outcome was known on the first origin of each block,
    shrunk towards its diagonal (Schaefer and Strimmer 2005 intensity).
    """
    S = np.zeros((40, 34))
    S[:34] = np.eye(34)
    for i, (r, m) in enumerate(core.AREAS.items()):
        S[34 + i, [core.ALL34.index(a) for a in m]] = 1
    S[39] = 1
    G = np.exp(P)
    E = F.Y - G
    out = np.full_like(P, np.nan)
    for a in range(0, len(P), every):
        for k in range(P.shape[2]):
            hi = a - (k + 1)
            e = E[max(0, hi - window + 1):hi + 1, :, k] if hi >= 0 else E[:0, :, k]
            e = e[np.isfinite(e).all(1)]
            if len(e) < least:
                continue
            sd = e.std(0) + 1e-9
            z = (e - e.mean(0)) / sd
            n = len(z)
            c = z.T @ z / n
            v = ((z[:, :, None] * z[:, None, :] - c) ** 2).sum(0) / (n * (n - 1))
            off = ~np.eye(40, dtype=bool)
            lam = np.clip(v[off].sum() / (c[off] ** 2).sum(), 0, 1)
            W = (c * (1 - lam) + np.eye(40) * lam) * sd[:, None] * sd[None]
            Wi = np.linalg.inv(W)
            M = S @ np.linalg.solve(S.T @ Wi @ S, S.T @ Wi)
            g = G[a:a + every, :, k] @ M.T
            out[a:a + every, :, k] = np.log(np.maximum(g, 1e-3 * G[a:a + every, :, k]))
    return out


def ranges(F, P):
    """Log deciles of a point forecast from its own past errors."""
    return P[..., None] + analysis.error_deciles(F, P)

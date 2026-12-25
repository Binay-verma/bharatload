"""Scores, tests and prediction ranges. Every function works on arrays [origin, series, horizon] of log forecasts."""
import numpy as np
import pandas as pd
from scipy import stats

import core

LEVELS = np.arange(1, 10) / 10
N34 = len(core.ALL34)


class Frame:
    """Actual values, scales and masks lined up with the origins of a prediction file."""

    def __init__(self, C, org, first="2023-01-01", last=None):
        self.C, self.org = C, org
        A = C.Yact[C.names].to_numpy()
        n = C.n
        self.Y = np.full((len(org), len(C.names), core.H), np.nan)
        self.date = np.empty((len(org), core.H), dtype="datetime64[D]")
        for k in range(core.H):
            T = org + k + 1
            ok = T < n
            self.Y[ok, :, k] = A[T[ok]]
            self.date[:, k] = C.long[np.minimum(T, len(C.long) - 1)].values.astype("datetime64[D]")
        self.scale = np.stack([core.mase_scale(C.Yact[s], org) for s in C.names], 1)
        d = pd.to_datetime(self.date.ravel()).values.reshape(self.date.shape)
        last = last or C.idx[-1]
        self.test = (d >= np.datetime64(first)) & (d <= np.datetime64(pd.Timestamp(last)))
        T = org[:, None] + np.arange(1, core.H + 1)[None]
        self.festival = C.typed[np.minimum(T, len(C.long) - 1)].any(-1)

    def ae(self, P):                                   # absolute error, only on scored test days
        e = np.abs(np.exp(P) - self.Y)
        return np.where(self.test[:, None, :], e, np.nan)

    def scaled(self, P):
        return self.ae(P) / self.scale[:, :, None]

    def pct(self, P):
        return self.ae(P) / self.Y * 100


def table(F, preds, hs=(1, 2, 3, 5, 7, 10, 14), series=slice(0, N34), what="scaled", mask=None):
    out = {}
    for k, P in preds.items():
        e = getattr(F, what)(P)[:, series]
        if mask is not None:
            e = np.where(mask[:, None, :], e, np.nan)
        out[k] = [np.nanmean(e[:, :, h - 1]) for h in hs]
    return pd.DataFrame(out, index=[f"h{h}" for h in hs]).T


# ------------------------------------------------------------------ tests
def newey_west(d, lags=28):
    """Mean of a daily series and its standard error with Bartlett weights. Days without a value stay in place as gaps,
    so that two days count as neighbours only when they really are."""
    ok = np.isfinite(d)
    n = int(ok.sum()); m = d[ok].mean()
    u = np.where(ok, d - m, 0.0)
    v = u @ u
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k])
    return m, np.sqrt(max(v, 1e-300)) / n, n


def daily_difference(F, A, B, h, series=slice(0, N34), mask=None, what="scaled"):
    """One value per target day: mean over the areas of loss(A) - loss(B). Negative: A is better."""
    d = getattr(F, what)(A)[:, series, h - 1] - getattr(F, what)(B)[:, series, h - 1]
    if mask is not None:
        d = np.where(mask[:, h - 1][:, None], d, np.nan)
    with np.errstate(all="ignore"):
        return np.nanmean(d, axis=1)


def test(F, A, B, h, side="less", **kw):
    return test_series(daily_difference(F, A, B, h, **kw), side)


def test_series(d, side="less"):
    m, se, n = newey_west(d)
    t = m / se
    p = stats.t.cdf(t, n - 1) if side == "less" else 2 * stats.t.sf(abs(t), n - 1)
    return dict(mean=m, se=se, t=t, p=p, days=n)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j])); out[j] = run
    return out


def bh(p):
    p = np.asarray(p, float); o = np.argsort(p)[::-1]; m = len(p); out = np.empty(m); run = 1.0
    for i, j in enumerate(o):
        run = min(run, p[j] * m / (m - i)); out[j] = run
    return out


def rel_ci(F, A, B, h, series=slice(0, N34), mask=None, what="scaled", draws=5000, block=28, seed=0):
    """Relative change of the mean loss, 100 * (A / B - 1), with a moving-block bootstrap interval over days."""
    a, b = getattr(F, what)(A)[:, series, h - 1], getattr(F, what)(B)[:, series, h - 1]
    both = np.isfinite(a) & np.isfinite(b)
    if mask is not None:
        both &= mask[:, h - 1][:, None]
    a, b = np.where(both, a, 0).sum(1), np.where(both, b, 0).sum(1)
    use = both.any(1); a, b = a[use], b[use]
    n = len(a); rng = np.random.default_rng(seed)
    k = int(np.ceil(n / block))
    s = rng.integers(0, max(n - block + 1, 1), (draws, k))
    ix = (s[:, :, None] + np.arange(block)[None, None]).reshape(draws, -1)[:, :n] % n
    r = a[ix].sum(1) / b[ix].sum(1) - 1
    lo, hi = np.percentile(r, [2.5, 97.5])
    return 100 * (a.sum() / b.sum() - 1), 100 * lo, 100 * hi


# ------------------------------------------------------------------ prediction ranges
def error_deciles(F, P, window=365, least=150):
    """Deciles of the forecast's own log errors for the same series and horizon, known at each origin.
    Returns [origin, series, horizon, 9] to be added to P."""
    O, S, HH = P.shape
    r = (np.log(F.Y) - P).astype(np.float32)
    out = np.full((O, S, HH, 9), np.nan, np.float32)
    pad = np.full((window, S), np.nan, np.float32)
    for k in range(HH):
        h = k + 1                                      # origin i knows the outcome of forecasts made up to i - h
        x = np.concatenate([pad, r[:, :, k]])          # window for origin i: rows i - h - window + 1 .. i - h of r
        first = max(h + least - 1, 0)
        if first >= O:
            continue
        w = np.lib.stride_tricks.sliding_window_view(x, window, axis=0)      # [start, series, window]
        i = np.arange(first, O)
        v = np.sort(w[i - h + 1], axis=-1)             # NaN goes to the end
        n = np.isfinite(v).sum(-1)
        for q, l in enumerate(LEVELS):                 # linear interpolation, as np.nanquantile does
            pos = np.maximum(n - 1, 0) * l
            lo = np.floor(pos).astype(int); hi = np.minimum(lo + 1, np.maximum(n - 1, 0))
            a, b = np.take_along_axis(v, lo[..., None], -1)[..., 0], np.take_along_axis(v, hi[..., None], -1)[..., 0]
            out[i, :, k, q] = np.where(n > 0, a + (b - a) * (pos - lo), np.nan)
    return out


def error_deciles_at(F, P, i, window=365, least=150):
    """The same for one origin only: [series, horizon, 9]."""
    out = np.full((P.shape[1], P.shape[2], 9), np.nan)
    for k in range(P.shape[2]):
        hi = i - (k + 1)
        r = np.log(F.Y[max(0, hi - window + 1):hi + 1, :, k]) - P[max(0, hi - window + 1):hi + 1, :, k]
        if len(r) >= least:
            with np.errstate(all="ignore"):
                out[:, k] = np.nanquantile(r, LEVELS, axis=0).T
    return out


def crps(F, Q):
    """Mean pinball loss over nine deciles times two, scaled. Q: log deciles."""
    q = np.exp(Q); y = F.Y[..., None]
    e = y - q
    l = np.maximum(LEVELS * e, (LEVELS - 1) * e).mean(-1) * 2
    return np.where(F.test[:, None, :], l, np.nan) / F.scale[:, :, None]


def coverage(F, Q, lo=0, hi=8):
    y = np.log(F.Y)
    c = (y >= Q[..., lo]) & (y <= Q[..., hi])
    return np.where(np.isfinite(y) & F.test[:, None, :] & np.isfinite(Q[..., lo]), c, np.nan)

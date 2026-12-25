"""Shared parts of the forecasting study: data access, weather and festival effects, direct ridge forecaster, scores.

Time convention. The origin t is the last day whose demand is known. A forecast for day T = t + h has horizon h.
The report for day t is published on the morning of day t + 1, so h = 1 is "today" and h = 2 is the day-ahead forecast.
Nothing in this file may use demand after t, and weather after t enters only as a forecast that existed at t.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/ops_v1"
RESULTS = Path(os.environ.get("OPS_RESULTS", ROOT / "results/ops_v1"))        # another folder for trial runs with stand-in numbers
PAPER = Path(os.environ.get("OPS_PAPER", ROOT / "manuscript/ops_v1"))
H = 14
LOCKDOWN = ("2020-03-20", "2020-06-14")   # demand level shifts too fast here to measure festival or weather effects
AREAS = {
    "NR": ["Punjab", "Haryana", "Rajasthan", "Delhi", "UP", "Uttarakhand", "HP", "J&K(UT) & Ladakh(UT)", "Chandigarh"],
    "WR": ["Chhattisgarh", "Gujarat", "MP", "Maharashtra", "Goa", "DNHDDPDCL"],
    "SR": ["Andhra Pradesh", "Telangana", "Karnataka", "Kerala", "Tamil Nadu", "Puducherry"],
    "ER": ["Bihar", "DVC", "Jharkhand", "Odisha", "West Bengal", "Sikkim"],
    "NER": ["Arunachal Pradesh", "Assam", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Tripura"],
}
ALL34 = [a for r in AREAS.values() for a in r]
SERIES = ALL34 + list(AREAS) + ["India"]


def members(s):
    return ALL34 if s == "India" else AREAS.get(s, [s])


def load_panel(target, last=None):
    """target: 'energy' (GWh) or 'peak' (MW). Returns model input, scored actuals (NaN where not scored)."""
    unit = {"energy": "GWh", "peak": "MW"}[target]
    x = pd.read_csv(DATA / f"{target}_input_{unit}.csv", index_col=0, parse_dates=True)
    ok = pd.read_csv(DATA / f"{target}_scored.csv", index_col=0, parse_dates=True).astype(bool)
    if last is not None:
        x, ok = x.loc[:last], ok.loc[:last]
    return x[SERIES], x[SERIES].where(ok[SERIES])


def shares(energy, window=364):
    """Weight of each area inside its region and inside India: energy over a year that ended H days before.

    The lag of H days means that the weight of a target day never uses demand after the origin day.
    """
    return energy[ALL34].rolling(window, min_periods=28).mean().shift(H).bfill()


# ---------------------------------------------------------------- weather
def hinge_basis(t, knots):
    """Linear term plus hinge terms: a piecewise linear curve with free slopes between the knots."""
    return np.stack([t] + [np.maximum(t - k, 0.0) for k in knots], axis=-1)


class Weather:
    """Daily mean temperature per area: observed, and as forecast 1..7 days before.

    obs   DataFrame date x area
    fc    dict lead -> DataFrame date x area (value for the date, issued `lead` days before), already bias corrected
    clim  DataFrame date x area, causal climatology used after day 7
    """

    def __init__(self, obs, fc=None, clim=None, damp=0.75, knots=None, knot_span=("2019-01-01", "2022-12-31")):
        self.obs, self.fc, self.clim, self.damp = obs, fc or {}, clim, damp
        q = obs.loc[knot_span[0]:knot_span[1]].quantile([.15, .35, .55, .75, .9]) if knots is None else knots
        self.knots = q

    def path(self, mode, h):
        """Temperature of the target day and of the three days before it, as known h days ahead. Arrays date x area."""
        out = []
        for k in range(4):
            lead = h - k
            if mode == "perfect" or lead <= 0:
                out.append(self.obs.shift(k))
            elif mode == "forecast":
                out.append(self.lead_values(lead).shift(k))
            else:
                raise ValueError(mode)
        return out

    def lead_values(self, lead):
        if lead in self.fc:
            return self.fc[lead]
        # after the last archived lead: climatology plus a fading part of the last forecast anomaly
        L = max(self.fc)
        d = lead - L
        anomaly = (self.fc[L] - self.clim).shift(d)      # the lead-L forecast for the day d days earlier: same issue day
        return self.clim + (self.damp ** d) * anomaly

    def features(self, mode, h):
        """dict area -> array date x p"""
        T0, T1, T2, T3 = self.path(mode, h)
        T23 = (T2 + T3) / 2
        out = {}
        for a in self.obs.columns:
            k = self.knots[a].to_numpy()
            out[a] = np.concatenate([hinge_basis(T0[a].to_numpy(), k), hinge_basis(T1[a].to_numpy(), k), hinge_basis(T23[a].to_numpy(), k)], axis=1)
        return out


def aggregate(feature_by_area, weights, index):
    """Features of a region or of India: energy-weighted mean of the area features."""
    out = {}
    for s in SERIES:
        m = [a for a in members(s) if a in feature_by_area]
        if len(m) == 1:
            out[s] = feature_by_area[m[0]]
            continue
        w = weights[m].reindex(index).to_numpy()
        w = w / w.sum(axis=1, keepdims=True)
        out[s] = np.einsum("da,adp->dp", w, np.stack([feature_by_area[a] for a in m]))
    return out


# ---------------------------------------------------------------- effects of weather and festivals (stage 1)
def ref_mean(x, index_len, lags=(-14, -7, 7, 14)):
    """Mean of the same weekday one and two weeks before and after."""
    parts = []
    for k in lags:
        y = np.full_like(x, np.nan, dtype=float)
        if k > 0:
            y[:-k] = x[k:]
        else:
            y[-k:] = x[:k]
        parts.append(y)
    return np.mean(parts, axis=0)


class Effects:
    """How much festivals and temperature move log demand in each area, learnt only from days before the origin.

    The log demand of day d is compared with the mean of the same weekday one and two weeks before and after; the
    difference is regressed on the same differences of the festival flags and of the temperature basis.
    Festival effects are shrunk to the all-India mean effect, temperature effects to zero.
    """

    def __init__(self, ly, flags, pooled, weather, half_life=730.0, k_flag=1.0, k_pooled_prior=2.0, k_weather=20.0):
        # ly: date x series (log), flags: date x nf (same for all) or None, pooled: dict series->date x 1 or None
        self.index, self.names = ly.index, list(ly.columns)
        self.ly = ly.to_numpy()
        n = len(ly)
        self.nf = (0 if flags is None else flags.shape[1])
        self.np_ = 0 if pooled is None else 1
        self.nw = 0 if weather is None else next(iter(weather.values())).shape[1]
        self.hl, self.kf, self.kp, self.kw = half_life, k_flag, k_pooled_prior, k_weather
        self.X = {}
        for s in self.names:
            parts = []
            if flags is not None:
                parts.append(flags)
            if pooled is not None:
                parts.append(pooled[s])
            if weather is not None:
                parts.append(weather[s])
            self.X[s] = np.concatenate(parts, axis=1) if parts else np.zeros((n, 0))
        self.p = self.X[self.names[0]].shape[1]
        bad = (self.index >= LOCKDOWN[0]) & (self.index <= LOCKDOWN[1])
        near = bad.copy()
        for k in (-14, -7, 7, 14):
            near |= np.roll(bad, k)
        self.use = ~near
        self.R, self.D = {}, {}
        for i, s in enumerate(self.names):
            self.R[s] = self.ly[:, i] - ref_mean(self.ly[:, i], n)
            self.D[s] = self.X[s] - ref_mean(self.X[s], n)
        self.scale = None

    def fit(self, t, pool=None):
        """Coefficients per series using days d <= t - 14 (their +14-day neighbour is then known at t)."""
        last = t - 14
        d = np.arange(14, last + 1)
        d = d[self.use[14:last + 1]]
        w = 0.5 ** ((t - d) / self.hl)
        nf = self.nf + self.np_
        pool = pool or [s for s in self.names if s in ALL34]
        G, g = {}, {}
        for s in self.names:
            r, D = self.R[s][d], self.D[s][d]
            ok = np.isfinite(r) & np.isfinite(D).all(axis=1)
            r, D, ww = r[ok], D[ok], w[ok]
            c = 4 * np.median(np.abs(r)) + 1e-9        # clip only wild days without any festival nearby
            quiet = ~(np.abs(D[:, :nf]) > 0).any(axis=1) if nf else np.ones(len(r), bool)
            r = np.where(quiet, np.clip(r, -3 * c, 3 * c), r)
            G[s] = (D * ww[:, None]).T @ D
            g[s] = (D * ww[:, None]).T @ r
        out = {}
        prior = np.zeros(self.p)
        if nf:
            # all-India mean effect of every flag, after each area's own temperature response
            sd2 = {s: np.maximum(np.diag(G[s])[nf:] / max(w.sum(), 1), 1e-8) for s in pool}
            A = np.zeros((nf, nf)); b = np.zeros(nf)
            for s in pool:
                if self.nw:
                    W = G[s][nf:, nf:] + np.diag(self.kw * sd2[s])
                    K = np.linalg.solve(W, np.column_stack([G[s][nf:, :nf], g[s][nf:]]))
                    A += G[s][:nf, :nf] - G[s][:nf, nf:] @ K[:, :nf]
                    b += g[s][:nf] - G[s][:nf, nf:] @ K[:, nf]
                else:
                    A += G[s][:nf, :nf]; b += g[s][:nf]
            prior[:nf] = np.linalg.solve(A + self.kp * np.eye(nf), b)
        for s in self.names:
            pen = np.concatenate([np.full(nf, self.kf), self.kw * np.maximum(np.diag(G[s])[nf:] / max(w.sum(), 1), 1e-8)])
            out[s] = prior + np.linalg.solve(G[s] + np.diag(pen), g[s] - G[s] @ prior)
        return out


# ---------------------------------------------------------------- direct ridge on the adjusted series (stage 2)
def lag_features(a, dow, doy, h):
    """Row t: features known at origin t for target t + h, and the target minus the last week's level."""
    n = len(a)
    c = np.concatenate([[0.0], np.cumsum(a)])
    def mean_block(lo, hi):              # mean of a[t-hi .. t-lo]
        out = np.full(n, np.nan)
        t = np.arange(hi, n)
        out[t] = (c[t - lo + 1] - c[t - hi]) / (hi - lo + 1)
        return out
    L = mean_block(0, 6)
    F = [np.ones(n)]
    for k in range(7):
        x = np.full(n, np.nan); x[k:] = a[:n - k]; F.append(x - L)
    F.append(mean_block(7, 13) - L)
    F.append(mean_block(14, 27) - L)
    wk = 7 * int(np.ceil(h / 7))
    for extra in (7, 14):
        k = wk + extra - h                 # day T - wk - extra, seen from t
        x = np.full(n, np.nan); x[k:] = a[:n - k]; F.append(x - L)
    # what the same days did one and two years ago
    for y in (364, 728):
        g = np.full(n, np.nan)
        cen = lambda t: (c[t + 4] - c[t - 3]) / 7
        t = np.arange(y + 3, n)
        ok = t + h - y + 3 <= t            # the window around T - y ends before the origin
        t = t[ok]
        g[t] = cen(t + h - y) - cen(t - y)
        F.append(np.where(np.isfinite(g), g, 0.0))
        F.append(np.where(np.isfinite(g), 1.0, 0.0) if y == 728 else np.zeros(n))
    td = (dow + h) % 7
    for j in range(7):
        F.append((td == j).astype(float))
    ty = 2 * np.pi * (doy + h) / 365.25
    F += [np.sin(ty), np.cos(ty), np.sin(2 * ty), np.cos(2 * ty)]
    X = np.stack(F, axis=1)
    z = np.full(n, np.nan)
    z[:n - h] = a[h:] - L[:n - h]
    return X, z, L


def ridge_fit(X, z, w, k=3.0, irls=2):
    sd = np.sqrt(np.maximum((w[:, None] * X ** 2).sum(0) / w.sum(), 1e-12))
    Xs = X / sd
    pen = np.full(X.shape[1], k); pen[0] = 1e-6
    ww = w
    for i in range(irls + 1):
        A = (Xs * ww[:, None]).T @ Xs
        b = np.linalg.solve(A + np.diag(pen), (Xs * ww[:, None]).T @ z)
        if i == irls:
            break
        r = z - Xs @ b
        s = 1.4826 * np.median(np.abs(r)) + 1e-9
        ww = w * np.minimum(1.0, 1.5 * s / np.maximum(np.abs(r), 1e-9))
    return b / sd


# ---------------------------------------------------------------- scores
def mase_scale(actual, origin_pos, window=728):
    """Mean absolute difference to the same weekday one week earlier over the two years before the origin."""
    d = actual.diff(7).abs()
    m = d.rolling(window, min_periods=180).mean()
    return m.to_numpy()[origin_pos]


def pinball(y, q, tau):
    e = y - q
    return np.maximum(tau * e, (tau - 1) * e)

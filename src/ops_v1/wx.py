"""Rain, humidity and sunshine (level L3). Observed values exist for the 23 large states from December 2018;
archived forecasts of these three exist only from January 2024. Small areas have no such data and keep temperature only.
"""
import numpy as np
import pandas as pd

import core

VARS = {"rain": "precip_mm", "rh": "rh_mean_pct", "sun": "sw_rad_mj"}


def observed(C):
    d = pd.read_csv(core.DATA / "source/gs_weather_daily.csv.gz", parse_dates=["date"])
    out = {}
    for k, col in VARS.items():
        x = d.pivot(index="date", columns="state", values=col).reindex(C.long)
        x.loc[C.idx[0]:C.idx[-1]] = x.loc[C.idx[0]:C.idx[-1]].interpolate().bfill()
        out[k] = np.log1p(x) if k == "rain" else (x / 10 if k == "rh" else x)
    return out


def block(rain, rh, sun, temp):
    """rain, rh, sun, temp: lists of arrays for the target day and the three days before it."""
    hot = np.maximum(temp[0] - 20, 0)
    return np.stack([rain[0], rain[1], (rain[2] + rain[3]) / 2, rh[0], rh[1], rh[0] * hot / 10, sun[0], sun[1]], axis=1)


def extra_features(C, mode, h=1, fc=None):
    """dict series -> date x 8. mode 'perfect', or 'forecast' with fc[var][lead] = date x area (same units as observed())."""
    O = observed(C)
    states = list(O["rain"].columns)
    T = C.W.path(mode, h)

    def path(v):
        out = []
        for k in range(4):
            lead = h - k
            out.append(O[v].shift(k) if mode == "perfect" or lead <= 0 else fc[v][lead].shift(k))
        return out
    P = {v: path(v) for v in VARS}
    fa = {}
    for a in core.ALL34:
        if a in states:
            x = block([p[a].to_numpy() for p in P["rain"]], [p[a].to_numpy() for p in P["rh"]], [p[a].to_numpy() for p in P["sun"]],
                      [t[a].to_numpy() for t in T])
            good = np.flatnonzero(np.isfinite(x).all(1))
            if mode == "perfect":
                x[:good[0]] = x[good[0]]
            fa[a] = x
    out = {}
    for s in C.names:
        m = [a for a in core.members(s) if a in fa]
        if not m:
            out[s] = np.zeros((len(C.long), 8))
        elif len(m) == 1:
            out[s] = fa[m[0]]
        else:
            w = C.w[m].to_numpy(); w = w / w.sum(1, keepdims=True)
            out[s] = np.einsum("da,adp->dp", w, np.stack([fa[a] for a in m]))
    return out

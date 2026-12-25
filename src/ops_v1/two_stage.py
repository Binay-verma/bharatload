"""Two-stage forecaster: (1) weather and festival effects, (2) direct ridge on the demand that is left.

The same stage 1 also feeds the foundation models ("adjusted" arms): they see the series after the effects are taken
out, and the effects of the target days are put back afterwards.
"""
import numpy as np

import core


def run(ly, effects, wobs, wfc, flags, pooled, origins, horizons=range(1, 15), every=7, half_life2=365.0, window2=1460,
        ridge=3.0, names=None, keep=None):
    """Log forecasts [origin, series, horizon].

    ly        date x series (log demand, model input)
    effects   core.Effects or None (no weather, no festivals)
    wfc       dict horizon -> dict series -> date x p, weather features of the target day as known at the origin
    origins   integer positions of the origin days (last known day)
    keep      optional dict that receives the stage-1 adjusted series and effects per update
    """
    names = names or list(ly.columns)
    Y = ly[names].to_numpy()
    idx = ly.index
    dow, doy = idx.dayofweek.to_numpy(), idx.dayofyear.to_numpy()
    n = len(idx)
    horizons = list(horizons)
    out = np.full((len(origins), len(names), len(horizons)), np.nan)
    pos = {t: i for i, t in enumerate(origins)}
    todo = sorted(origins)
    blocks = [todo[i:i + every] for i in range(0, len(todo), every)]
    nf = 0 if effects is None else effects.nf + effects.np_
    for block in blocks:
        u = block[0]                                        # everything below is learnt from days <= u
        beta = effects.fit(u) if effects is not None else None
        lo = max(0, u - window2)
        for j, s in enumerate(names):
            a = Y[:, j].copy()
            if effects is not None:
                a = a - effects.X[s] @ beta[s]
            a[max(block) + 1:] = np.nan                     # nothing after the last origin of the block is readable
            if keep is not None:
                keep[(u, s)] = beta[s] if beta else None
            for k, h in enumerate(horizons):
                X, z, L = core.lag_features(a, dow, doy, h)
                r = np.arange(lo, u - h + 1)
                ok = np.isfinite(z[r]) & np.isfinite(X[r]).all(axis=1)
                r = r[ok]
                w = 0.5 ** ((u - h - r) / half_life2)
                b = core.ridge_fit(X[r], z[r], w, k=ridge)
                for t in block:
                    T = t + h
                    v = L[t] + X[t] @ b
                    if effects is not None and T < len(flags):      # calendar and weather reach 16 days past the demand
                        parts = []
                        if effects.nf:
                            parts.append(flags[T])
                        if effects.np_:
                            parts.append(pooled[s][T])
                        if effects.nw:
                            parts.append(wfc[h][s][T])
                        fx = np.concatenate(parts)
                        v = v + fx @ beta[s]
                    out[pos[t], j, k] = v
    return out

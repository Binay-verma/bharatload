"""Inputs of the foundation-model runs, so that a GPU machine needs no other data.

For every 28-day block of origins the stage-1 effects (the same fits as in the ridge model) are taken out of the last
730 + 27 days of every series. Values are log demand, stored as 16-bit integers (error below 0.002 %).
"""
import sys

import numpy as np
import pandas as pd

import context
import core
import run_local as R
from wx import extra_features

CTX = 730


def pack(a):
    lo, hi = a.min(axis=1, keepdims=True), a.max(axis=1, keepdims=True)
    q = np.round((a - lo) / (hi - lo) * 65535).astype(np.uint16)
    return q, lo.astype(np.float64), hi.astype(np.float64)


def adjusted(C, org, level):
    n = C.n
    if level in ("L1t", "L1p"):                # one festival encoding only
        eff = R.make_effects(C, "L1", typed=level == "L1t", pooled=level == "L1p")
    elif level == "L3":
        we = {s: np.concatenate([C.hinges("perfect")[s], extra_features(C, "perfect")[s]], 1)[:n] for s in C.names}
        eff = core.Effects(C.ly, C.typed[:n], {s: C.pooled[s][:n] for s in C.names}, we, **R.EFFECTS)
    else:
        eff = R.make_effects(C, level)
    Y = C.ly.to_numpy()
    out = []
    for i in range(0, len(org), R.EVERY):
        u = org[i]
        b = eff.fit(u)
        lo, hi = u - CTX + 1, min(u + R.EVERY - 1, n - 1)
        w = np.full((CTX + R.EVERY - 1, len(C.names)), np.nan)
        for j, s in enumerate(C.names):
            w[:hi - lo + 1, j] = Y[lo:hi + 1, j] - eff.X[s][lo:hi + 1] @ b[s]
        k = hi - lo + 1
        w[k:] = w[k - 1]                       # never read: the last block is shorter
        out.append(w)
    return np.stack(out)


def whole_history(C, eff, at, last=None):
    """The series without the effects from the first day to day `at` (or `last`), effects as fitted on day `at`."""
    Y, b, e = C.ly.to_numpy(), eff.fit(at), at if last is None else last
    w = np.stack([Y[:, j] - eff.X[s] @ b[s] for j, s in enumerate(C.names)], 1)
    w[e + 1:] = w[e]                           # never read
    return w


def main(path):
    z = {}
    for target in ("energy", "peak"):
        C = context.Context(target)
        org = R.origins(C)
        q, lo, hi = pack(C.ly.to_numpy()[None])
        z[f"{target}_raw"], z[f"{target}_raw_lo"], z[f"{target}_raw_hi"] = q, lo, hi
        for level in ("L1", "L2", "L3", "L1t", "L1p") if target == "energy" else ("L1", "L2"):
            q, lo, hi = pack(adjusted(C, org, level))
            z[f"{target}_{level}"], z[f"{target}_{level}_lo"], z[f"{target}_{level}_hi"] = q, lo, hi
        if target == "energy":
            z["org"] = org
            z["dates"] = C.idx.values.astype("datetime64[D]")
            z["series"] = np.array(C.names)
            T = np.stack([C.temps("perfect")[s][:, 0] for s in C.names], 1)[:C.n]
            z["temp"] = np.round(T * 100).astype(np.int16)
            z["temp_fc"] = np.round(np.stack([np.stack([C.temps("forecast", h)[s][org + h, 0] for s in C.names], 1) for h in R.HS], 1) * 100).astype(np.int16)
            z["holiday"] = np.round(np.stack([C.pooled[s][:, 0] for s in C.names], 1) * 200).astype(np.uint8)
            # fine-tuning: choice of the setting on 2021-2022, then one training per half-year
            eff = R.make_effects(C, "L2")
            u, e = C.pos("2021-07-01"), C.pos("2022-12-31")
            z["tune_u"] = np.array(u)
            z["tune_L2"], z["tune_L2_lo"], z["tune_L2_hi"] = pack(whole_history(C, eff, u, e)[None, :e + 1])
            z["retrain_u"] = np.array([C.pos(d) for d in pd.date_range(R.FIRST, C.idx[-1], freq="6MS")])
            z["retrain_L2"], z["retrain_L2_lo"], z["retrain_L2_hi"] = pack(np.stack([whole_history(C, eff, k) for k in z["retrain_u"]]))
    np.savez_compressed(path, **z)
    for k, v in z.items():
        print(k, v.shape, v.dtype)


if __name__ == "__main__":
    main(sys.argv[1])

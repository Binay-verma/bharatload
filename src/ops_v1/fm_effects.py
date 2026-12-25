"""From the raw outputs of fm_gpu.py to demand forecasts: unpack, then put the stage-1 effects of the target days back.

The effects are fitted exactly as in make_fm_inputs.py: once per 28-day block of origins, on days up to the first origin
of the block. The same fit is taken out of the history and put back for the target days, so nothing else changes.

python fm_effects.py GPU_OUTPUT_FOLDER   writes results/ops_v1/pred/{target}_{model}_{level}.npz
"""
import json
import sys
from pathlib import Path

import numpy as np

import context
import core
import run_local as R

SMALL = ("chronos2", "timesfm3", "chronos3s")


def unpack_forecast(z):
    """Median [origin, series, horizon] and, where stored, all nine deciles (log scale)."""
    M = z["M"].astype(float)
    M[M == 32767] = np.nan
    M = M * 1e-4 + z["ref"].astype(float)[:, :, None]
    if "E" not in z:
        return M, None
    c = np.cumsum(z["E"].astype(float) * 1e-3, axis=-1)
    c = np.concatenate([np.zeros(c.shape[:-1] + (1,)), c], axis=-1)      # position of every decile above the first
    return M, M[..., None] + c - c[..., 4:5]


def target_effects(C, org, level, eff=None, weather=None, modes=None):
    """Effects of the target days in logs, dict mode -> [origin, series, horizon].

    weather(mode, h) gives dict series -> date x p; by default the temperature features of the context.
    """
    eff = eff or R.make_effects(C, level)
    modes = modes or (["forecast", "perfect"] if level.startswith(("L2", "L3")) else [None])
    weather = weather or (lambda m, h: C.hinges(m, h))
    out = {m: np.full((len(org), len(C.names), core.H), np.nan) for m in modes}
    for i in range(0, len(org), R.EVERY):
        block = org[i:i + R.EVERY]
        b = eff.fit(block[0])
        for h in R.HS:
            T = block + h
            for m in modes:
                w = weather(m, h) if m else None
                for j, s in enumerate(C.names):
                    parts = ([C.typed[T]] if eff.nf else []) + ([C.pooled[s][T]] if eff.np_ else []) + ([w[s][T]] if m else [])
                    out[m][i:i + len(block), j, h - 1] = np.concatenate(parts, axis=1) @ b[s]
    return out


def convert(folder, target, level, models, org, C, suffix=""):
    """Reads {target}_{model}_{level}.npz of the GPU run and writes forecasts of demand."""
    if level in ("L0", "L0long", "native"):
        fx = {None: 0.0}
    elif level in ("L1t", "L1p"):
        fx = target_effects(C, org, "L1", eff=R.make_effects(C, "L1", typed=level == "L1t", pooled=level == "L1p"))
    else:
        fx = target_effects(C, org, level.rstrip("x"))
    for name in models:
        f = Path(folder) / f"{target}_{name}_{level}.npz"
        if not f.exists():
            print("not there:", f.name); continue
        M, Q = unpack_forecast(dict(np.load(f)))
        for m, e in fx.items():
            tag = f"{target}_{name}_{level}{'star' if m == 'perfect' else ''}{suffix}"
            extra = {} if Q is None else {"Q": (Q + (e if np.isscalar(e) else e[..., None])).astype(np.float32)}
            R.save(tag, C, org, M + e, **extra)


def tuned(folder, arm, org, C):
    """Joins the nine half-year files of the fine-tuned model."""
    M = np.full((len(org), len(C.names), core.H), np.nan)
    Q = np.full(M.shape + (9,), np.nan)
    info = []
    for k in range(9):
        f = Path(folder) / f"energy_tuned_{arm}_{k}.npz"
        if not f.exists():
            print("not there:", f.name); continue
        z = dict(np.load(f))
        m, q = unpack_forecast(z)
        M[z["sel"]], Q[z["sel"]] = m, q
        info.append(dict(part=k, setting=str(z["setting"]), score=json.loads(str(z["score"]))))
    fx = target_effects(C, org, "L2") if arm == "L2" else {None: 0.0}
    for m, e in fx.items():
        R.save(f"energy_chronos2tuned_{arm}{'star' if m == 'perfect' else ''}", C, org, M + e,
               Q=(Q + (e if np.isscalar(e) else e[..., None])).astype(np.float32))
    return info


if __name__ == "__main__":
    folder = sys.argv[1]
    for target in ("energy", "peak"):
        C = context.Context(target)
        org = R.origins(C)
        for level in ("L0", "L1", "L2"):
            convert(folder, target, level, SMALL + (("chronos3b", "chronos3l") if target == "energy" and level != "L1" else ()), org, C)
        if target == "energy":
            convert(folder, target, "L0long", SMALL, org, C)
            convert(folder, target, "native", SMALL, org, C)
            convert(folder, target, "L1t", SMALL, org, C)
            convert(folder, target, "L1p", SMALL, org, C)
            convert(folder, target, "L2x", ("chronos2", "chronos3s"), org, C)
            print(json.dumps({a: tuned(folder, a, org, C) for a in ("L2", "native")}, indent=1))

"""Small copies of the main forecasts for the repository (the full files take about 200 MB).

python pack_forecasts.py     writes results/ops_v1/forecasts/{target}_{model}_{level}.npz

How to read one:
    z = np.load("energy_combination_L2.npz")
    forecast = np.exp(z["ref"][:, :, None] + z["step"] * 1e-4)     # [origin, series, horizon] in GWh (energy) or MW (peak)
z["origin"] holds the last known day of each forecast, z["series"] the names; horizon 1 is the day after the origin.
Values are rounded to steps of 0.01 %.
"""
import numpy as np

import combine as K
import core

OUT = core.RESULTS / "forecasts"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    total = 0
    for target in ("energy", "peak"):
        with np.load(K.PRED / f"{target}_ridge_L2.npz") as z:
            ident = dict(origin=z["origin"], series=z["series"])
        jobs = {f"combination_{l}": (lambda l=l: K.combination(target, l)) for l in ("L0", "L1", "L2", "L2star")}
        jobs |= {f"{m}_L2": (lambda m=m: K.load(target, m, "L2")) for m in ("ridge", "gbm") + K.SMALL}
        for name, f in jobs.items():
            P = f()
            ref = P.mean(-1).astype(np.float32)
            step = np.round((P - ref[:, :, None].astype(float)) / 1e-4)
            assert np.isfinite(P).all() and np.abs(step).max() < 32767, (target, name)
            path = OUT / f"{target}_{name}.npz"
            np.savez_compressed(path, ref=ref, step=step.astype(np.int16), **ident)
            with np.load(path) as z:
                assert np.abs(z["ref"][:, :, None].astype(float) + z["step"] * 1e-4 - P).max() < 6e-5, (target, name)
            total += path.stat().st_size
            print(path.name, round(path.stat().st_size / 1e6, 2), "MB")
    print("all together", round(total / 1e6, 1), "MB")


if __name__ == "__main__":
    main()

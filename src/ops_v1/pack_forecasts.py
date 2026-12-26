"""Small copies of the main forecasts for the repository (the full files take about 200 MB).

python pack_forecasts.py     writes results/ops_v1/forecasts/{target}_{model}_{level}.npz

How to read one:
    z = np.load("energy_combination_L2.npz")
    forecast = np.exp(z["ref"][:, :, None] + z["step"] * 1e-4)     # [origin, series, horizon] in GWh (energy) or MW (peak)
z["origin"] holds the last known day of each forecast, z["series"] the names; horizon 1 is the day after the origin.
Values are rounded to steps of 0.01 %. A step of -32768 means "no value" (level L2star needs the measured temperature of the target day;
energy_additions_L3, the system with all additions, starts in 2024). check_numbers.py computes the main numbers of the paper from these files.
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
        if target == "energy":
            from explore import STEPS, systems
            jobs["additions_L3"] = lambda: systems()[STEPS[3]]
        for name, f in jobs.items():
            P = f()
            ok = np.isfinite(P)
            if name.startswith("additions"):
                assert (ok.all((1, 2)) | ~ok.any((1, 2))).all() and ok[-600:].all(), name                # complete from the first origin on that has any value
            else:
                assert ok[:, :, 0][:-1].all() and (ok.all() or name.endswith("star")), (target, name)   # L2*: no measured temperature after the last day
            ref = np.where(ok, P, 0).sum(-1) / np.maximum(ok.sum(-1), 1)
            ref = ref.astype(np.float32)
            step = np.where(ok, np.round((P - ref[:, :, None].astype(float)) / 1e-4), -32768)
            assert np.abs(step[ok]).max() < 32767, (target, name)
            path = OUT / f"{target}_{name}.npz"
            np.savez_compressed(path, ref=ref, step=step.astype(np.int16), **ident)
            with np.load(path) as z:
                assert np.abs(z["ref"][:, :, None].astype(float) + z["step"] * 1e-4 - P)[ok].max() < 6e-5, (target, name)
            total += path.stat().st_size
            print(path.name, round(path.stat().st_size / 1e6, 2), "MB")
    print("all together", round(total / 1e6, 1), "MB")


if __name__ == "__main__":
    main()

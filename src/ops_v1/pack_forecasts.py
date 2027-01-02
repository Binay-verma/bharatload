"""Small copies of the main forecasts for the repository (the full files take about 200 MB).

python pack_forecasts.py          writes results/ops_v1/forecasts/{target}_{model}_{level}.npz for the models of the main study
python pack_forecasts.py weather  BharatLoad with the mean of several weather models (more_weather.py), from July 2024: energy_weather-NAME_L2
python pack_forecasts.py later    the same for the newer foundation models, the checked festival calendar and the additions for the peak (January 2027)

How to read one:
    z = np.load("energy_combination_L2.npz")
    forecast = np.exp(z["ref"][:, :, None] + z["step"] * 1e-4)     # [origin, series, horizon] in GWh (energy) or MW (peak)
z["origin"] holds the last known day of each forecast, z["series"] the names; horizon 1 is the day after the origin.
Values are rounded to steps of 0.01 %. A step of -32768 means "no value" (level L2star needs the measured temperature of the target day;
energy_additions_L3, the system with all additions, starts in 2024; some of the newer models were run only from every second origin). check_numbers.py computes the main numbers of the paper from these files.
"""
import sys

import numpy as np

import combine as K
import core

OUT = core.RESULTS / "forecasts"


def put(name, P, ident):
    ok = np.isfinite(P)
    ref = np.where(ok, P, 0).sum(-1) / np.maximum(ok.sum(-1), 1)
    ref = ref.astype(np.float32)
    step = np.where(ok, np.round((P - ref[:, :, None].astype(float)) / 1e-4), -32768)
    assert np.abs(step[ok]).max() < 32767, name
    path = OUT / f"{name}.npz"
    np.savez_compressed(path, ref=ref, step=step.astype(np.int16), **ident)
    with np.load(path) as z:
        assert np.abs(z["ref"][:, :, None].astype(float) + z["step"] * 1e-4 - P)[ok].max() < 6e-5, name
    print(path.name, round(path.stat().st_size / 1e6, 2), "MB")
    return path.stat().st_size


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
            total += put(f"{target}_{name}", P, ident)
    print("all together", round(total / 1e6, 1), "MB")


def later():
    """Files that exist in results/ops_v1/pred and are not in the list of main()."""
    total = 0
    for target in ("energy", "peak"):
        for name in [f"{m}_L2" for m in ("toto2_4m", "toto2_22m", "toto2_313m", "toto2_1b", "t0gamma", "timestral", "tirex2")] + [f"{m}_L2dates" for m in ("ridge", "gbm")] + [f"{m}_L2fest" for m in ("ridge", "gbm") + K.SMALL]:
            f = K.PRED / f"{target}_{name}.npz"
            if f.exists():
                with np.load(f) as z:
                    P = z["P"].astype(float)
                    assert (np.isfinite(P).all((1, 2)) | ~np.isfinite(P).any((1, 2))).all(), name        # an origin has all values or none
                    total += put(f"{target}_{name}", P, dict(origin=z["origin"], series=z["series"]))
    print("all together", round(total / 1e6, 1), "MB")


def weather():
    with np.load(OUT / "energy_combination_L2.npz") as z:
        ident = dict(origin=z["origin"], series=z["series"])
    for k in ("both", "five", "aifs"):
        sh = K.load("energy", f"shift-w-{k}", "L2")
        put(f"energy_weather-{k}_L2", (K.load("energy", "ridge", "L2") + sh + K.fm("energy", "L2") + sh + K.load("energy", f"gbm-w-{k}", "L2")) / 3, ident)


if __name__ == "__main__":
    {"later": later, "weather": weather}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()

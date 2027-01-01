"""Newer foundation models than those of the system, on the same origins, inputs and scores (exploratory; see PROTOCOL_CHANGES.md, 2 January 2027).

python more_models.py inputs                   the adjusted histories of level L2 and the effects of the target days, for both targets
python more_models.py run MODEL TARGET [STEP]  all series from every STEP-th origin (default 1) -> results/ops_v1/pred/{target}_{model}_L2.npz
python more_models.py compare                  tables -> results/ops_v1/secondary/newmodels_*.csv

Every model reads the last 730 days of the adjusted log demand, like the three models of the system, and is used as released: no training, one pass per window,
no averaging with the mirrored series and no clipping at zero (log demand of a small area can be negative). Weights: folder FM_MODELS.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

import context
import run_local as R
from fm import H, LEVELS

WORK = Path(os.environ.get("NEW_WORK", R.OUT.parent / "new_models"))
WEIGHTS = Path(os.environ.get("FM_MODELS", "/home/claude/work/models"))
CTX = 730


class Toto2:
    """Datadog, Apache 2.0: nine deciles, patches of 32 days."""
    def __init__(self, folder):
        from toto2 import Toto2Model
        self.m = Toto2Model.from_pretrained(str(WEIGHTS / folder)).eval()
        assert np.allclose(self.m.output_head.knots, LEVELS)

    def __call__(self, x):
        import torch
        n = -x.shape[1] % 32                                                                  # the history must fill whole patches: unobserved days in front, as in Datadog's own code
        t = torch.nn.functional.pad(torch.as_tensor(x, dtype=torch.float32), (n, 0))[:, None]
        seen = torch.ones_like(t, dtype=torch.bool); seen[..., :n] = False
        q = self.m.forecast(dict(target=t, target_mask=seen, series_ids=torch.zeros(len(t), 1, dtype=torch.long)), horizon=H, has_missing_values=True, scaler_fallback_min_obs=8)
        return q[:, :, 0, :H].permute(1, 2, 0).float().numpy()


class T0:
    """The Forecasting Company, Apache 2.0: 21 quantiles, patches of 32 days."""
    def __init__(self, folder):
        from t0 import T0Forecaster
        self.m = T0Forecaster.from_pretrained(str(WEIGHTS / folder)).eval()

    def __call__(self, x):
        return np.asarray(self.m.predict(np.asarray(x, np.float32), horizon=H, quantile_levels=[round(float(l), 1) for l in LEVELS]).quantiles)


class TiRex2:
    """NX-AI, Apache 2.0: recurrent (xLSTM), nine deciles."""
    def __init__(self, folder):
        from tirex2 import load_model
        self.m = load_model(str(WEIGHTS / folder), device="cpu")

    def __call__(self, x):
        import torch
        from tirex2 import TimeseriesType
        ts = [TimeseriesType(target=torch.as_tensor(v, dtype=torch.float32)[None], past_covariates=None, future_covariates=None) for v in x]
        return np.stack([np.asarray(o)[0].T for o in self.m.forecast(ts, prediction_length=H, output_type="numpy")])


class Timestral:
    """Mistral AI, modified MIT licence: 21 quantiles, patches of 32 days."""
    def __init__(self, folder):
        from timestral import TimestralForecaster
        self.m = TimestralForecaster.from_pretrained(str(WEIGHTS / folder), device="cpu", local_files_only=True)

    def __call__(self, x):
        f = self.m.forecast(np.asarray(x, np.float32), prediction_length=H, symmetric_averaging=False, clip_nonnegative=False)
        return np.stack([np.asarray(f.quantile(round(float(l), 1))).reshape(len(x), H) for l in LEVELS], -1)


MODELS = {
    "toto2_4m": lambda: Toto2("Toto-2.0-4m"), "toto2_22m": lambda: Toto2("Toto-2.0-22m"), "toto2_313m": lambda: Toto2("Toto-2.0-313m"), "toto2_1b": lambda: Toto2("Toto-2.0-1B"),
    "t0gamma": lambda: T0("t0-gamma"), "tirex2": lambda: TiRex2("TiRex-2"), "timestral": lambda: Timestral("Timestral-209M"),
}


def inputs():
    import make_fm_inputs as M
    from fm_effects import target_effects
    WORK.mkdir(parents=True, exist_ok=True)
    for target in ("energy", "peak"):
        C = context.Context(target)
        org = R.origins(C)
        X = M.adjusted(C, org, "L2").astype(np.float32)
        fx = target_effects(C, org, "L2", modes=["forecast"])["forecast"].astype(np.float32)
        np.savez(WORK / f"inputs_{target}.npz", X=X, fx=fx, org=org)
        print(target, X.shape, fx.shape, "missing", int(np.isnan(X).sum()), int(np.isnan(fx).sum()), flush=True)


def windows(X, i):
    """Histories of origin number i: [series, 730 days]."""
    k = i % R.EVERY
    return X[i // R.EVERY, k:k + CTX].T


def run(name, target, step=1, per=8):
    z = np.load(WORK / f"inputs_{target}.npz")
    X, fx, org = z["X"], z["fx"], z["org"]
    C = context.Context(target)
    f = WORK / f"{target}_{name}.npz"
    Q = np.full((len(org), X.shape[2], H, 9), np.nan, np.float32)
    done = np.zeros(len(org), bool)
    if f.exists():                                                                            # goes on where an earlier run was stopped
        o = np.load(f); Q, done = o["Q"], o["done"]
    todo = [i for i in range(0, len(org), step) if not done[i]]
    m, t0, last = MODELS[name](), time.time(), time.time()
    for a in range(0, len(todo), per):
        ii = todo[a:a + per]
        x = np.concatenate([windows(X, i) for i in ii])
        Q[ii] = m(x).reshape(len(ii), X.shape[2], H, 9)
        done[ii] = True
        if time.time() - last > 300:
            np.savez(WORK / f"part_{target}_{name}.npz", Q=Q, done=done); os.replace(WORK / f"part_{target}_{name}.npz", f)
            last = time.time(); print(name, target, f"{done.sum()}/{len(range(0, len(org), step))} origins, {(time.time() - t0) / 60:.0f} min", flush=True)
    np.savez(WORK / f"part_{target}_{name}.npz", Q=Q, done=done); os.replace(WORK / f"part_{target}_{name}.npz", f)
    R.save(f"{target}_{name}_L2", C, org, Q[..., 4].astype(float) + fx, Q=(Q + fx[..., None]).astype(np.float32))
    print(name, target, "minutes", round((time.time() - t0) / 60, 1), flush=True)


if __name__ == "__main__":
    import torch
    torch.set_num_threads(int(os.environ.get("THREADS", 2)))
    a = sys.argv[1:]
    if a[0] == "inputs":
        inputs()
    elif a[0] == "run":
        with torch.inference_mode():
            run(a[1], a[2], int(a[3]) if len(a) > 3 else 1)
    else:
        import new_model_tables
        new_model_tables.main()

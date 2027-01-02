"""The system with all additions with AIFS as third temperature model (exploratory, rules in docs/ops_v1/PROTOCOL_CHANGES.md, 2 January 2027).

python aifs_full.py shifts          ridge and foundation models: change of the effect of the temperature
python aifs_full.py gbm TARGET      LightGBM with rain, humidity and sunshine, trained for the quarters from July 2025 on, both temperature inputs
python aifs_full.py gru TARGET      recurrent network, half-years from July 2025 on, both temperature inputs
python aifs_full.py analyse         table x_aifs_full
python aifs_full.py pack            the system with AIFS for the origins from July 2025 on -> forecasts/TARGET_additions-aifs_L3.npz, for daily_plus.py
The finished parts are kept in the folder KEEP_PARTS. Needs weather_w-aifs.npz (more_weather.py weather).
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import context
import core
import level3 as L
import run_local as R

FIRST, SCORED = "2025-07-01", "2025-08-01"
INPUTS = {"two": "weather_both.npz", "three": "weather_w-aifs.npz"}
TAB = core.RESULTS / "tables"


def contexts(target):
    return context.Context(target), {k: context.Context(target, weather_file=f) for k, f in INPUTS.items()}


def shifts():
    from fm_effects import target_effects
    for target in ("energy", "peak"):
        C, Cs = contexts(target)
        org, fc, eff = R.origins(C), L.forecasts(C), L.make_effects(C)
        E = {k: target_effects(C, org, "L3", eff=eff, weather=lambda mode, h, c=c: L.features(C, mode, h, fc, c), modes=["both"])["both"] for k, c in Cs.items()}
        R.save(f"{target}_shift-aifs_L3", C, org, E["three"] - E["two"])


def gbm(target, keep=.35):
    import gbm as G
    C, Cs = contexts(target)
    fc, org = L.forecasts(C), R.origins(C)
    tab = lambda cx, mode, o, h, t, rng=None, kp=1.0: G.table(C.ly, C.pooled, C.typed, lambda k: cx.temps(mode, k), lambda k: L.plain(C, mode, k, fc), o, [h], C.names, t, rng, kp, ("fest", "temp", "wx"))
    P = {k: np.full((len(org), len(C.names), core.H), np.nan) for k in Cs}
    free = R.lockdown_mask(C.idx)
    allo = np.array([i for i in range(40, C.n - 1) if free[i]])
    pos = np.full(C.n, -1); pos[org] = np.arange(len(org))
    q = list(pd.date_range(FIRST, "2027-01-01", freq="QS"))
    for a, b in zip(q, q[1:]):
        u = C.idx.get_indexer([a])[0] - 1
        oo = org[(org > u) & (C.idx[org] < b)]
        part, t0 = Path(os.environ["KEEP_PARTS"]) / f"aifs_gbm_{target}_{a.date()}.npz", time.time()
        if part.exists():
            z = np.load(part)
            for k in P:
                P[k][pos[oo]] = z[k]
            continue
        rng = np.random.default_rng(1)                                            # the same draw in every quarter, as in the live program
        for g in R.GROUPS:
            kp = min(1.0, keep * 14 / (len(g) * 2.5))
            m, cols = G.fit(pd.concat([tab(C, "perfect", allo[allo + h <= u], h, True, rng, kp) for h in g], ignore_index=True), rounds=500)
            for k, c in Cs.items():
                te = pd.concat([tab(c, "forecast", oo, h, False) for h in g], ignore_index=True)
                P[k][pos[te["_o"].to_numpy()], te["_j"].to_numpy(), te["h"].to_numpy() - 1] = m.predict(te[cols].to_numpy(np.float32), num_threads=G.PARAMS["num_threads"]) + te["_L"].to_numpy()
        np.savez(part, **{k: P[k][pos[oo]] for k in P})
        print("LightGBM", target, a.date(), round(time.time() - t0), "s", flush=True)
    for k, p in P.items():
        R.save(f"{target}_gbm-{k}_L3", C, org, p)


def gru(target):
    C, Cs = contexts(target)
    R.gru(C, "L2", R.origins(C), others=Cs, name="gruA", first=FIRST)


def systems(target, C, org):
    """The system of the back-test with two temperature models and the change that AIFS makes through each group of members. Logs."""
    import daily_plus as D
    load = lambda n: np.load(core.RESULTS / f"pred/{target}_{n}.npz")["P"].astype(float)
    if target == "energy":
        add, new, old = D.stored()
        base = add + .75 * (new - old)
    else:
        i, _, base = D.unpack(core.RESULTS / "forecasts/peak_additions_L3.npz")
        assert (i == C.idx[org]).all()
    sh, tree, net = load("shift-aifs_L3"), load("gbm-three_L3") - load("gbm-two_L3"), load("gruA-three_L2") - load("gruA-two_L2")
    return base, {"ridge and foundation models": sh / 2, "LightGBM": tree / 4, "recurrent network": net / 4}


def pack():
    import secondary as S
    for target in ("energy", "peak"):
        C, _ = S.frame(target)
        org = R.origins(C)
        base, steps = systems(target, C, org)
        on = C.idx[org] >= FIRST
        P = (base + sum(steps.values()))[on]
        ref = np.nanmedian(P, axis=2).astype(np.float32)
        d = (P - ref[:, :, None]) / 1e-4
        step = np.where(np.isfinite(d), np.round(d), -32768).astype(np.int16)
        assert np.nanmax(np.abs(d)) < 32000
        np.savez_compressed(core.RESULTS / f"forecasts/{target}_additions-aifs_L3.npz", origin=C.idx[org][on].values.astype("datetime64[D]"), series=np.array(C.names), ref=ref, step=step)
        print(target, P.shape, "missing", int(np.isnan(P).sum()))


def analyse():
    import analysis as A
    import secondary as S
    rows = []
    for target in ("energy", "peak"):
        C, _ = S.frame(target)
        org = R.origins(C)
        base, steps = systems(target, C, org)
        L_ = A.Frame(C, org, first=SCORED)
        big = [C.names.index(a) for a in np.load(core.DATA / "weather_l3.npz")["areas"]]
        for h in (1, 2, 3, 5, 7, 10, 14):
            for s, name in ((big, "23 areas"), (S.AREAS, "34 areas"), (S.INDIA, "India")):
                for k, p in {"all members": sum(steps.values()), **{f"only {k}": v for k, v in steps.items()}}.items():
                    x = base + p
                    both = np.isfinite(L_.scaled(x)[:, s, h - 1]) & np.isfinite(L_.scaled(base)[:, s, h - 1])
                    m = lambda z, f: float(np.nanmean(np.where(both, getattr(L_, f)(z)[:, s, h - 1], np.nan)))
                    c = A.rel_ci(L_, x, base, h, series=s, draws=2000)
                    rows.append(dict(target=target, horizon=h, series=name, new_input=k, days=int(both.any(axis=1).sum()), MASE_two=m(base, "scaled"), MASE_three=m(x, "scaled"), MAPE_two=m(base, "pct"), MAPE_three=m(x, "pct"), change=c[0], low=c[1], high=c[2]))
    t = pd.DataFrame(rows); t.to_csv(TAB / "x_aifs_full.csv", index=False)
    print(t[(t.new_input == "all members") | (t.horizon == 2)].round(3).to_string())


if __name__ == "__main__":
    {"shifts": shifts, "gbm": lambda: gbm(sys.argv[2]), "gru": lambda: gru(sys.argv[2]), "analyse": analyse, "pack": pack}[sys.argv[1]]()

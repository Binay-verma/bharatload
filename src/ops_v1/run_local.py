"""Back-test of the models that run on a normal computer. Usage: python run_local.py MODEL TARGET LEVEL

MODEL ridge | gbm | gru | ets | naive | vanilla     TARGET energy | peak     LEVEL L0 | L1 | L2 (L2 writes forecast and actual weather)
A fourth word "typed" or "pooled" runs the ridge model with only that festival encoding.
Each run writes results/ops_v1/pred/{target}_{model}_{level}.npz with log forecasts [origin, series, horizon].
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import context
import core

FIRST, LAST = "2022-07-01", "2026-12-24"        # the last origin has no known target day yet: it is the live forecast
OUT = core.RESULTS / "pred"
HS = list(range(1, core.H + 1))
EFFECTS = dict(half_life=1460, k_weather=60, k_flag=2.0, k_pooled_prior=5.0)
RIDGE = dict(half_life2=730, ridge=10)
EVERY = 28


def origins(C, first=FIRST, last=LAST):
    return np.array([i for i, d in enumerate(C.idx) if pd.Timestamp(first) <= d <= pd.Timestamp(last)])


def save(name, C, org, P, **extra):
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}.npz", origin=C.idx[org].values.astype("datetime64[D]"), series=np.array(C.names),
                        P=P.astype(np.float32), **{k: np.asarray(v) for k, v in extra.items()})
    print(name, P.shape, "missing", int(np.isnan(P).sum()), flush=True)


def make_effects(C, level, typed=True, pooled=True):
    if level == "L0":
        return None
    n = C.n
    fl = C.typed[:n] if typed else None
    po = {s: C.pooled[s][:n] for s in C.names} if pooled else None
    we = {s: v[:n] for s, v in C.hinges("perfect").items()} if level.startswith("L2") else None
    return core.Effects(C.ly, fl, po, we, **EFFECTS)


def ridge(C, level, org, tag="", typed=True, pooled=True, hs=HS):
    import two_stage
    from threadpoolctl import threadpool_limits
    eff = make_effects(C, level, typed, pooled)
    modes = {"L2": ["forecast", "perfect"]}.get(level, [None])
    with threadpool_limits(1):
        for m in modes:
            wfc = {h: C.hinges(m, h) for h in hs} if m else None
            P = two_stage.run(C.ly, eff, None, wfc, C.typed, C.pooled, org, hs, every=EVERY, **RIDGE)
            save(f"{C.target}_ridge{tag}_{level}{'star' if m == 'perfect' else ''}", C, org, P)


def lockdown_mask(idx, before=7, after=15):
    lock = (idx >= pd.Timestamp("2020-03-18")) & (idx <= pd.Timestamp("2020-07-05"))
    return np.array([not lock[max(0, i - before):i + after].any() for i in range(len(idx))])


GROUPS = ((1,), (2,), (3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14))


def gbm(C, level, org, keep=0.35, rounds=500):
    import gbm as G
    use = {"L0": (), "L1": ("fest",), "L2": ("fest", "temp")}[level]
    modes = ["forecast", "perfect"] if level == "L2" else [None]
    P = {m: np.full((len(org), len(C.names), core.H), np.nan) for m in modes}
    free = lockdown_mask(C.idx)
    allo = np.array([i for i in range(40, C.n - 1) if free[i]])
    rng = np.random.default_rng(1)
    pos = np.full(C.n, -1); pos[org] = np.arange(len(org))
    q = [d for d in pd.date_range(FIRST, "2032-01-01", freq="QS")]
    gain = {}
    for a, b in zip(q, q[1:]):
        if a > C.idx[-1]:
            break
        u = C.idx.get_indexer([a])[0] - 1
        oo = org[(org > u) & (C.idx[org] < b)]
        if len(oo) == 0:
            continue
        t0, rows = time.time(), 0
        for g in GROUPS:
            kp = min(1.0, keep * 14 / (len(g) * 2.5))
            tr = pd.concat([G.table(C.ly, C.pooled, C.typed, lambda h: C.temps("perfect"), None, allo[allo + h <= u], [h], C.names,
                                    True, rng, kp, use) for h in g], ignore_index=True)
            rows += len(tr)
            m, cols = G.fit(tr, rounds=rounds)
            for k, v in zip(cols, m.feature_importance("gain")):
                gain[(g, k)] = gain.get((g, k), 0) + v
            for mode in modes:
                te = G.table(C.ly, C.pooled, C.typed, (lambda h: C.temps(mode, h)) if mode else None, None, oo, list(g), C.names,
                             False, use=use)
                p = m.predict(te[cols].to_numpy(np.float32), num_threads=G.PARAMS["num_threads"]) + te["_L"].to_numpy()
                P[mode][pos[te["_o"].to_numpy()], te["_j"].to_numpy(), te["h"].to_numpy() - 1] = p
        print(level, a.date(), rows, "rows", round(time.time() - t0), "s", flush=True)
    for mode in modes:
        save(f"{C.target}_gbm_{level}{'star' if mode == 'perfect' else ''}", C, org, P[mode])
    s = pd.Series(gain).unstack(0)
    s.columns = [f"h{min(g)}-{max(g)}" for g in s.columns]
    s.to_csv(OUT / f"{C.target}_gbm_{level}_gain.csv")


def gru(C, level, org, seeds=(0, 1), epochs=14, start=FIRST, others=None, name="gru", first=FIRST, **kw):
    """others: name -> context with another temperature forecast (level L2); only these forecasts are saved then, the networks are the same.
    name, kw: another network with the same inputs (explore.py transformer); first: beginning of the first half-year."""
    others = others or {}
    import gru as R
    import torch
    torch.set_num_threads(int(os.environ.get("THREADS", 2)))
    T = None
    if level == "L2":
        T = pd.DataFrame({s: C.temps("perfect")[s][:, 0] for s in C.names}, index=C.long).ffill()
    ly = C.ly.reindex(C.long)
    D = R.Data(ly, C.pooled, C.typed, T, C.names, use_flags=level != "L0", use_temp=level == "L2")
    D.L[C.n:] = np.nan
    free = lockdown_mask(C.idx, before=R.CTX)
    ok = np.array([t for t in range(R.CTX + 6, C.n - core.H) if free[t]])
    modes = (["forecast", "perfect"] if level == "L2" else [None]) + list(others)
    Q = {m: np.full((len(org), len(C.names), core.H, 9), np.nan, np.float32) for m in modes}
    h1 = pd.date_range(first, "2032-01-01", freq="6MS")
    std = lambda c, mode: {h: ((np.stack([c.temps(mode, h)[s][:, 0] for s in C.names], 1) - D.mu) / D.sd).astype(np.float32) for h in HS}
    tf = {m: std(others.get(m, C), "forecast" if m in others else m) for m in modes} if level == "L2" else {None: None}
    for a, b in zip(h1, h1[1:]):
        if a > C.idx[-1]:
            break
        if a < pd.Timestamp(start):
            continue
        u = C.idx.get_indexer([a])[0] - 1
        sel = (org > u) & (C.idx[org] < b)
        t0 = time.time()
        part = Path(os.environ["KEEP_PARTS"]) / f"{C.target}_{name}{''.join('-' + k for k in others)}_{level}_{a.date()}.npz" if "KEEP_PARTS" in os.environ else None
        if part and part.exists():                          # half-year finished before an interruption; every half-year starts from its own seed
            z = np.load(part)
            for m in modes:
                Q[m][sel] = z[str(m)]
            continue
        for s in seeds:
            net = R.train(D, ok[ok + core.H <= u], epochs=epochs, seed=s, **kw)
            for m in modes:
                q = R.predict(net, D, org[sel], tf[m] if m else {h: None for h in HS} and None)
                Q[m][sel] = np.where(np.isnan(Q[m][sel]), 0, Q[m][sel]) + q / len(seeds)
        if part:
            np.savez(part, **{str(m): Q[m][sel] for m in modes})
        print(name, level, a.date(), round(time.time() - t0), "s", flush=True)
    for m in others:
        save(f"{C.target}_{name}-{m}_{level}", C, org, Q[m][..., 4], Q=Q[m])
    if others:
        return Q
    for m in modes:
        save(f"{C.target}_{name}_{level}{'star' if m == 'perfect' else ''}", C, org, Q[m][..., 4], Q=Q[m])
    return Q


def _ets_one(args):
    """Automatic exponential smoothing: form and parameters chosen every 28 days, states filtered to every origin."""
    import warnings
    warnings.filterwarnings("ignore")
    from statsforecast.models import AutoETS
    y, orgs = args
    out = np.full((len(orgs), core.H), np.nan)
    for i in range(0, len(orgs), EVERY):
        m = AutoETS(season_length=7).fit(y[orgs[i] - 727:orgs[i] + 1])
        for k in range(i, min(i + EVERY, len(orgs))):
            out[k] = m.forward(y=y[orgs[i] - 727:orgs[k] + 1], h=core.H)["mean"]     # same first day as in the fit, or the weekly pattern shifts
    return out


def ets(C, level, org):
    from multiprocessing import Pool
    Y = C.ly.to_numpy()
    n = int(np.ceil(len(org) / EVERY / 8)) * EVERY                        # pieces that start where a 28-day block starts
    parts = [(Y[:, j], org[a:a + n]) for j in range(len(C.names)) for a in range(0, len(org), n)]
    k = len(range(0, len(org), n))
    with Pool(int(os.environ.get("THREADS", 2))) as p:
        r = p.map(_ets_one, parts, chunksize=1)
    P = np.stack([np.concatenate(r[k * j:k * j + k]) for j in range(len(C.names))], 1)
    save(f"{C.target}_ets_L0", C, org, P)


def naive(C, level, org):
    Y = C.ly.to_numpy()
    P = np.stack([Y[org + h - 7 * int(np.ceil(h / 7))] for h in HS], axis=2)
    save(f"{C.target}_naive_L0", C, org, P)
    save(f"{C.target}_yesterday_L0", C, org, np.repeat(Y[org][:, :, None], core.H, 2))


def vanilla(C, level, org, years=3):
    """The benchmark regression of the load forecasting competitions for daily data: trend, weekday, month, and temperature (to the third power) within every month.
    It knows no recent demand. Fitted per series on the last three years with measured temperature, every 28 days."""
    modes = {"L2": ["forecast", "perfect"]}[level]
    Y = np.exp(C.ly.to_numpy())
    dow, mon = C.long.dayofweek.to_numpy(), C.long.month.to_numpy() - 1
    free = lockdown_mask(C.idx, before=0, after=1)

    def X(rows, T, u):
        t = (T - 25.0) / 10.0
        M = np.eye(12)[mon[rows]]
        return np.concatenate([np.ones((len(rows), 1)), (rows[:, None] - u) / 365.0, np.eye(7)[dow[rows]][:, 1:], M[:, 1:], M * t[:, None], M * t[:, None] ** 2, M * t[:, None] ** 3], 1)
    P = {m: np.full((len(org), len(C.names), core.H), np.nan) for m in modes}
    obs = C.temps("perfect")
    for i in range(0, len(org), EVERY):
        block = org[i:i + EVERY]
        u = block[0]
        r = np.arange(u - 365 * years + 1, u + 1)
        r = r[(r >= 0) & free[np.maximum(r, 0)]]
        for j, s in enumerate(C.names):
            A = X(r, obs[s][r, 0], u)
            b = np.linalg.solve(A.T @ A + 1e-6 * np.eye(A.shape[1]), A.T @ Y[r, j])
            for m in modes:
                for h in HS:
                    T = block + h
                    P[m][i:i + len(block), j, h - 1] = np.log(np.maximum(X(T, C.temps(m, h)[s][T, 0], u) @ b, .2 * Y[u, j]))
    for m in modes:
        save(f"{C.target}_vanilla_{level}{'star' if m == 'perfect' else ''}", C, org, P[m])


if __name__ == "__main__":
    model, target, level = sys.argv[1:4]
    C = context.Context(target)
    org = origins(C)
    t = time.time()
    only = {"typed": dict(tag="-typed", pooled=False), "pooled": dict(tag="-pooled", typed=False)}
    globals()[model](C, level, org, **(only[sys.argv[4]] if len(sys.argv) > 4 else {}))
    print(model, target, level, "minutes", round((time.time() - t) / 60, 1))

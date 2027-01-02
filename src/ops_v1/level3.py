"""Level L3 of the protocol: rain, humidity and sunshine on top of temperature, 23 large states, origins from 2024 on.

python level3.py fetch    archived GFS forecasts of the three quantities from the Open-Meteo Previous Runs service (from January 2024)
python level3.py build    corrects them with the regression used for temperature -> data/ops_v1/weather_l3.npz
python level3.py ridge    ridge model            python level3.py gbm    LightGBM
python level3.py fm GPU_OUTPUT_FOLDER            foundation models (their series without the L3 effects come from the GPU run)
python level3.py analyse                         table s_l3.csv: L3 against L2, all year and from June to September
Forecast files: results/ops_v1/pred/energy_{ridge,gbm,chronos2,timesfm3,chronos3s}_{L3,L3star}.npz
The same for the daily peak (added later, only L3both): python level3.py ridge peak, gbm peak, fm_here MODEL peak (the foundation models on this computer and not on a GPU)
L3both (exploratory): L3 whose temperature forecast is the mean of the GFS and the ECMWF forecast (explore.py weather)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import context
import core
import run_local as R
from wx import VARS, extra_features, observed

RAW = core.DATA / "source/l3_gfs_previous_days.csv.gz"
FIRST = pd.Timestamp("2024-02-01")                       # first origin; the archive starts in January 2024
HOURLY = {"rain": "precipitation", "rh": "relative_humidity_2m", "sun": "shortwave_radiation"}


def points():
    import io
    import zipfile
    p = pd.read_csv(io.BytesIO(zipfile.ZipFile(core.DATA / "source/weather_archive.zip").read("points.csv")))
    return p[p.tier == 1]


def ask(q, tries=5):
    """One request; waits longer after every failure. Returns None when the service refuses."""
    import requests
    for k in range(tries):
        try:
            r = requests.get("https://previous-runs-api.open-meteo.com/v1/forecast", params=q, timeout=300)
        except requests.exceptions.RequestException as e:
            print("  ", type(e).__name__, flush=True); time.sleep(20 * (k + 1)); continue
        if r.status_code == 200:
            return r.json()["hourly"]
        print("  ", r.status_code, r.text[:200], flush=True)
        if "aily" in r.text or "ourly" in r.text:                     # daily or hourly limit reached: come back later
            return None
        time.sleep(20 * (k + 1))
    return None


def one_place(p, q0, end, names, keep):
    """All quarters of one place; every quarter is stored, so that an interrupted download goes on where it stopped."""
    H = []
    for a, b in zip(q0, q0[1:] + [pd.Timestamp(end) + pd.Timedelta(days=1)]):
        f = keep / f"l3_{p.name}_{a.date()}.csv.gz"
        if not f.exists():
            j = ask(dict(latitude=p.lat, longitude=p.lon, hourly=",".join(names), models="gfs_seamless", timezone="Asia/Kolkata", start_date=str(a.date()), end_date=str((b - pd.Timedelta(days=1)).date())))
            if j is None:
                return None
            pd.DataFrame({n: j[n] for n in names}, index=pd.DatetimeIndex(j["time"], name="time")).to_csv(f)
            time.sleep(1.5)
        H.append(pd.read_csv(f, index_col=0, parse_dates=True))
    h = pd.concat(H)
    g = h.groupby(h.index.normalize())
    n = g.count()
    d = pd.DataFrame(index=n.index)
    for v, c in HOURLY.items():
        for k in range(1, 8):
            x = f"{c}_previous_day{k}"
            y = g[x].mean() if v == "rh" else g[x].sum() * (.0036 if v == "sun" else 1)
            d[f"{v}_lead{k}"] = y.where(n[x] >= 22)
    print(p.area, len(d), "days, complete", round(float(d.notna().all(axis=1).mean()), 3), flush=True)
    return d.rename_axis("date").reset_index().assign(area=p.area)


def fetch(start="2024-01-01", end="2026-12-24"):
    """Quarter by quarter, two places at a time (about 165 of the service's units per place)."""
    from concurrent.futures import ThreadPoolExecutor
    names = [f"{v}_previous_day{k}" for v in HOURLY.values() for k in range(1, 8)]
    keep = Path(os.environ.get("KEEP_PARTS", core.DATA / "source"))
    q0 = list(pd.date_range(start, end, freq="QS"))
    with ThreadPoolExecutor(2) as pool:
        out = list(pool.map(lambda p: one_place(p, q0, end, names, keep), [p for _, p in points().reset_index(drop=True).iterrows()]))
    if any(d is None for d in out):
        print("not complete:", sum(d is None for d in out), "places missing; run again"); sys.exit(1)
    pd.concat(out).round(3).to_csv(RAW, index=False)
    print("written", RAW.name)


def build():
    """Forecasts for 1 to 14 days, each corrected with errors known at the origin; on the scale that the models use."""
    import weather_build as WB
    C = context.Context("energy")
    O = observed(C)
    d = pd.read_csv(RAW, parse_dates=["date"])
    st = list(O["rain"].columns)
    fc, rows = {}, []
    for v in VARS:
        obs = O[v].copy(); obs.loc[C.idx[-1] + pd.Timedelta(days=1):] = np.nan
        normal = WB.seasonal_normal(obs.loc[:C.idx[-1]].astype(float)).reindex(C.long)
        for t in normal.index[normal.isna().any(axis=1)]:
            normal.loc[t] = normal.loc[t - pd.Timedelta(days=364)]
        L = []
        for h in range(1, core.H + 1):
            r = d.pivot(index="date", columns="area", values=f"{v}_lead{min(h, 7)}").reindex(C.long)[st]
            r = np.log1p(r) if v == "rain" else (r / 10 if v == "rh" else r)
            if h > 7:
                r = (r - normal).shift(h - 7) + normal
            x = WB.fill(WB.correct(r, obs, normal, h), obs, normal, h)
            L.append(x.to_numpy(np.float32))
            on = np.asarray((C.long >= pd.Timestamp("2024-03-01")) & (C.long <= C.idx[-1]))
            e = lambda a: float(np.sqrt(np.nanmean((np.asarray(a, float)[on] - obs.to_numpy(float)[on]) ** 2)))
            rows.append(dict(variable=v, lead=h, raw=e(r) if h <= 7 else np.nan, corrected=e(x), normal=e(normal)))
        fc[v] = np.stack(L)
    np.savez_compressed(core.DATA / "weather_l3.npz", dates=C.long.values.astype("datetime64[D]"), areas=np.array(st), **fc)
    t = pd.DataFrame(rows)
    t.to_csv(core.RESULTS / "tables/s_l3_forecast_errors.csv", index=False)
    print(t.pivot(index="lead", columns="variable", values=["raw", "corrected", "normal"]).round(3).to_string())


def forecasts(C):
    z = np.load(core.DATA / "weather_l3.npz")
    d = pd.DatetimeIndex(z["dates"].astype("datetime64[D]"))
    return {v: {h: pd.DataFrame(z[v][h - 1].astype(float), index=d, columns=list(z["areas"])).reindex(C.long) for h in R.HS} for v in VARS}


SUFFIX = {"forecast": "L3", "perfect": "L3star", "both": "L3both"}


def two_contexts(target="energy"):
    """The usual context, and one in which the temperature forecast is the mean of two weather models."""
    return context.Context(target), context.Context(target, weather_file="weather_both.npz")


def suffixes(target):
    return SUFFIX if target == "energy" else {"both": "L3both"}


def features(C, mode, h, fc, Cb=None):
    """Temperature basis plus the eight extra features, dict series -> date x p."""
    if mode == "both":
        C, mode = Cb, "forecast"
    a, b = C.hinges(mode, h), extra_features(C, mode, h, fc)
    return {s: np.concatenate([a[s], np.nan_to_num(b[s])], 1) for s in C.names}


def make_effects(C):
    we = {s: v[:C.n] for s, v in features(C, "perfect", 1, None).items()}
    return core.Effects(C.ly, C.typed[:C.n], {s: C.pooled[s][:C.n] for s in C.names}, we, **R.EFFECTS)


def full(P, org, sel, C):
    out = np.full((len(org), len(C.names), core.H), np.nan)
    out[sel] = P
    return out


def ridge(target="energy"):
    import two_stage
    C, Cb = two_contexts(target)
    fc, eff, org = forecasts(C), make_effects(C), R.origins(C)
    first = int(np.flatnonzero(C.idx[org] >= FIRST)[0]) // R.EVERY * R.EVERY          # same blocks as in the main run
    sel = np.arange(first, len(org))
    for m in suffixes(target):
        w = {h: features(C, m, h, fc, Cb) for h in R.HS}
        P = two_stage.run(C.ly, eff, None, w, C.typed, C.pooled, org[sel], R.HS, every=R.EVERY, **R.RIDGE)
        R.save(f"{target}_ridge_{SUFFIX[m]}", C, org, full(P, org, sel, C))


def plain(C, mode, h, fc):
    """The three quantities of the target day for LightGBM, with their mean over the last seven days."""
    O = observed(C)
    out, l7 = {}, {}
    one = {}
    for v in VARS:
        x = O[v] if mode == "perfect" else fc[v][h]
        one[v] = (x.to_numpy(float), O[v].rolling(7, min_periods=1).mean().to_numpy(float))
    st = list(O["rain"].columns)
    for k, D in ((0, out), (1, l7)):
        fa = {a: np.stack([one[v][k][:, j] for v in VARS], 1) for j, a in enumerate(st)}
        for s in C.names:
            m = [a for a in core.members(s) if a in fa]
            if not m:
                D[s] = np.full((len(C.long), 3), np.nan)
            elif len(m) == 1:
                D[s] = fa[m[0]]
            else:
                w = C.w[m].to_numpy(); w = w / w.sum(1, keepdims=True)
                D[s] = np.einsum("da,adp->dp", w, np.stack([fa[a] for a in m]))
    out["last7"] = l7
    return out


def gbm(target="energy", keep=.35, rounds=500):
    import gbm as G
    C, Cb = two_contexts(target)
    fc, org = forecasts(C), R.origins(C)
    kind = lambda mode: "forecast" if mode == "both" else mode
    G_table = lambda mode, o, hs, target, rng=None, kp=1.0: pd.concat([G.table(C.ly, C.pooled, C.typed, lambda h: (Cb if mode == "both" else C).temps(kind(mode), h), lambda h: plain(C, kind(mode), h, fc), o[h] if isinstance(o, dict) else o, [h], C.names,
                                                                              target, rng, kp, ("fest", "temp", "wx")) for h in hs], ignore_index=True)
    P = {m: np.full((len(org), len(C.names), core.H), np.nan) for m in suffixes(target)}
    free = R.lockdown_mask(C.idx)
    allo = np.array([i for i in range(40, C.n - 1) if free[i]])
    rng = np.random.default_rng(1)
    pos = np.full(C.n, -1); pos[org] = np.arange(len(org))
    q = list(pd.date_range("2024-01-01", "2027-01-01", freq="QS"))
    for a, b in zip(q, q[1:]):
        u = C.idx.get_indexer([a])[0] - 1
        oo = org[(org > u) & (C.idx[org] < b)]
        t0 = time.time()
        part = Path(os.environ["KEEP_PARTS"]) / f"l3gbm{'' if target == 'energy' else '_' + target}_{a.date()}.npz" if "KEEP_PARTS" in os.environ else None
        if part and part.exists():                          # quarter finished before an interruption, with the state of the random numbers after it
            z = np.load(part)
            for mode in P:
                P[mode][pos[oo]] = z[mode]
            rng.bit_generator.state = json.loads(str(z["state"]))
            continue
        for g in R.GROUPS:
            kp = min(1.0, keep * 14 / (len(g) * 2.5))
            tr = G_table("perfect", {h: allo[allo + h <= u] for h in g}, g, True, rng, kp)
            m, cols = G.fit(tr, rounds=rounds)
            for mode in P:
                te = G_table(mode, oo, g, False)
                p = m.predict(te[cols].to_numpy(np.float32), num_threads=G.PARAMS["num_threads"]) + te["_L"].to_numpy()
                P[mode][pos[te["_o"].to_numpy()], te["_j"].to_numpy(), te["h"].to_numpy() - 1] = p
        if part:
            np.savez(part, state=json.dumps(rng.bit_generator.state), **{mode: P[mode][pos[oo]] for mode in P})
        print("L3", a.date(), round(time.time() - t0), "s", flush=True)
    for mode, p in P.items():
        R.save(f"{target}_gbm_{SUFFIX[mode]}", C, org, p)


def fm(folder):
    from fm_effects import SMALL, target_effects, unpack_forecast
    C, Cb = two_contexts()
    fc, org = forecasts(C), R.origins(C)
    memo = {}

    def w(mode, h):
        if (mode, h) not in memo:
            memo[(mode, h)] = features(C, mode, h, fc, Cb)
        return memo[(mode, h)]
    E = target_effects(C, org, "L3", eff=make_effects(C), weather=w, modes=list(SUFFIX))
    late = C.idx[org] >= FIRST
    for name in SMALL:
        f = Path(folder) / f"energy_{name}_L3.npz"
        if not f.exists():
            print("not there:", f.name); continue
        M, _ = unpack_forecast(dict(np.load(f)))
        for m, e in E.items():
            R.save(f"energy_{name}_{SUFFIX[m]}", C, org, np.where(late[:, None, None], M + e, np.nan))


def fm_here(name, target="peak", per=8):
    """One of the three foundation models on this computer: reads the series without the L3 effects from every origin since FIRST (or the date in FM_FIRST); then the effects of the target days are put back."""
    import fm as Z
    import make_fm_inputs as M
    from fm_effects import target_effects
    C, Cb = two_contexts(target)
    fc, org = forecasts(C), R.origins(C)
    X = M.adjusted(C, org, "L3")
    E = target_effects(C, org, "L3", eff=make_effects(C), weather=lambda mode, h: features(C, mode, h, fc, Cb), modes=list(suffixes(target)))
    root = Path(os.environ.get("FM_MODELS", core.ROOT / "models")) / {"chronos2": "chronos-2", "timesfm3": "timesfm-3.0-pytorch", "chronos3s": "chronos-3-small"}[name]
    m = {"chronos2": lambda: Z.Chronos2(str(root)), "chronos3s": lambda: Z.Chronos3(str(root), "chronos3s"), "timesfm3": lambda: Z.TimesFM3(str(root), batch=40 * per)}[name]()
    sel, med, t0 = np.flatnonzero(C.idx[org] >= pd.Timestamp(os.environ.get("FM_FIRST", FIRST))), np.full((len(org), len(C.names), core.H), np.nan), time.time()
    part = Path(os.environ["KEEP_PARTS"]) / f"l3fm_{target}_{name}.npz" if "KEEP_PARTS" in os.environ else None
    if part and part.exists():
        med = np.load(part)["med"]
    todo = [i for i in sel if not np.isfinite(med[i, 0, 0])]
    for a in range(0, len(todo), per):
        ii = todo[a:a + per]
        H = [X[i // R.EVERY, i % R.EVERY:i % R.EVERY + M.CTX, j] for i in ii for j in range(len(C.names))]
        med[ii] = m(H, batch=40 * per)[:, :, 4].reshape(len(ii), len(C.names), core.H)
        if a // per % 20 == 19:
            print(name, target, a + per, "of", len(todo), round((time.time() - t0) / 60), "min", flush=True)
            if part:
                np.savez(part, med=med)
    if part:
        np.savez(part, med=med)
    for k, e in E.items():
        R.save(f"{target}_{name}_{SUFFIX[k]}", C, org, med + e)


def analyse():
    """23 large states, target days from 1 March 2024: error with rain, humidity and sunshine (L3) against temperature only (L2)."""
    import analysis as A
    import combine as K
    C = context.Context("energy")
    org = R.origins(C)
    F = A.Frame(C, org, first="2024-03-01")
    big = [C.names.index(a) for a in np.load(core.DATA / "weather_l3.npz")["areas"]]
    get = {"ridge": lambda l: K.load("energy", "ridge", l), "LightGBM": lambda l: K.load("energy", "gbm", l), "FM": lambda l: K.fm("energy", l)}
    P = {(m, l): f(l) for m, f in get.items() for l in ("L2", "L3", "L2star", "L3star")}
    for l in ("L2", "L3", "L2star", "L3star"):
        P[("combination", l)] = np.mean([P[(m, l)] for m in get], axis=0)
    month = pd.DatetimeIndex(F.date.ravel()).month.to_numpy().reshape(F.date.shape)
    rows = []
    for m in ("ridge", "LightGBM", "FM", "combination"):
        for h in (1, 2, 3, 5, 7, 10, 14):
            for tag, on in (("all", np.ones(F.date.shape, bool)), ("June to September", (month >= 6) & (month <= 9))):
                for s, name in ((big, "areas"), ([39], "India")):
                    r = dict(model=m, horizon=h, period=tag, series=name, days=int((on & F.test)[:, h - 1].sum()))
                    for l in ("L2", "L3", "L2star", "L3star"):
                        e = np.where(on[:, None], F.scaled(P[(m, l)]), np.nan)
                        r[f"MASE {l}"] = np.nanmean(e[:, s, h - 1])
                        r[f"MAPE {l}"] = np.nanmean(np.where(on[:, None], F.pct(P[(m, l)]), np.nan)[:, s, h - 1])
                    r["change"], r["low"], r["high"] = A.rel_ci(F, P[(m, "L3")], P[(m, "L2")], h, series=s, mask=on, draws=2000)
                    r["perfect"], r["perfect low"], r["perfect high"] = A.rel_ci(F, P[(m, "L3star")], P[(m, "L2star")], h, series=s, mask=on, draws=2000)
                    rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(core.RESULTS / "tables/s_l3.csv", index=False)
    print(d.round(3).to_string())


def rain():
    """India, day-ahead: does the signed error still follow the change of rain when the models know the rain forecast? Same definitions as secondary.rain_errors."""
    import combine as K
    import secondary as S
    C, F = S.frame("energy")
    y, day = F.Y[:, 39, 1], S.dates(F, 2)
    three = lambda l: (K.load("energy", "ridge", l) + K.load("energy", "gbm", l) + K.fm("energy", l)) / 3
    d = pd.DataFrame({l: 100 * (np.exp(P[:, 39, 1]) / y - 1) for l, P in (("L2", K.combination("energy", "L2")), ("L3", three("L3")), ("L3star", three("L3star")))}, index=day)
    g = pd.read_csv(core.DATA / "source/gs_weather_daily.csv.gz", parse_dates=["date"]).pivot(index="date", columns="state", values="precip_mm")
    w = C.Yact.loc["2023":, g.columns].mean()
    r = (g * (w / w.sum())).sum(axis=1, min_count=len(w))
    d = d.assign(change=(r - r.rolling(7).mean().shift(2)).reindex(day))[F.test[:, 1]].dropna()
    t = d.groupby(pd.qcut(d.change, 10, labels=range(1, 11)), observed=True).agg(days=("change", "size"), change=("change", "mean"), L2=("L2", "mean"), L3=("L3", "mean"), L3star=("L3star", "mean"))
    t.rename_axis("tenth").to_csv(core.RESULTS / "tables/s_l3_rain.csv")
    c = pd.DataFrame([dict(days=len(d), **{l: d[l].corr(d.change, method="spearman") for l in ("L2", "L3", "L3star")})])
    c.to_csv(core.RESULTS / "tables/s_l3_rain_correlation.csv", index=False)
    print(t.round(2).to_string()); print(c.round(3).to_string())


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])

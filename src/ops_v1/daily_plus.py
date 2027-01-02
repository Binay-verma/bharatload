"""Exploratory daily forecast: the system with all additions, next to the registered one (daily.py), which this program only reads.

The system is the one of the paper's section on additions: ridge, LightGBM and FM with the mean of several weather models, rain, humidity
and sunshine (weight 1/4 each), the recurrent network (1/4) and, for the energy, the change that the corrected festival dates and the separate festival
weights make (weight 3/4). The temperature is the mean of GFS and ECMWF and, in forecasts made from 3 January 2027 on, of GFS, ECMWF and AIFS, the
machine-learning model of the ECMWF (rules and test: docs/ops_v1/PROTOCOL_CHANGES.md, 2 January 2027). It is no part of the registered test of 2027;
nothing here can change a file of data/ops_v1_daily.

python daily_plus.py              weather, forecast from the last day for which daily.py has made one, and the comparison of both systems
python daily_plus.py history      once: errors of the back-test for the 80 % ranges -> results/ops_v1/forecasts/plus_history.npz
python daily_plus.py check DAY    the forecast of a day of the back-test, made by this program, against the stored one
python daily_plus.py trial        after a change of this program: the newest forecast once more in another folder -> trial_DAY.csv, which is used nowhere
Files: data/ops_v1_daily_plus
"""
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import core
import daily as D

OUT = Path(os.environ.get("OPS_PLUS", core.ROOT / "data/ops_v1_daily_plus"))
HISTORY = core.ROOT / "results/ops_v1/forecasts/plus_history.npz"
LEADS = range(1, 8)
MEASURED = {"precip_mm": "precipitation_sum", "rh_mean_pct": "relative_humidity_2m_mean", "sw_rad_mj": "shortwave_radiation_sum"}
ECMWF, AIFS = "ecmwf_ifs025", "ecmwf_aifs025_single"


def read(name, **kw):
    f = OUT / name
    return pd.read_csv(f, **kw) if f.exists() else None


def places():
    p = D.points()[0]
    return p[p.tier == 1]


def day_values(h, names, need=22):
    """Daily rain and sunshine (sums) and humidity (mean) from hourly values, units of the study. names: quantity -> column."""
    x = pd.DataFrame(h, columns=list(names.values())).astype(float).set_axis(pd.DatetimeIndex(h["time"]))
    g = x.groupby(x.index.normalize())
    n = g.count()
    return pd.DataFrame({v: (g[c].mean() if v.startswith("rh") else g[c].sum() * (.0036 if v.startswith("sun") else 1)).where(n[c] >= need) for v, c in names.items()}).rename_axis("date").reset_index()


def most_hours(j, name, need=20):
    """Mean of the hourly values of a day with at least 20 of them, as in the archive of AIFS."""
    h = pd.Series(j["hourly"][name], index=pd.DatetimeIndex(j["hourly"]["time"]), dtype=float)
    g = h.groupby(h.index.normalize())
    return g.mean().where(g.count() >= need)


def aifs(T):
    """Archived forecasts of AIFS for the days after the study and its forecast of today. The system works without them, with a warning."""
    p, old, names = places(), read("aifs.csv", parse_dates=["date"]), {f"lead{k}": f"temperature_2m_previous_day{k}" for k in LEADS}
    f = OUT / f"today_aifs_{T.date()}.csv"
    if f.exists():
        return
    late, A, B = max((pd.Timestamp(D.now().date()) - T).days - 1, 0), [], []
    a = D.END + pd.Timedelta(days=1) if old is None else max(D.END + pd.Timedelta(days=1), min(T - pd.Timedelta(days=9), old.date.max() + pd.Timedelta(days=1)))
    try:
        for i in range(0, len(p), 8):
            s = p.iloc[i:i + 8]
            if T > D.END:
                for x, j in zip(s.id, D.ask("previous-runs-api", "forecast", s, hourly=",".join(names.values()), models=AIFS, start_date=str(a.date()), end_date=str(T.date()))):
                    A.append(pd.DataFrame({n: most_hours(j, c) for n, c in names.items()}).rename_axis("date").reset_index().assign(id=x))
            for x, j in zip(s.id, D.ask("api", "forecast", s, hourly="temperature_2m", models=AIFS, forecast_days=9, past_days=late)):
                B.append(most_hours(j, "temperature_2m").rename("mean").rename_axis("date").reset_index().assign(id=x))
            time.sleep(1)
    except D.NoWeather as x:
        print(f"::warning::AIFS: {x}; the forecast is made with GFS and ECMWF only"); return
    if A:
        d = pd.concat([x for x in (old, *A) if x is not None]).drop_duplicates(["id", "date"], keep="last").sort_values(["id", "date"])
        d[["id", "date", *names]].to_csv(OUT / "aifs.csv", index=False, float_format="%.3f")
    pd.concat(B)[["id", "date", "mean"]].to_csv(f, index=False, float_format="%.3f")


def three_models(T, pts):
    """AIFS corrected with its own past errors, like the others, and the mean of the three models in place of the mean of GFS and ECMWF (program of the test: more_weather.py)."""
    import weather_build as WB
    today = read(f"today_aifs_{T.date()}.csv", parse_dates=["date"])
    if today is None:
        return 0
    a = pd.read_csv(D.STUDY / "source/weather_more_models.csv.gz", parse_dates=["date"]).query("model == 'aifs'").drop(columns="model")
    a = pd.concat([x for x in (a[a.date <= D.END], read("aifs.csv", parse_dates=["date"])) if x is not None], ignore_index=True)
    z, ec = np.load(core.DATA / "weather_mean.npz"), np.load(core.DATA / "weather_ecmwf.npz")["fc"].astype(float)
    idx = pd.DatetimeIndex(z["dates"].astype("datetime64[D]"))
    F = lambda x: pd.DataFrame(x.astype(float), index=idx, columns=list(z["areas"]))
    obs, normal, gfs = F(z["obs"]), F(z["normal"]), z["fc"].astype(float)
    ec = np.where(np.abs(ec - gfs) > 1e-6, ec, np.nan)                         # areas and days without ECMWF hold the GFS value in the file
    now, out = WB.area_means(today.rename(columns={"mean": "v"})[["id", "date", "v"]], pts, "v", idx), gfs.copy()
    big = [list(z["areas"]).index(x) for x in places().area]
    for h in range(1, core.H + 1):
        if h <= 7:
            r = WB.area_means(a.rename(columns={f"lead{h}": "v"})[["id", "date", "v"]], pts, "v", idx)
            r.loc[T + pd.Timedelta(days=h)] = now.loc[T + pd.Timedelta(days=h)]
            r7 = r
        else:
            r = (r7 - normal).shift(h - 7) + normal
        m = np.nanmean(np.stack([gfs[h - 1], ec[h - 1], WB.correct(r, obs, normal, h).to_numpy()]), 0)
        out[h - 1][:, big] = m[:, big]
    np.savez_compressed(core.DATA / "weather_both.npz", fc=out.astype(np.float32), **{k: z[k] for k in ("dates", "areas", "obs", "normal")})
    return int(now.loc[T + pd.Timedelta(days=1):T + pd.Timedelta(days=7)].iloc[:, big].notna().all(axis=1).sum())


def weather(T):
    """Everything that daily.py does not load: ECMWF temperature, and rain, humidity and sunshine, measured and forecast. 23 places."""
    from level3 import HOURLY
    p = places()
    old = {k: read(f"{k}.csv", parse_dates=["date"]) for k in ("ecmwf", "extra_forecasts", "extra_measured")}
    a = min([T - pd.Timedelta(days=9)] + [d.date.max() + pd.Timedelta(days=1) for d in old.values() if d is not None])
    a = D.END + pd.Timedelta(days=1) if any(d is None for d in old.values()) else max(a, D.END + pd.Timedelta(days=1))
    if T > D.END:
        q, new = dict(start_date=str(a.date()), end_date=str(T.date())), {k: [] for k in old}
        for i in range(0, len(p), 8):
            s = p.iloc[i:i + 8]
            t = {f"mean_lead{k}": f"temperature_2m_previous_day{k}" for k in LEADS}
            for x, j in zip(s.id, D.ask("previous-runs-api", "forecast", s, hourly=",".join(t.values()), models=ECMWF, **q)):
                new["ecmwf"].append(pd.DataFrame({n: D.daily_mean(j, c) for n, c in t.items()}).rename_axis("date").reset_index().assign(id=x))
            r = {f"{v}_lead{k}": f"{c}_previous_day{k}" for v, c in HOURLY.items() for k in LEADS}
            for x, j in zip(s.area, D.ask("previous-runs-api", "forecast", s, hourly=",".join(r.values()), models="gfs_seamless", **q)):
                new["extra_forecasts"].append(day_values(j["hourly"], r).assign(area=x))
            for x, j in zip(s.area, D.ask("archive-api", "archive", s, daily=",".join(MEASURED.values()), **q)):
                new["extra_measured"].append(pd.DataFrame({n: j["daily"][c] for n, c in MEASURED.items()}).assign(date=pd.to_datetime(j["daily"]["time"]), state=x))
            time.sleep(1)
        for k, v in new.items():
            key = [{"ecmwf": "id", "extra_forecasts": "area", "extra_measured": "state"}[k], "date"]
            d = pd.concat([x for x in (old[k], *v) if x is not None]).drop_duplicates(key, keep="last").sort_values(key)
            d[key + [c for c in d.columns if c not in key]].to_csv(OUT / f"{k}.csv", index=False, float_format="%.3f")
    f = OUT / f"today_{T.date()}.csv"
    if not f.exists():
        late, R = max((pd.Timestamp(D.now().date()) - T).days - 1, 0), []
        for i in range(0, len(p), 8):
            s = p.iloc[i:i + 8]
            A = D.ask("api", "forecast", s, hourly="temperature_2m", models=ECMWF, forecast_days=9, past_days=late)
            B = D.ask("api", "forecast", s, hourly=",".join(HOURLY.values()), models="gfs_seamless", forecast_days=9, past_days=late)
            R += [day_values(y["hourly"], HOURLY).merge(D.daily_mean(x, "temperature_2m").rename("mean").rename_axis("date").reset_index(), how="outer").assign(id=n, area=g) for n, g, x, y in zip(s.id, s.area, A, B)]
        pd.concat(R)[["id", "area", "date", "mean", *HOURLY]].to_csv(f, index=False, float_format="%.3f")
    aifs(T)
    print("additional weather up to", T.date())


def folder(d):
    """The folder of daily.py (demand, festivals, GFS temperature) and the weather of the additions, built by the programs of the study."""
    import shutil
    import explore
    import level3 as L
    import weather_build as WB
    T = D.work_folder(d)
    d = Path(d); (d / "source").mkdir(); (d / "results/tables").mkdir(parents=True)
    today = read(f"today_{T.date()}.csv", parse_dates=["date"])
    pts, g, o, _, c = WB.read_archive(None)
    e = ARCHIVE(D.STUDY / "source/weather_archive.zip")[3]
    join = lambda a, b: pd.concat([x for x in (a[a.date <= D.END], b) if x is not None], ignore_index=True)
    e = join(e, read("ecmwf.csv", parse_dates=["date"]))
    WB.read_archive = lambda path: (pts, g, o, e, pd.concat([c, today[["id", "date", "mean"]].assign(model="ecmwf")]))
    r = join(pd.read_csv(D.STUDY / "source/l3_gfs_previous_days.csv.gz", parse_dates=["date"]), read("extra_forecasts.csv", parse_dates=["date"]))
    ahead = []
    for k in LEADS:                                                           # the forecast of today for day T + k is the forecast made k days before
        x = today[today.date == T + pd.Timedelta(days=k)]
        ahead.append(pd.DataFrame({"date": x.date, "area": x.area, **{f"{v}_lead{k}": x[v] for v in L.HOURLY}}))
    L.RAW = d / "source/l3_gfs_previous_days.csv.gz"
    pd.concat([r, *ahead], ignore_index=True).to_csv(L.RAW, index=False)
    join(pd.read_csv(D.STUDY / "source/gs_weather_daily.csv.gz", parse_dates=["date"]), read("extra_measured.csv", parse_dates=["date"])).to_csv(d / "source/gs_weather_daily.csv.gz", index=False)
    for n in ("festival_corrections.csv", "festival_dates.csv", "festival_check_settings.json"):
        shutil.copy(D.STUDY / n, d / n)
    pd.concat([pd.read_csv(D.STUDY / n, dtype=str) for n in ("festival_corrections.csv", "festival_corrections_2027.csv")]).to_csv(d / "festival_corrections.csv", index=False)      # dates after the study, added when the states publish their lists
    core.DATA, core.RESULTS = d, d / "results"
    explore.weather()
    print("days of the forecast of AIFS that are used:", three_models(T, pts))
    L.build()
    return T


def foundation(histories):
    """Medians of the three foundation models; histories: name -> days x series. Every model is loaded once."""
    import fm as Z
    from threadpoolctl import threadpool_limits
    out = {k: [] for k in histories}
    with threadpool_limits(int(os.environ.get("THREADS", 2))):
        for m, (repo, name) in D.MODELS.items():
            root = Path(os.environ.get("FM_MODELS", "/none")) / name
            if not root.exists():
                from huggingface_hub import snapshot_download
                root = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors"])
            model = {"chronos2": lambda: Z.Chronos2(str(root)), "chronos3s": lambda: Z.Chronos3(str(root), "chronos3s"), "timesfm3": lambda: Z.TimesFM3(str(root), batch=40)}[m]()
            for k, X in histories.items():
                assert X.shape[0] == 730
                out[k].append(model([X[:, j] for j in range(X.shape[1])], batch=40)[:, :, 4])
            del model
    return {k: np.mean(v, axis=0) for k, v in out.items()}


def trees(C, Cb, T, fc):
    """LightGBM of level3.py for the quarter of day T."""
    import gbm as G
    import level3 as L
    import run_local as R
    free = R.lockdown_mask(C.idx)
    allo = np.array([i for i in range(40, C.n - 1) if free[i]])
    u = C.idx.get_loc(T.to_period("Q").start_time) - 1
    rng, P = np.random.default_rng(1), np.full((len(C.names), core.H), np.nan)
    tab = lambda cx, mode, o, h, target, r=None, kp=1.0: G.table(C.ly, C.pooled, C.typed, lambda k: cx.temps(mode, k), lambda k: L.plain(C, mode, k, fc), o, [h], C.names, target, r, kp, ("fest", "temp", "wx"))
    for g in R.GROUPS:
        kp = min(1.0, .35 * 14 / (len(g) * 2.5))
        m, cols = G.fit(pd.concat([tab(C, "perfect", allo[allo + h <= u], h, True, rng, kp) for h in g], ignore_index=True), rounds=500)
        te = pd.concat([tab(Cb, "forecast", np.array([C.n - 1]), h, False) for h in g], ignore_index=True)
        P[te["_j"], te["h"] - 1] = m.predict(te[cols].to_numpy(np.float32), num_threads=G.PARAMS["num_threads"]) + te["_L"].to_numpy()
    return P


def network(C, Cb, T, store):
    """Recurrent network of run_local.gru, trained once per half-year on the days before it; the weights are kept in store."""
    import gru as N
    import run_local as R
    import torch
    torch.set_num_threads(int(os.environ.get("THREADS", 2)))
    a = pd.Timestamp(T.year, 1 if T.month < 7 else 7, 1)
    M = pd.DataFrame({s: C.temps("perfect")[s][:, 0] for s in C.names}, index=C.long).ffill()
    data = N.Data(C.ly.reindex(C.long), C.pooled, C.typed, M, C.names)
    data.L[C.n:] = np.nan
    free = R.lockdown_mask(C.idx, before=N.CTX)
    u = C.idx.get_loc(a) - 1
    ok = np.array([t for t in range(N.CTX + 6, C.n - core.H) if free[t] and t + core.H <= u])
    tf = {h: ((np.stack([Cb.temps("forecast", h)[s][:, 0] for s in C.names], 1) - data.mu) / data.sd).astype(np.float32) for h in R.HS}
    out = []
    for seed in (0, 1):
        f = Path(store) / f"network_{C.target}_{a.date()}_{seed}.pt"
        if f.exists():
            net = N.Net(len(C.names), data.enc_dim(), data.dec_dim(), data.typed.shape[1])
            net.load_state_dict(torch.load(f, weights_only=True)); net.eval()
        else:
            net = N.train(data, ok, seed=seed)
            torch.save(net.state_dict(), f); print("network trained:", f.name, flush=True)
        out.append(N.predict(net, data, np.array([C.n - 1]), tf)[0, :, :, 4])
    return np.mean(out, axis=0)


def system(base, store):
    """Log forecasts of the system with all additions, target -> [series, horizon]. base: the same for the registered system (energy only)."""
    import festival_check as V
    import level3 as L
    import make_fm_inputs as M
    import run_local as R
    from fm_effects import target_effects
    import two_stage
    from threadpoolctl import threadpool_limits
    P, X, E = {}, {}, {}
    for target in D.UNIT:
        C, Cb = L.two_contexts(target)
        T, org, fc = C.idx[-1], np.array([C.n - 1]), L.forecasts(C)
        eff = L.make_effects(C)
        w = {h: L.features(C, "both", h, fc, Cb) for h in R.HS}
        with threadpool_limits(1):
            ridge = two_stage.run(C.ly, eff, None, w, C.typed, C.pooled, org, R.HS, every=R.EVERY, **R.RIDGE)[0]
        X[target] = M.adjusted(C, org, "L3")[0, :M.CTX]
        E[target] = target_effects(C, org, "L3", eff=eff, weather=lambda mode, h: w[h], modes=["both"])["both"][0]
        P[target] = dict(ridge=ridge, gbm=trees(C, Cb, T, fc), gru=network(C, Cb, T, store))
        print(target, "models fitted", flush=True)
    C, s = V.Checked("energy"), V.settings()
    org = np.array([C.n - 1])
    eff = V.effects(C, bayes=s["bayes"])
    fest = dict(ridge=V.ridge(C, org, eff)[0], gbm=V.gbm(C, org, bool(s["gbm_adjusted"]), setting=dict(bayes=s["bayes"]))[0])
    b, t = eff.fit(org[0]), org[0]
    X["fest"] = np.stack([C.ly[a].to_numpy()[t - M.CTX + 1:t + 1] - eff.X[a][t - M.CTX + 1:t + 1] @ b[a] for a in C.names], 1)
    E["fest"] = np.stack([[np.concatenate([C.flags[a][t + h], C.hinges("forecast", h)[a][t + h]]) @ b[a] for h in R.HS] for a in C.names])
    F = foundation(X)
    out = {k: (v["ridge"] + v["gbm"] + F[k] + E[k] + v["gru"]) / 4 for k, v in P.items()}
    new = (fest["ridge"] + fest["gbm"] + F["fest"] + E["fest"]) / 3
    parts = dict(additions=dict(out), festival=new, **{f"{k} {m}": v[m] for k, v in P.items() for m in v}, **{f"{k} fm": F[k] + E[k] for k in F})
    out["energy"] = out["energy"] + .75 * (new - base)
    return out, parts


def errors(target):
    """Log errors known by now: back-test and the forecasts of this program. [origin, series, horizon]"""
    z = np.load(HISTORY)
    idx, P, names = pd.DatetimeIndex(z["origin"].astype("datetime64[D]")), z[target].astype(float), list(z["series"])
    for f in sorted(OUT.glob("forecast_*.csv")):
        d = pd.read_csv(f, parse_dates=["origin"]); d = d[d.quantity == target]
        idx = idx.append(pd.DatetimeIndex([d.origin.iloc[0]]))
        P = np.concatenate([P, np.log(d.pivot(index="area", columns="horizon", values="forecast").loc[names].to_numpy())[None]])
    Y = D.panel(target)[names].where(D.panel(target, "scored")[names].astype(bool))
    return idx, np.stack([np.log(Y.reindex(idx + pd.Timedelta(days=h)).to_numpy()) for h in range(1, core.H + 1)], -1) - P


def registered():
    return sorted(D.OUT.glob("forecast_*.csv"))[-1]


def forecast():
    t0, f = time.time(), registered()
    T = pd.Timestamp(f.stem.split("_")[1])
    if (OUT / f"forecast_{T.date()}.csv").exists():
        print("the forecast from", T.date(), "exists already"); return
    if T != D.panel("energy").index[-1]:
        print("daily.py has not made the forecast from the last known day yet"); return
    weather(T)
    r = pd.read_csv(f); r = r[r.quantity == "energy"]
    base = np.log(r.pivot(index="area", columns="horizon", values="forecast").loc[core.SERIES].to_numpy())
    with tempfile.TemporaryDirectory() as d:
        assert folder(d) == T
        P, _ = system(base, OUT)
    rows = []
    for target, p in P.items():
        assert np.isfinite(p).all() and p.shape == (40, core.H)
        idx, e = errors(target)
        for j, s in enumerate(core.SERIES):
            for h in range(1, core.H + 1):
                past = e[(idx >= T - pd.Timedelta(days=h + 364)) & (idx <= T - pd.Timedelta(days=h)), j, h - 1]
                v, q = np.exp(p[j, h - 1]), np.exp(p[j, h - 1] + np.nanquantile(past, [.1, .9]))
                rows.append(dict(origin=T.date(), target_date=(T + pd.Timedelta(days=h)).date(), horizon=h, quantity=target, unit=D.UNIT[target], area=s, forecast=round(float(v), 2), low10=round(float(q[0]), 2), high90=round(float(q[1]), 2)))
    x = pd.DataFrame(rows).assign(made=D.now().isoformat(sep=" "))
    x.to_csv(OUT / f"forecast_{T.date()}.csv", index=False)
    i = x[(x.area == "India") & (x.horizon <= 3)]
    print(i[["target_date", "quantity", "forecast", "low10", "high90"]].to_string(index=False)); print("minutes", round((time.time() - t0) / 60, 1))


def trial():
    """The newest stored forecast is made again with the present program and the present weather forecasts, to see that a change works. The stored forecast stays."""
    global OUT
    import shutil
    T = registered().stem.split("_")[1]
    name, keep = f"forecast_{T}.csv", OUT
    if not (keep / name).exists():
        print("no stored forecast from", T); return
    with tempfile.TemporaryDirectory() as t:
        OUT = Path(shutil.copytree(keep, Path(t) / "plus"))
        (OUT / name).unlink()
        forecast()
        new, air = read(name), read(f"today_aifs_{T}.csv")
        OUT = keep
    k = ["origin", "target_date", "horizon", "quantity", "unit", "area"]
    d = read(name)[k + ["forecast"]].merge(new[k + ["forecast", "made"]], on=k, suffixes=("_stored", "_trial"))
    d["change_pct"] = (100 * (d.forecast_trial / d.forecast_stored - 1)).round(3)
    d.assign(aifs_places=0 if air is None else air.id.nunique()).to_csv(OUT / f"trial_{T}.csv", index=False)
    print(d[(d.area == "India") & (d.horizon <= 7)].to_string(index=False))


def compare():
    """Both systems on the same days; page README.md."""
    y = {t: D.panel(t).where(D.panel(t, "scored").astype(bool)) for t in D.UNIT}
    F = sorted(OUT.glob("forecast_*.csv"))
    if not F:
        return
    k = ["origin", "target_date", "horizon", "quantity", "area"]
    d = pd.concat(map(pd.read_csv, F)).merge(pd.concat(pd.read_csv(D.OUT / f.name)[k + ["forecast"]] for f in F), on=k, suffixes=("", "_registered"))
    d["actual"] = [y[q][a].get(pd.Timestamp(t), np.nan) for q, a, t in zip(d.quantity, d.area, d.target_date)]
    i = d[(d.origin == d.origin.max()) & (d.area == "India")].pivot(index="target_date", columns="quantity", values=["forecast", "forecast_registered"])
    text = ["# Daily forecasts of the system with all additions", "**Exploratory.** This page is no part of the registered test. The registered forecasts are in [ops_v1_daily](../ops_v1_daily/README.md). "
            "Here the same models also read a second weather model, rain, humidity and sunshine; a recurrent network and corrected festival dates are added (`src/ops_v1/daily_plus.py`). "
            "Forecasts with data up to 2 January 2027 or later also use AIFS, the machine-learning weather model of the ECMWF, as third source of the temperature. On past days since August 2025 this lowered the day-ahead error for India by 7 %.",
            f"Last day with known demand: {d.origin.max()}. Forecast made on {d.made.max()}.", "## India, next 14 days",
            "\n".join(["| Day | Energy, GWh | Registered system | Daily peak, GW | Registered system |", "|---|---|---|---|---|"] + [f"| {t} | {r['forecast', 'energy']:,.0f} | {r['forecast_registered', 'energy']:,.0f} | {r['forecast', 'peak'] / 1000:,.1f} | {r['forecast_registered', 'peak'] / 1000:,.1f} |" for t, r in i.iterrows()])]
    d = d[d.actual.notna()].copy()
    if len(d):
        d["error_pct"], d["error_pct_registered"] = 100 * (d.forecast / d.actual - 1), 100 * (d.forecast_registered / d.actual - 1)
        d.round(3).to_csv(OUT / "scores.csv", index=False)
        d["group"] = np.where(d.area == "India", "India", np.where(d.area.isin(core.ALL34), "34 areas", "regions"))
        g = d.assign(a=d.error_pct.abs(), b=d.error_pct_registered.abs()).groupby(["quantity", "group", "horizon"]).agg(days=("target_date", "nunique"), plus=("a", "mean"), registered=("b", "mean")).reset_index()
        g.round(3).to_csv(OUT / "summary.csv", index=False)
        text += ["## Mean absolute percentage error so far, same days", "Single weeks say little. In the back-test from July 2024 on the additions lowered the day-ahead error of the energy by about 8 %.",
                 "\n".join(["| Quantity | Series | Days ahead | Days | With all additions | Registered system |", "|---|---|---|---|---|---|"] + [f"| {r.quantity} | {r.group} | {r.horizon} | {r.days} | {r.plus:.2f} | {r.registered:.2f} |" for r in g[g.horizon.isin([1, 2, 7, 14]) & (g.group != "regions")].itertuples()])]
    (OUT / "README.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")
    print("page written")


def stored():
    """The system of the back-test from its stored parts, and the registered system: energy [origin, series, horizon], logs."""
    import combine as K
    new = (K.load("energy", "ridge", "L2fest") + K.load("energy", "gbm", "L2fest") + np.mean([K.load("energy", m, "L2fest") for m in D.MODELS], axis=0)) / 3
    old = K.combination("energy", "L2")
    return K.load("energy", "additions", "L3"), new, old


def unpack(f):
    z = np.load(f)
    return pd.DatetimeIndex(z["origin"].astype("datetime64[D]")), list(z["series"]), np.where(z["step"] == -32768, np.nan, z["ref"][:, :, None].astype(float) + z["step"] * 1e-4)


def history(first="2025-11-01"):
    """The back-test of the system as it runs now, with three temperature models (aifs_full.py pack)."""
    idx, names, E = unpack(core.ROOT / "results/ops_v1/forecasts/energy_additions-aifs_L3.npz")
    P = unpack(core.ROOT / "results/ops_v1/forecasts/peak_additions-aifs_L3.npz")[2]
    on = idx >= first
    np.savez_compressed(HISTORY, origin=idx[on].values.astype("datetime64[D]"), series=np.array(names), energy=E[on].astype(np.float32), peak=P[on].astype(np.float32))
    print("stored", on.sum(), "origins, missing", int(np.isnan(E[on]).sum()), int(np.isnan(P[on]).sum()))


def check(day):
    """A day inside the back-test: all files are cut at that day, the forecasts made k days before stand for the forecast of today."""
    global OUT
    T = pd.Timestamp(day)
    assert D.END == T, "set OPS_END to the same day"
    _, g, _, e, _ = D.points()
    r = pd.read_csv(D.STUDY / "source/l3_gfs_previous_days.csv.gz", parse_dates=["date"])
    _, new, old = stored()
    (i, _, energy), (_, _, peak) = [unpack(core.ROOT / f"results/ops_v1/forecasts/{k}_additions-aifs_L3.npz") for k in D.UNIT]
    i, n = i.get_loc(T), unpack(core.ROOT / "results/ops_v1/forecasts/peak_additions_L3.npz")[0].get_loc(T)
    air = pd.read_csv(D.STUDY / "source/weather_more_models.csv.gz", parse_dates=["date"]).query("model == 'aifs'")
    area = places().set_index("id").area
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b, tempfile.TemporaryDirectory() as d:
        D.OUT, OUT = Path(a), Path(b)
        cut = Path(a) / "source"; cut.mkdir()
        x = pd.read_csv(D.STUDY / "source/gs_weather_daily.csv.gz", parse_dates=["date"]); x[x.date <= T].to_csv(cut / "gs_weather_daily.csv.gz", index=False)
        (cut / "weather_archive.zip").symlink_to(D.STUDY / "source/weather_archive.zip")
        weather_build.SRC = cut
        at = lambda x, k, c: x[x.date == T + pd.Timedelta(days=k)][c]
        pd.concat([at(g, k, ["id", "date", f"mean_lead{k}"]).set_axis(["id", "date", "mean"], axis=1) for k in LEADS]).to_csv(D.OUT / f"weather_today_{T.date()}.csv", index=False)
        x = pd.concat([at(e, k, ["id", "date", f"mean_lead{k}"]).set_axis(["id", "date", "mean"], axis=1).assign(area=lambda q: q.id.map(area))
                       .merge(at(r, k, ["area", "date", *[f"{v}_lead{k}" for v in ("rain", "rh", "sun")]]).set_axis(["area", "date", "rain", "rh", "sun"], axis=1)) for k in LEADS])
        x.to_csv(OUT / f"today_{T.date()}.csv", index=False)
        pd.concat([at(air, k, ["id", "date", f"lead{k}"]).set_axis(["id", "date", "mean"], axis=1) for k in LEADS]).to_csv(OUT / f"today_aifs_{T.date()}.csv", index=False)
        assert folder(d) == T
        P, parts = system(old[n], os.environ.get("KEEP_PARTS", b))
    say = lambda n, p, q: print(f"{n:<28} mean difference {100 * np.nanmean(np.abs(p - q)):.3f} %, largest {100 * np.nanmax(np.abs(p - q)):.3f} %, day-ahead India {100 * (p - q)[39, 1]:+.3f} %")
    say("energy, all additions", P["energy"], energy[i])
    say("festival part", parts["festival"], new[n])
    say("peak, all additions", P["peak"], peak[i])


import weather_build
ARCHIVE = weather_build.read_archive

if __name__ == "__main__":
    what = sys.argv[1:] or ["run"]
    if what[0] == "history":
        history()
    elif what[0] == "check":
        check(what[1])
    elif what[0] == "trial":
        trial()
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        try:
            forecast()
        except D.NoWeather as x:
            print(f"::warning::{x}; no exploratory forecast in this run")
        compare()

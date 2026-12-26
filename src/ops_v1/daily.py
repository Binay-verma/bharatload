"""A new 14-day forecast every day with the system of the paper (ridge, LightGBM and FM with equal weights, level L2).

The study ends on 24 December 2026. This script goes on from there, so that the system can be judged on days that nobody knew when it was built.

python daily.py update      new daily reports (open project Grid-Sentinel) and weather (Open-Meteo) since the end of the study
python daily.py forecast    forecast from the last known day -> data/ops_v1_daily/forecast_<last known day>.csv
python daily.py score       all daily forecasts against the values published since -> data/ops_v1_daily/scores.csv and summary.csv
python daily.py             all three, one after the other

GS_DIR may name a local copy of the folder Dataset of Grid-Sentinel; FM_MODELS a folder with the weights of the foundation models (otherwise they are
loaded from Hugging Face). The files of the study in data/ops_v1 are only read. A day that was added once is not changed later. If the weather
service does not answer, the reports and scores are kept and the forecast is left out; the next run makes it if no newer report has come. The column
made tells when a forecast was made. Settings, repair rules and models are those of the study; the only differences: ridge and the stage-1 effects are fitted on the day itself and not up to 27 days before it.
"""
import datetime as dt
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

import core

STUDY = core.DATA
END = pd.Timestamp(os.environ.get("OPS_END", "2026-12-24"))                  # last day of the study; an earlier day for tests
OUT = Path(os.environ.get("OPS_DAILY", core.ROOT / "data/ops_v1_daily"))
RAW = "https://raw.githubusercontent.com/HalcyonVector/Grid-Sentinel/main/Dataset/"
UNIT = {"energy": "GWh", "peak": "MW"}
MODELS = {"chronos2": ("amazon/chronos-2", "chronos-2"), "timesfm3": ("google/timesfm-3.0-pytorch", "timesfm-3.0-pytorch"), "chronos3s": ("amazon/chronos-3-small", "chronos-3-small")}


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).replace(microsecond=0)


def read(name, **kw):
    f = OUT / name
    return pd.read_csv(f, **kw) if f.exists() else None


# ---------------------------------------------------------------- demand
def panel(target, what="input"):
    """Study and new days together. what: input (for the models) or scored (True where the value counts)."""
    name = f"{target}_input_{UNIT[target]}.csv" if what == "input" else f"{target}_scored.csv"
    old = pd.read_csv(STUDY / name, index_col=0, parse_dates=True).loc[:END]
    new = read(f"new_{target}_{what}.csv", index_col=0, parse_dates=True)
    return old if new is None else pd.concat([old, new[old.columns]])


def reports():
    """Adds the days that have been published since the last call, with the repair rules of the study that need no second compilation."""
    import build_panel as B
    folder = os.environ.get("GS_DIR", RAW).rstrip("/") + "/"
    s3 = pd.read_csv(folder + "study3_states.csv", parse_dates=["date"], usecols=["date", "region", "state", "max_demand_met_mw", "energy_met_mu"])
    tot = pd.read_csv(folder + "study1_daily.csv", parse_dates=["date"])
    err = pd.read_csv(folder + "gridindia_forecast_error_daily.csv", parse_dates=["date"])
    err[err.date > END - pd.Timedelta(days=60)].to_csv(OUT / "operator_errors.csv", index=False)
    E0, P0 = panel("energy"), panel("peak")
    known, last = E0.index[-1], s3.date.max()
    if last <= known:
        print("no new report; last known day", known.date()); return
    a = known - pd.Timedelta(days=60)
    s3, idx = s3[s3.date >= a], pd.date_range(a, last)
    tot = tot[tot.date >= a].drop_duplicates("date", keep="last").set_index("date").reindex(idx)
    e, p = [s3.pivot(index="date", columns="state", values=c).reindex(idx) for c in ("energy_met_mu", "max_demand_met_mw")]
    e.loc[:known, core.ALL34], p.loc[:known, core.ALL34] = E0.loc[a:, core.ALL34], P0.loc[a:, core.ALL34]
    none = pd.DataFrame(index=idx)
    B.load = lambda: (s3, tot, e, p, none, none)
    B.arbiter = lambda path, i: pd.DataFrame(np.nan, i, core.ALL34)
    E, P, Ein, Pin, oke, okp, L = B.build(None)
    new = idx[idx > known]
    for name, x in (("new_energy_input.csv", Ein.round(3)), ("new_energy_scored.csv", oke.astype(int)), ("new_peak_input.csv", Pin.round(1)), ("new_peak_scored.csv", okp.astype(int))):
        old = read(name, index_col=0, parse_dates=True)
        x = x.loc[new]
        (x if old is None else pd.concat([old, x])).rename_axis("date").to_csv(OUT / name)
    L = L[pd.to_datetime(L.date) > known]
    print("new days:", ", ".join(str(d.date()) for d in new), "| repaired values:", len(L))
    if len(L):
        old = read("repairs.csv")
        (L if old is None else pd.concat([old, L])).to_csv(OUT / "repairs.csv", index=False)


# ---------------------------------------------------------------- weather
class NoWeather(Exception):
    """No answer from the weather service: no forecast is made then, but the reports and the scores are kept."""


def points():
    import weather_build as WB
    return WB.read_archive(WB.SRC / "weather_archive.zip")


def ask(host, path, pts, **q):
    """One request for up to 14 places; returns one answer per place."""
    import requests
    q |= dict(latitude=",".join(f"{x:.2f}" for x in pts.lat), longitude=",".join(f"{x:.2f}" for x in pts.lon), timezone="Asia/Kolkata")
    for k in range(6):
        try:
            r = requests.get(f"https://{host}.open-meteo.com/v1/{path}", params=q, timeout=180)
            if r.status_code == 200:
                j = r.json()
                return j if isinstance(j, list) else [j]
            print("  ", r.status_code, r.text[:200], flush=True)
            if r.status_code == 429 and "aily" in r.text:                                    # the free service counts requests per day: asking again today does not help
                raise NoWeather("the weather service has reached its daily limit")
        except requests.exceptions.RequestException as x:
            print("  ", type(x).__name__, flush=True)
        time.sleep(15 * (k + 1))
    raise NoWeather("the weather service did not answer")


def daily_mean(j, name):
    """Mean of the 24 hourly values of the Indian calendar day; blank if an hour is missing."""
    h = pd.Series(j["hourly"][name], index=pd.DatetimeIndex(j["hourly"]["time"]), dtype=float)
    g = h.groupby(h.index.normalize())
    return g.mean().where(g.count() == 24)


def weather():
    """Measured temperature (the last ten days are loaded again, since they can still change), archived forecasts and the forecast of today."""
    pts = points()[0]
    T = panel("energy").index[-1]
    obs, lead = read("weather_measured.csv", parse_dates=["date"]), read("weather_forecasts.csv", parse_dates=["date"])
    a = T - pd.Timedelta(days=9)
    if obs is not None:
        a = min(a, obs.date.max() + pd.Timedelta(days=1))                                    # days without an answer are loaded later
    a = max(END + pd.Timedelta(days=1), a if obs is not None else END + pd.Timedelta(days=1))
    if T > END:
        O, G = [], []
        for i in range(0, len(pts), 14):
            p = pts.iloc[i:i + 14]
            q = dict(start_date=str(a.date()), end_date=str(T.date()))
            for x, j in zip(p.id, ask("archive-api", "archive", p, daily="temperature_2m_mean", **q)):
                O.append(pd.DataFrame(dict(id=x, date=pd.to_datetime(j["daily"]["time"]), mean=j["daily"]["temperature_2m_mean"])))
            names = {k: f"temperature_2m_previous_day{k}" for k in range(1, 8)}
            for x, j in zip(p.id, ask("previous-runs-api", "forecast", p, hourly=",".join(names.values()), models="gfs_seamless", **q)):
                G.append(pd.DataFrame({f"mean_lead{k}": daily_mean(j, n) for k, n in names.items()}).rename_axis("date").reset_index().assign(id=x))
            time.sleep(1)
        new = lambda old, x: (pd.concat(x) if old is None else pd.concat([old, *x])).drop_duplicates(["id", "date"], keep="last").sort_values(["id", "date"])
        obs, lead = new(obs, O), new(lead, G)
        obs.to_csv(OUT / "weather_measured.csv", index=False, float_format="%.2f")
        lead[["id", "date", *[f"mean_lead{k}" for k in range(1, 8)]]].to_csv(OUT / "weather_forecasts.csv", index=False, float_format="%.3f")
    f = OUT / f"weather_today_{T.date()}.csv"
    if not f.exists():
        C, late = [], (pd.Timestamp(now().date()) - T).days - 1                     # more than 0 if a report came late: the forecast must begin on day T + 1
        for i in range(0, len(pts), 14):
            p = pts.iloc[i:i + 14]
            C += [pd.DataFrame(dict(id=x, date=(m := daily_mean(j, "temperature_2m")).index, mean=m.values)) for x, j in zip(p.id, ask("api", "forecast", p, hourly="temperature_2m", models="gfs_seamless", forecast_days=16, past_days=max(late, 0)))]
        pd.concat(C).to_csv(f, index=False, float_format="%.3f")
    print("weather up to", T.date(), "| forecast of", now().isoformat(sep=" "))


# ---------------------------------------------------------------- forecast
def work_folder(d):
    """Study and new days in the layout of data/ops_v1; the study's own folder is not touched."""
    import shutil
    import weather_build as WB
    d = Path(d); (d / "pred").mkdir()
    for n in ("festival_typed.csv", "festival_pooled.csv"):
        shutil.copy(STUDY / n, d / n)
    for t in UNIT:
        panel(t).rename_axis("date").to_csv(d / f"{t}_input_{UNIT[t]}.csv")
        panel(t, "scored").rename_axis("date").to_csv(d / f"{t}_scored.csv")
    T = panel("energy").index[-1]
    pts, g, o, e, c = points()
    obs, lead, today = read("weather_measured.csv", parse_dates=["date"]), read("weather_forecasts.csv", parse_dates=["date"]), read(f"weather_today_{T.date()}.csv", parse_dates=["date"])
    o, g = o[o.date <= END], g[g.date <= END]
    if obs is not None:
        o, g = pd.concat([o, obs]), pd.concat([g, lead])
    WB.read_archive = lambda path: (pts, g, o, e, today.assign(model="gfs_seamless"))
    WB.save(None, d / "weather_mean.npz", last=str(T.date()))
    return T


def fm_medians(C, org):
    """Medians of the three foundation models for one origin, with the effects of temperature and festivals (level L2)."""
    import fm as Z
    import make_fm_inputs as M
    from fm_effects import target_effects
    X = M.adjusted(C, org, "L2")[0, :M.CTX]
    H = [X[:, j] for j in range(X.shape[1])]
    fx = target_effects(C, org, "L2", modes=["forecast"])["forecast"]
    out = {}
    for m, (repo, folder) in MODELS.items():
        root = Path(os.environ.get("FM_MODELS", "/none")) / folder
        if not root.exists():
            from huggingface_hub import snapshot_download
            root = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors"])
        model = {"chronos2": lambda: Z.Chronos2(str(root)), "chronos3s": lambda: Z.Chronos3(str(root), "chronos3s"), "timesfm3": lambda: Z.TimesFM3(str(root), batch=40)}[m]()
        out[m] = model(H, batch=40)[None, :, :, 4] + fx
        del model
    return out


def history(target):
    """Log errors of the combination that are known by now: back-test of the study and all daily forecasts. [day of the origin, series, horizon]"""
    z = np.load(core.ROOT / f"results/ops_v1/forecasts/{target}_combination_L2.npz")
    P = z["ref"][:, :, None].astype(float) + z["step"] * 1e-4
    idx = pd.DatetimeIndex(z["origin"].astype("datetime64[D]"))
    P, idx = P[idx <= END], idx[idx <= END]
    names = list(z["series"])
    extra = {}
    for f in sorted(OUT.glob("forecast_*.csv")):
        d = pd.read_csv(f, parse_dates=["origin"])
        d = d[d.quantity == target]
        extra[d.origin.iloc[0]] = np.log(d.pivot(index="area", columns="horizon", values="forecast").loc[names].to_numpy())
    new = pd.date_range(idx[-1] + pd.Timedelta(days=1), max([idx[-1], *extra]))
    P = np.concatenate([P, np.stack([extra.get(t, np.full(P.shape[1:], np.nan)) for t in new])]) if len(new) else P
    idx = idx.append(new)
    Y = panel(target)[names].where(panel(target, "scored")[names].astype(bool)).reindex(pd.date_range(idx[0], idx[-1] + pd.Timedelta(days=core.H)))
    A = np.stack([np.log(Y.shift(-h).loc[idx].to_numpy()) for h in range(1, core.H + 1)], -1)
    return idx, A - P


def forecast():
    import run_local as R
    from threadpoolctl import threadpool_limits
    t0 = time.time()
    with tempfile.TemporaryDirectory() as d:
        T = work_folder(d)
        if (OUT / f"forecast_{T.date()}.csv").exists() and "AGAIN" not in os.environ:
            print("the forecast from", T.date(), "exists already"); return
        core.DATA = Path(d)
        R.OUT = Path(d) / "pred"
        import context
        rows = []
        for target in UNIT:
            C = context.Context(target)
            org = np.array([C.n - 1])
            assert C.idx[org[0]] == T
            R.ridge(C, "L2", org)
            R.gbm(C, "L2", org)
            load = lambda m: np.load(R.OUT / f"{target}_{m}_L2.npz")["P"][0].astype(float)
            with threadpool_limits(int(os.environ.get("THREADS", 2))):
                f = fm_medians(C, org)
            P = (load("ridge") + load("gbm") + np.mean([v[0] for v in f.values()], axis=0)) / 3
            idx, e = history(target)
            for j, s in enumerate(C.names):
                for h in range(1, core.H + 1):
                    past = e[(idx >= T - pd.Timedelta(days=h + 364)) & (idx <= T - pd.Timedelta(days=h)), j, h - 1]              # the last 365 errors whose outcome is known on day T
                    q = np.exp(P[j, h - 1] + np.nanquantile(past, [.1, .5, .9]))
                    rows.append(dict(origin=T.date(), target_date=(T + pd.Timedelta(days=h)).date(), horizon=h, quantity=target, unit=UNIT[target], area=s, forecast=round(float(np.exp(P[j, h - 1])), 2),
                                     low10=round(float(q[0]), 2), median=round(float(q[1]), 2), high90=round(float(q[2]), 2)))
    x = pd.DataFrame(rows).assign(made=now().isoformat(sep=" "))
    x.to_csv(OUT / f"forecast_{T.date()}.csv", index=False)
    i = x[(x.area == "India") & (x.horizon <= 3)]
    print(i[["target_date", "quantity", "forecast", "low10", "high90"]].to_string(index=False)); print("minutes", round((time.time() - t0) / 60, 1))


# ---------------------------------------------------------------- score
def score():
    y = {t: panel(t).where(panel(t, "scored").astype(bool)) for t in UNIT}
    first = pd.read_csv(STUDY / "live/live_forecast_2026-12-24.csv")
    d = pd.concat([first.assign(made="2026-12-26 02:14:00+05:30")] + [pd.read_csv(f) for f in sorted(OUT.glob("forecast_*.csv")) if f.name != "forecast_2026-12-24.csv"])
    d["actual"] = [y[q][a].get(pd.Timestamp(t), np.nan) for q, a, t in zip(d.quantity, d.area, d.target_date)]
    d = d[d.actual.notna()].copy()
    if not len(d):
        print("no value to compare yet"); return
    d["error_pct"] = 100 * (d.forecast / d.actual - 1)
    d["inside"] = (d.actual >= d.low10) & (d.actual <= d.high90)
    d.round(3).to_csv(OUT / "scores.csv", index=False)
    g = read("operator_errors.csv", parse_dates=["date"])
    op = g.drop_duplicates("date", keep="last").set_index("date").da_energy_err_pct.abs() if g is not None else pd.Series(dtype=float)
    rows = []
    for (q, h), x in d.groupby(["quantity", "horizon"]):
        i, a = x[x.area == "India"], x[x.area.isin(core.ALL34)]
        r = dict(quantity=q, horizon=h, days=len(i), india_mape=i.error_pct.abs().mean(), india_inside=100 * i.inside.mean(), areas_mape=a.groupby("area").error_pct.apply(lambda v: v.abs().mean()).mean(), areas_inside=100 * a.inside.mean())
        if q == "energy" and h == 2:
            o = op.reindex(pd.to_datetime(i.target_date)).to_numpy(); ok = np.isfinite(o)
            r |= dict(operator_days=int(ok.sum()), operator=o[ok].mean() if ok.any() else np.nan, ours_same_days=i.error_pct.abs().to_numpy()[ok].mean() if ok.any() else np.nan)
        rows.append(r)
    s = pd.DataFrame(rows).round(2)
    s.to_csv(OUT / "summary.csv", index=False)
    print(s.to_string(index=False))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    missing = None
    for step in sys.argv[1:] or ("update", "forecast", "score"):
        try:
            if step == "update":
                reports(); weather()
            elif step == "forecast" and missing:
                print("no forecast:", missing)
            else:
                {"forecast": forecast, "score": score}[step]()
        except NoWeather as x:
            missing = x
            print(f"::warning::{x}; no forecast in this run")                                # shown as a warning by GitHub

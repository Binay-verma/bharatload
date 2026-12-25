"""Weather inputs for the 34 areas: observed daily values and forecasts exactly as old as they would be in real use.

In   source/weather_archive.zip      Open-Meteo Previous Runs (GFS), 56 points, 1..7 days before; observed for extra points
     source/gs_weather_daily.csv.gz  Open-Meteo observed (ERA5-based) at the load centre of 23 states
Out  weather_v1.npz                  obs[date, area], fc[h-1, date, area] for h = 1..14 (degC), and the raw forecasts

Forecast value for day T at horizon h comes from model runs of day T - h or earlier, so it existed at the end of the
origin day t = T - h. Each one is corrected with the errors seen up to t (never later). After day 7 no archived
forecast exists: the anomaly of the 7-day forecast is faded towards the normal temperature of the season.
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import core

SRC = core.DATA / "source"
LEADS = range(1, 8)


def read_archive(path):
    z = zipfile.ZipFile(path)
    rd = lambda n: pd.read_csv(io.BytesIO(z.read(n)))
    pts = rd("points.csv")
    g, o = rd("gfs_previous_days.csv"), rd("observed_daily.csv")
    e, c = rd("ecmwf_previous_days.csv"), rd("current_forecast.csv")
    for d in (g, o, e, c):
        if len(d):
            d["date"] = pd.to_datetime(d["date"])
    return pts, g, o, e, c


def seasonal_normal(obs, start_days=365):
    """Causal normal temperature: three yearly harmonics fitted to all days up to each month start."""
    idx = obs.index
    ang = 2 * np.pi * idx.dayofyear.to_numpy() / 365.25
    X = np.column_stack([np.ones(len(idx))] + [f(k * ang) for k in (1, 2, 3) for f in (np.sin, np.cos)])
    out = np.full(obs.shape, np.nan)
    Y = obs.to_numpy()
    starts = [i for i in range(len(idx)) if i >= start_days and (idx[i].day == 1 or i == start_days)]
    for a, b in zip(starts, starts[1:] + [len(idx) + 40]):
        XtX = X[:a].T @ X[:a] + 1e-3 * np.eye(X.shape[1])
        B = np.linalg.solve(XtX, X[:a].T @ Y[:a])
        e = min(b + 20, len(idx))          # value for a target day is taken from the fit of the origin's month or earlier
        out[a:e] = np.where(np.isfinite(out[a:e]), out[a:e], X[a:e] @ B)
    out[:start_days] = X[:start_days] @ np.linalg.solve(X[:start_days].T @ X[:start_days] + 1e-3 * np.eye(7), X[:start_days].T @ Y[:start_days])
    return pd.DataFrame(out, index=idx, columns=obs.columns)


def correct(fc, obs, normal, h, half_life=180.0, k=None):
    """Forecast of the target day's anomaly from three things known on the origin day t = T - h:
    the archived forecast anomaly for T, the observed anomaly of day t, and the error of the h-day-old forecast for day t.

    Ridge regression per area, refitted every day on target days d <= t with recent days weighted more. The prior is
    "believe the forecast" (slope 1 for one day, less for longer horizons); k is its weight in days.
    fc: date x area, value for day d issued h days before. Returns corrected values, date x area.
    """
    k = (20.0 if h <= 7 else 60.0) if k is None else k
    F, O, N = fc.to_numpy(), obs.to_numpy(), normal.to_numpy()
    n, m = F.shape
    x, y = F - N, O - N
    last, err = np.full_like(y, np.nan), np.full_like(y, np.nan)
    last[h:] = y[:-h]
    err[h:] = (y - x)[:-h]
    X = np.stack([np.ones_like(x), x, last, err], axis=-1)
    prior = np.array([0.0, max(0.3, 1.0 - 0.08 * (h - 1)), 0.0, 0.0])
    K = k * np.diag([0.2, 6.0, 4.0, 4.0])       # rough variance of each predictor (degC squared)
    lam = 0.5 ** (1 / half_life)
    A, B = np.zeros((m, 4, 4)), np.zeros((m, 4))
    out = np.full_like(F, np.nan, dtype=float)
    for T in range(n):
        d = T - h                               # origin of target day T: outcomes up to day d are known
        if d >= 0:
            ok = np.isfinite(X[d]).all(-1) & np.isfinite(y[d])
            xd, yd = np.where(ok[:, None], X[d], 0.0), np.where(ok, y[d], 0.0)
            A = lam * A + xd[:, :, None] * xd[:, None, :]
            B = lam * B + xd * yd[:, None]
        beta = np.linalg.solve(A + K, (B + K @ prior)[..., None])[..., 0]
        out[T] = N[T] + (X[T] * beta).sum(-1)
    return pd.DataFrame(out, index=fc.index, columns=fc.columns)


def fill(v, obs, normal, h):
    """Days without an archived forecast: seasonal normal plus a fading part of the origin day's anomaly."""
    alt = normal + (obs - normal).shift(h) * 0.6 ** h
    return v.fillna(alt).fillna(normal)


def area_means(long, pts, value, index):
    """Mean of an area's points; an area needs all its points on that day, else the points that are there."""
    w = long.pivot(index="date", columns="id", values=value).reindex(index)
    out = {}
    for a in core.ALL34:
        ids = [i for i in pts[pts.area == a].id if i in w]
        out[a] = w[ids].mean(axis=1)
    return pd.DataFrame(out)


def build(archive=SRC / "weather_archive.zip", stat="mean", last="2026-12-24", extra_points=True, model="gfs"):
    """model: gfs (used by the study), ecmwf or both (mean of the two). ECMWF forecasts exist for one point in 23 states from
    5 February 2024 on; other areas and earlier days keep the GFS values."""
    pts, g, o, e, c = read_archive(archive)
    if not extra_points:
        pts = pts[pts.tier < 3]
    idx = pd.date_range("2018-12-01", pd.Timestamp(last) + pd.Timedelta(days=16))
    gs = pd.read_csv(SRC / "gs_weather_daily.csv.gz", parse_dates=["date"])
    col = {"mean": "tmean_c", "max": "tmax_c", "min": "tmin_c"}[stat]
    first = pts[pts.tier == 1].set_index("area").id
    a1 = gs.assign(id=gs.state.map(first), v=gs[col])[["id", "date", "v"]]
    a2 = o.rename(columns={stat: "v"})[["id", "date", "v"]]
    obs = area_means(pd.concat([a1, a2], ignore_index=True).drop_duplicates(["id", "date"]), pts, "v", idx)
    normal = seasonal_normal(obs.loc[:last]).reindex(idx)
    # seasonal normal for the days after the last observation, from the last fit
    miss = normal.index[normal.isna().any(axis=1)]
    for d in miss:
        normal.loc[d] = normal.loc[d - pd.Timedelta(days=364)]
    raw, fc = [], []
    # the GFS run that was out when the archive was made (the day after `last`) serves the live forecast from origin `last`
    now = area_means(c[c.model == "gfs_seamless"].rename(columns={stat: "v"})[["id", "date", "v"]], pts, "v", idx)
    for h in LEADS:
        r = area_means(g.rename(columns={f"{stat}_lead{h}": "v"})[["id", "date", "v"]], pts, "v", idx)
        T = pd.Timestamp(last) + pd.Timedelta(days=h)
        if r.loc[T].isna().all():
            r.loc[T] = now.loc[T]
        if model != "gfs":
            x = area_means(e.rename(columns={f"{stat}_lead{h}": "v"})[["id", "date", "v"]], pts[pts.id.isin(e.id)], "v", idx)
            x = x.where(x.notna(), r)
            r = x if model == "ecmwf" else (x + r) / 2
        raw.append(r)
        fc.append(fill(correct(r, obs, normal, h), obs, normal, h))
    a7 = raw[6]
    for h in range(8, core.H + 1):
        # what was known on the origin day about day t + 7, used as a predictor of day t + h
        shifted = (a7 - normal).shift(h - 7) + normal
        fc.append(fill(correct(shifted, obs, normal, h), obs, normal, h))
    return idx, obs, normal, raw, fc, pts, c


def save(archive, out, **kw):
    idx, obs, normal, raw, fc, pts, c = build(archive, **kw)
    np.savez_compressed(out, dates=idx.values.astype("datetime64[D]"), areas=np.array(core.ALL34),
                        obs=obs.to_numpy(np.float32), normal=normal.to_numpy(np.float32),
                        raw=np.stack([r.to_numpy(np.float32) for r in raw]), fc=np.stack([f.to_numpy(np.float32) for f in fc]))
    return idx, obs, normal, raw, fc


if __name__ == "__main__":
    save(SRC / "weather_archive.zip", core.DATA / "weather_mean.npz", stat="mean")
    save(SRC / "weather_archive.zip", core.DATA / "weather_max.npz", stat="max")
    print("ok", sys.version.split()[0])

"""From the day to the quarter hour: demand of India for the 96 quarter hours of the next day (horizon 2, as in the main study).

The main system gives the energy of the day; this file adds the shape of the day. Rules, period and tests: docs/ops_v1/PROTOCOL_QUARTER_HOURS.md

python quarter.py data        small copies of the hourly (2019 to April 2024) and quarter-hourly (from November 2024) demand from Grid-Sentinel
python quarter.py develop     settings, on hourly data, target days July 2021 to December 2022 (nothing later is read)
python quarter.py fm MODEL [develop]   the three foundation models read the demand series itself (processor is enough)
python quarter.py run         forecasts for all target days from 1 January 2025
python quarter.py analyse     tables s_quarter_*.csv
python quarter.py extended    the same with the daily energy of the system with all additions (exploratory)
python quarter.py regions_fm MODEL    the same method on hourly demand of the five regions and India, target days January 2023 to April 2024 (exploratory)
python quarter.py regions     table s_hourly_regions.csv
python quarter.py delhi_fm MODEL    the same method on the quarter hours of Delhi, target days May 2023 to 12 January 2026 (exploratory; DELHI_FILE names the load file)
python quarter.py delhi       table s_quarter_delhi.csv
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import context
import core

SRC = core.DATA / "source"
HOURLY, QUARTER = SRC / "gs_hourly_load.csv.gz", SRC / "gs_quarter_hours.csv.gz"
REGIONAL = SRC / "gs_hourly_regions.csv.gz"
OUT = core.RESULTS / "quarter"
WEIGHTS = Path(os.environ.get("FM_MODELS", core.ROOT / "models"))            # folder with the weights of the foundation models (from Hugging Face)
MODELS = {"chronos2": "chronos-2", "timesfm3": "timesfm-3.0-pytorch", "chronos3s": "chronos-3-small"}
TEST = (pd.Timestamp("2025-01-01"), pd.Timestamp("2026-12-24"))
DEV = (pd.Timestamp("2021-07-01"), pd.Timestamp("2022-12-31"))
REGION = {"Northern": "NR", "Western": "WR", "Southern": "SR", "Eastern": "ER", "North-Eastern": "NER"}
REG = (pd.Timestamp("2023-01-01"), pd.Timestamp("2024-04-30"))                # hourly data end in April 2024
LEAD = 2                                                     # the last known day is two days before the target day
SET = dict(half_life=730., ridge=1.0)                        # chosen by develop()


# ---------------------------------------------------------------- data
def data(folder=os.environ.get("GS_DIR", "Dataset")):
    f = Path(folder)
    h = pd.read_csv(f / "study1_hourly.csv", usecols=["datetime", "National Hourly Demand"]).rename(columns={"datetime": "time", "National Hourly Demand": "India"})
    h.to_csv(HOURLY, index=False)
    q = pd.read_csv(f / "study2_scada.csv", usecols=["date", "time", "demand_met_mw"])
    q.to_csv(QUARTER, index=False)
    r = pd.read_csv(f / "study1_hourly.csv", usecols=["datetime"] + [f"{k} Region Hourly Demand" for k in REGION]).rename(columns={"datetime": "time"} | {f"{k} Region Hourly Demand": v for k, v in REGION.items()})
    r[["time", *REGION.values()]].to_csv(REGIONAL, index=False)
    print(len(h), "hours", h.time.iloc[0], h.time.iloc[-1], "|", len(q), "quarter hours", q.date.iloc[0], q.date.iloc[-1])


def blocks(kind):
    """Day x block table in MW. Days with more than six missing blocks count as missing, single gaps are bridged."""
    if kind == "hour":
        d = pd.read_csv(HOURLY, parse_dates=["time"])
        t = pd.DataFrame(dict(day=d.time.dt.normalize(), b=d.time.dt.hour, v=d.India))
        n = 24
    else:
        d = pd.read_csv(QUARTER, parse_dates=["date"])
        hm = d.time.str.split(":", expand=True).astype(int)
        t = pd.DataFrame(dict(day=d.date, b=hm[0] * 4 + hm[1] // 15, v=d.demand_met_mw))
        n = 96
    x = t.pivot(index="day", columns="b", values="v").reindex(columns=range(n))
    x = x.reindex(pd.date_range(x.index[0], x.index[-1]))
    x = x.where(x > 0)
    few = x.isna().sum(axis=1) <= n // 16
    return x.interpolate(axis=1, limit_direction="both").where(few)


def filled(x):
    """Input of the models: a missing day takes the value of the same weekday one week before."""
    y = x.copy()
    for k in range(6):
        y = y.fillna(y.shift(7))
    return y


def shape(x):
    """Logarithm of the demand of every block relative to the mean of the day."""
    return np.log(x.div(x.mean(axis=1), axis=0))


class Days:
    """What stage 1 of the main study knows about every day, for India as a whole."""

    def __init__(self):
        self.C = context.Context("energy")
        C = self.C
        self.idx = C.long
        self.typed = C.typed
        self.pooled = C.pooled["India"][:, 0]
        self.known = C.temps("perfect")["India"]                                   # measured: day itself, day before, two days before that
        self.fc = {h: C.temps("forecast", h)["India"] for h in (1, 2)}

    def temperature(self, mode, h):
        T = self.known if mode == "perfect" else self.fc[h]
        return np.column_stack([T[:, 0], np.maximum(T[:, 0] - 24, 0), T[:, 1]])

    def features(self, mode, h):
        X = np.column_stack([self.temperature(mode, h), self.pooled, self.typed])
        return pd.DataFrame(X, index=self.idx)


# ---------------------------------------------------------------- shape of the day, regression
def differences(S, F, F7, h):
    """Rows: target days. Everything is the change against the same weekday one week before (S: day x block, F: features of the target day)."""
    s7 = S.shift(7)                                                             # reference: last known day of the same weekday
    d = S - s7                                                                   # change of one day against its reference
    new = d.shift(h)                                                             # newest known day
    week = d.rolling(7, min_periods=4).mean().shift(h)                           # mean of the last seven known days
    older = (S.shift(14) + S.shift(21) + S.shift(28)) / 3 - s7
    return s7, d, dict(new=new, week=week, back=S.shift(14) - s7, older=older), F - F7.shift(7)


def fit_shapes(S, days, first, last, h=LEAD, half_life=None, ridge=None, every=28, mode="forecast"):
    """Hourly shapes: one ridge regression per hour, refitted every 28 days on days before the origin. Returns coefficients per refit."""
    half_life, ridge = half_life or SET["half_life"], ridge or SET["ridge"]
    Fk = days.features("perfect", 1).reindex(S.index)
    s7, d, L, X = differences(S, Fk, Fk, h)
    x = X.to_numpy(float)
    lag = np.stack([L[k].to_numpy(float) for k in ("new", "week", "back", "older")], -1)       # day x hour x 4
    y = d.to_numpy(float)
    pos = {t: i for i, t in enumerate(S.index)}
    out = {}
    for u in pd.date_range(first, last, freq=f"{every}D"):
        i = pos[u] - h                                                                          # last known day at the first target day of the block
        r = np.arange(35, i + 1)
        w = .5 ** ((i - r) / half_life)
        B = np.zeros((y.shape[1], lag.shape[2] + x.shape[1]))
        for b in range(y.shape[1]):
            A = np.concatenate([lag[r, b], x[r]], 1)
            ok = np.isfinite(A).all(1) & np.isfinite(y[r, b])
            A, z, ww = A[ok], y[r, b][ok], w[ok]
            c = 4 * np.median(np.abs(z)) + 1e-9
            z = np.clip(z, -3 * c, 3 * c)
            sd = np.sqrt((ww[:, None] * A ** 2).sum(0) / ww.sum()) + 1e-9
            An = A / sd
            G = (An * ww[:, None]).T @ An / ww.sum()
            B[b] = np.linalg.solve(G + ridge * np.eye(len(G)) * 30 / max(ok.sum(), 1), (An * ww[:, None]).T @ z / ww.sum()) / sd
        out[u] = B
    return out


def predict_shapes(S, days, coef, first, last, h=LEAD, mode="forecast"):
    """Shapes of the target days in the resolution of S; coefficients per hour are bridged to quarter hours."""
    Fk, Ff = days.features("perfect", 1).reindex(S.index), days.features(mode, h).reindex(S.index)
    s7, d, L, X = differences(S, Ff, Fk, h)
    n = S.shape[1]
    at = np.arange(n) * 24 / n - (0 if n == 24 else .375)                       # an hour's value stands for its middle; quarter hours lie around it
    starts = np.array(sorted(coef))
    T = pd.date_range(first, last)
    P = pd.DataFrame(np.nan, index=T, columns=S.columns)
    for u, v in zip(starts, list(starts[1:]) + [pd.Timestamp(last) + pd.Timedelta(days=1)]):
        B = coef[u]
        Bq = np.stack([np.interp(at, np.arange(-1, 25), np.concatenate([B[-1:, k], B[:, k], B[:1, k]])) for k in range(B.shape[1])], 1)
        t = T[(T >= u) & (T < v)]
        lag = np.stack([L[k].loc[t].to_numpy(float) for k in ("new", "week", "back", "older")], -1)
        x = X.loc[t].to_numpy(float)
        P.loc[t] = s7.loc[t].to_numpy(float) + (lag * Bq[None, :, :4]).sum(-1) + x @ Bq[:, 4:].T
    return P.sub(np.log(np.exp(P).mean(axis=1)), axis=0)


# ---------------------------------------------------------------- foundation models on the series itself
def fm(model, what="test", context_steps=2048, batch=16):
    """Median forecast of the target day from the blocks up to the end of the day two days before; the day in between is forecast too and not used."""
    import torch
    import fm as Z
    torch.set_num_threads(int(os.environ.get("THREADS", 1)))
    x = filled(blocks("hour" if what == "develop" else "quarter"))
    n = x.shape[1]
    a, b = DEV if what == "develop" else TEST
    if what == "develop":
        x = x.loc[:b]
    T = pd.date_range(a, b)[:: 7 if what == "develop" else 1]                    # one day in seven is enough to choose settings (the weekday changes from month to month)
    if what == "develop":
        T = pd.DatetimeIndex([t + pd.Timedelta(days=i % 7) for i, t in enumerate(T) if t + pd.Timedelta(days=i % 7) <= b])
    Z.H = LEAD * n
    root = WEIGHTS / MODELS[model]
    m = {"chronos2": lambda: Z.Chronos2(str(root)), "chronos3s": lambda: Z.Chronos3(str(root), "chronos3s"), "timesfm3": lambda: Z.TimesFM3(str(root), batch=batch)}[model]()
    y = np.log(x.to_numpy(float).ravel())
    pos = {t: i for i, t in enumerate(x.index)}
    H = [y[max(0, (pos[t] - LEAD + 1) * n - context_steps):(pos[t] - LEAD + 1) * n] for t in T]
    t0, Q = time.time(), []
    for i in range(0, len(H), batch):
        Q.append(m(H[i:i + batch], batch=batch)[:, -n:, 4])
        if i // batch % 5 == 0:
            print(model, what, i + len(Q[-1]), "of", len(H), round(time.time() - t0), "s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"fm_{model}_{what}.npz", day=T.values.astype("datetime64[D]"), P=np.concatenate(Q).astype(np.float32))


def fm_shape(what):
    P = []
    for m in MODELS:
        z = np.load(OUT / f"fm_{m}_{what}.npz")
        P.append(pd.DataFrame(z["P"].astype(float), index=pd.DatetimeIndex(z["day"])))
    return sum(P) / len(P)


# ---------------------------------------------------------------- choice of the settings
def develop():
    x = blocks("hour").loc[:DEV[1]]
    S = shape(filled(x))
    days = Days()
    act = shape(x).loc[DEV[0]:DEV[1]]
    err = lambda P: 100 * float((np.exp(P.reindex(act.index) - act) - 1).abs().mean(axis=1).mean())
    print("same weekday of last week", round(err(S.shift(7).loc[act.index]), 3), "| last known day", round(err(S.shift(LEAD).loc[act.index]), 3))
    rows = []
    for hl in (365., 730., 1460.):
        for k in (.1, 1., 10., 30.):
            P = predict_shapes(S, days, fit_shapes(S, days, *DEV, half_life=hl, ridge=k), *DEV)
            rows.append(dict(half_life=hl, ridge=k, error=err(P)))
            print(rows[-1], flush=True)
    try:
        f = fm_shape("develop")
    except FileNotFoundError:
        return
    P = predict_shapes(S, days, fit_shapes(S, days, *DEV), *DEV)
    on = f.index[f.index.isin(act.dropna().index)]
    e = lambda Q: 100 * float((np.exp(Q.loc[on].to_numpy() - act.loc[on].to_numpy()) - 1).__abs__().mean())
    fs = f.sub(np.log(np.exp(f).mean(axis=1)), axis=0)
    print("on", len(on), "days: last week", round(e(S.shift(7)), 3), "regression", round(e(P), 3), "foundation models", round(e(fs), 3), "mean of both", round(e((P.loc[on] + fs.loc[on].to_numpy()) / 2), 3))
    for m in MODELS:
        z = np.load(OUT / f"fm_{m}_develop.npz"); g = pd.DataFrame(z["P"].astype(float), index=pd.DatetimeIndex(z["day"]))
        print("  ", m, round(e(g.sub(np.log(np.exp(g).mean(axis=1)), axis=0)), 3))


# ---------------------------------------------------------------- test period
def level(h=LEAD, l="L2"):
    """Mean demand of the target day in MW: energy forecast of the main system, times the usual ratio of mean demand to energy over the last 28 known days."""
    import combine as K
    import run_local as R
    C = context.Context("energy")
    org = R.origins(C)
    P = np.exp(K.combination("energy", l)[:, C.names.index("India"), h - 1])
    e = pd.Series(P, index=C.idx[org] + pd.Timedelta(days=h))
    m = blocks("quarter").mean(axis=1)
    k = (m * 24 / 1000 / C.Yact["India"].reindex(m.index)).rolling(28, min_periods=10).median().shift(h)
    return (e * 1000 / 24 * k.reindex(e.index)).dropna(), C.Yact["India"] * 1000 / 24 * k


def hourly_shapes():
    """Shapes per hour of all known days: hourly data to April 2024, means of four quarter hours from November 2024."""
    a = blocks("hour")
    q = blocks("quarter")
    b = q.T.groupby(np.arange(96) // 4).mean().T.where(q.notna().all(axis=1))
    x = pd.concat([a, b]).reindex(pd.date_range(a.index[0], b.index[-1]))
    y = x.copy()
    for k in range(3):                                                          # short gaps only; the months without data stay empty
        y = y.fillna(y.shift(7), limit=7)
    y.loc[a.index[-1] + pd.Timedelta(days=1):b.index[0] - pd.Timedelta(days=1)] = np.nan
    return shape(y), x.notna().all(axis=1)


def run(h=LEAD):
    """Forecasts of all methods for the target days of the test period, MW, day x 96."""
    h = int(h)
    q = blocks("quarter")
    S = shape(filled(q))
    Sh, known = hourly_shapes()
    days = Days()
    first, last = TEST
    coef = fit_shapes(Sh.where(known), days, first, last, h=h)
    reg = predict_shapes(S, days, coef, first, last, h=h)
    T = reg.index
    lev, perfect = level(h)
    lev, perfect = lev.reindex(T), perfect.reindex(T)
    f = fm_shape("test").reindex(T) if h == LEAD else None
    norm = lambda P: P.sub(np.log(np.exp(P).mean(axis=1)), axis=0)
    last_week = S.shift(7).loc[T]
    up = lambda P, L: np.exp(P).mul(L, axis=0)
    y = filled(q)
    out = {"last week": y.shift(7).loc[T], "last known day": y.shift(h).loc[T], "last week's shape": up(norm(last_week), lev), "regression": up(reg, lev)}
    if f is not None:
        f.columns = reg.columns
        both = norm((reg + norm(f)) / 2)
        out |= {"foundation models, direct": np.exp(f), "mean of both shapes": up(both, lev), "system": up(norm(f), lev), "system, energy known": up(norm(f), perfect)}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"forecasts_h{h}.npz", day=T.values.astype("datetime64[D]"), names=np.array(list(out)), P=np.stack([v.to_numpy(np.float32) for v in out.values()]))
    print({k: int(v.notna().all(axis=1).sum()) for k, v in out.items()})


def analyse():
    import analysis as A
    q = blocks("quarter")
    z = np.load(OUT / f"forecasts_h{LEAD}.npz")
    T = pd.DatetimeIndex(z["day"])
    Y = q.reindex(T)
    P = {n: pd.DataFrame(p.astype(float), index=T, columns=q.columns) for n, p in zip(z["names"], z["P"])}
    ok = Y.notna().all(axis=1)
    ape = {n: (100 * (p / Y - 1).abs()).where(ok) for n, p in P.items()}
    day = pd.DataFrame({n: a.mean(axis=1) for n, a in ape.items()}).where(ok)
    g = pd.read_csv(SRC / "gs_gridindia_forecast_error_daily.csv.gz", parse_dates=["date"])
    op = g[g.measure == "demand_met"].drop_duplicates("date", keep="last").set_index("date").da_demand_err_pct
    day["operator, published"] = op.reindex(T).where(ok)
    day.rename_axis("date").to_csv(core.RESULTS / "tables/s_quarter_daily.csv")
    rows = []
    for tag, on in (("all days", ok), ("days with a published error", day["operator, published"].notna())):
        for n in day.columns:
            d = day[n][on].dropna()
            if len(d):
                r = dict(days=tag, method=n, n=len(d), mean=d.mean(), median=d.median(), above_3=100 * (d > 3).mean())
                if n in P:
                    p, y = P[n].loc[d.index], Y.loc[d.index]
                    r |= dict(rmse=float(np.sqrt(((p - y) ** 2).to_numpy().mean())), peak_error=float((100 * (p.max(axis=1) / y.max(axis=1) - 1).abs()).mean()),
                              peak_time=float((((p.idxmax(axis=1) - y.idxmax(axis=1)).abs() <= 4)).mean() * 100), low_error=float((100 * (p.min(axis=1) / y.min(axis=1) - 1).abs()).mean()))
                rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(core.RESULTS / "tables/s_quarter_methods.csv", index=False)
    print(t.round(3).to_string())
    # the three comparisons that were fixed before scoring
    rows = []
    for no, a, b in (("Q1", "system", "last week"), ("Q2", "system", "last week's shape"), ("Q3", "system", "operator, published")):
        d = (day[a] - day[b]).to_numpy(float)
        r = A.test_series(d)
        x, y = day[a].to_numpy(float), day[b].to_numpy(float)
        on = np.isfinite(d); x, y = x[on], y[on]; n = on.sum(); rng = np.random.default_rng(0)
        ix = (rng.integers(0, n - 27, (5000, int(np.ceil(n / 28))))[:, :, None] + np.arange(28)).reshape(5000, -1)[:, :n]
        lo, hi = np.percentile(x[ix].sum(1) / y[ix].sum(1) - 1, [2.5, 97.5]) * 100
        rows.append(dict(no=no, first=a, second=b, days=int(n), mean_first=x.mean(), mean_second=y.mean(), change=100 * (x.mean() / y.mean() - 1), low=lo, high=hi, t=r["t"], p=r["p"], closer=100 * (x < y).mean()))
    d = pd.DataFrame(rows); d["p_holm"] = A.holm(d.p); d["confirmed"] = d.p_holm < .05
    d.to_csv(core.RESULTS / "tables/s_quarter_tests.csv", index=False)
    print(d.round(4).to_string())
    # by time of day and by season
    pd.DataFrame({n: a.mean() for n, a in ape.items()}).rename_axis("block").to_csv(core.RESULTS / "tables/s_quarter_by_block.csv")
    from secondary import SEASON
    s = day.groupby(day.index.month.map(SEASON)).mean()
    s.assign(days=ok.groupby(ok.index.month.map(SEASON)).sum()).rename_axis("season").to_csv(core.RESULTS / "tables/s_quarter_by_season.csv")
    print(s.round(2).to_string())
    # ranges from the errors of the last 60 known days, divided by nothing: every block has its own deciles, smoothed over neighbouring blocks
    e = np.log(Y / P["system"]).where(ok)
    lo, hi = [e.rolling(60, min_periods=30).quantile(v).shift(LEAD).T.rolling(5, center=True, min_periods=1).mean().T for v in (.1, .9)]
    inside = ((e >= lo) & (e <= hi)).where(e.notna() & lo.notna())
    c = dict(days=int(inside.notna().all(axis=1).sum()), coverage=100 * float(np.nanmean(inside.to_numpy(float))), width=100 * float(np.nanmean((np.exp(hi) - np.exp(lo)).to_numpy())))
    pd.DataFrame([c]).to_csv(core.RESULTS / "tables/s_quarter_ranges.csv", index=False)
    np.savez_compressed(OUT / "ranges_h2.npz", day=z["day"], low=(P["system"] * np.exp(lo)).to_numpy(np.float32), high=(P["system"] * np.exp(hi)).to_numpy(np.float32))
    print(c)


def extended():
    """The same shape with the daily energy of the system with all additions (exploratory): table s_quarter_extended."""
    import analysis as A
    import explore as X
    import run_local as R
    C = context.Context("energy")
    P = X.systems()
    j = C.names.index("India")
    ratio = pd.Series(np.exp(P[X.STEPS[3]][:, j, LEAD - 1] - P[X.STEPS[0]][:, j, LEAD - 1]), index=C.idx[R.origins(C)] + pd.Timedelta(days=LEAD))
    z = np.load(OUT / f"forecasts_h{LEAD}.npz")
    T = pd.DatetimeIndex(z["day"])
    Y = blocks("quarter").reindex(T)
    f = pd.DataFrame(z["P"][list(z["names"]).index("system")].astype(float), index=T, columns=Y.columns).mul(ratio.reindex(T), axis=0)
    e = (100 * (f / Y - 1).abs()).mean(axis=1).where(Y.notna().all(axis=1))
    d = pd.read_csv(core.RESULTS / "tables/s_quarter_daily.csv", index_col=0, parse_dates=True)
    d["extended"] = e.reindex(d.index)
    rows = []
    for tag, on in (("all days", d.system.notna()), ("days with a published error", d["operator, published"].notna())):
        x = d[on & d.extended.notna()]
        r = A.test_series((x.extended - x.system).to_numpy(float))
        rows.append(dict(days=tag, n=len(x), system=x.system.mean(), extended=x.extended.mean(), operator=x["operator, published"].mean(), change=100 * (x.extended.mean() / x.system.mean() - 1), p=r["p"]))
    t = pd.DataFrame(rows)
    t.to_csv(core.RESULTS / "tables/s_quarter_extended.csv", index=False)
    print(t.round(4).to_string())


# ---------------------------------------------------------------- hourly demand of the regions (exploratory)
def regional():
    """Series -> day x 24 table in MW, five regions and India."""
    d = pd.read_csv(REGIONAL, parse_dates=["time"]).merge(pd.read_csv(HOURLY, parse_dates=["time"]), on="time")
    out = {}
    for s in [*REGION.values(), "India"]:
        x = d.assign(day=d.time.dt.normalize(), b=d.time.dt.hour).pivot(index="day", columns="b", values=s)
        x = x.where(x > 0)
        out[s] = x.interpolate(axis=1, limit_direction="both").where(x.isna().sum(axis=1) <= 1)
    return out


def regions_fm(model, context_steps=2048, batch=16):
    """Like fm(), on hourly values: the last 2,048 hours up to the end of the day two days before the target day."""
    import torch
    import fm as Z
    torch.set_num_threads(int(os.environ.get("THREADS", 1)))
    Z.H = LEAD * 24
    root = WEIGHTS / MODELS[model]
    m = {"chronos2": lambda: Z.Chronos2(str(root)), "chronos3s": lambda: Z.Chronos3(str(root), "chronos3s"), "timesfm3": lambda: Z.TimesFM3(str(root), batch=batch)}[model]()
    T = pd.date_range(*REG)
    t0, out = time.time(), {}
    for s, x in regional().items():
        x = filled(x); y = np.log(x.to_numpy(float).ravel()); pos = {t: i for i, t in enumerate(x.index)}
        H = [y[max(0, (pos[t] - LEAD + 1) * 24 - context_steps):(pos[t] - LEAD + 1) * 24] for t in T]
        out[s] = np.concatenate([m(H[i:i + batch], batch=batch)[:, -24:, 4] for i in range(0, len(H), batch)]).astype(np.float32)
        print(model, s, round(time.time() - t0), "s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"hourly_regions_{model}.npz", day=T.values.astype("datetime64[D]"), **out)


def regions():
    import analysis as A
    import combine as K
    import run_local as R
    C = context.Context("energy")
    org = R.origins(C)
    T = pd.date_range(*REG)
    F = [np.load(OUT / f"hourly_regions_{m}.npz") for m in MODELS]
    P = np.exp(K.combination("energy", "L2")[:, :, LEAD - 1])
    norm = lambda p: p.sub(np.log(np.exp(p).mean(axis=1)), axis=0)
    rows = []
    for s, x in regional().items():
        y, act = filled(x), x.reindex(T)
        ok = act.notna().all(axis=1)
        e = pd.Series(P[:, C.names.index(s)], index=C.idx[org] + pd.Timedelta(days=LEAD))
        k = (x.mean(axis=1) * 24 / 1000 / C.Yact[s].reindex(x.index)).rolling(28, min_periods=10).median().shift(LEAD)
        lev, true = (e * 1000 / 24 * k.reindex(e.index)).reindex(T), (C.Yact[s].reindex(T) * 1000 / 24 * k.reindex(T))
        f = pd.DataFrame(sum(z[s].astype(float) for z in F) / len(F), index=T, columns=x.columns)
        up = lambda p, l: np.exp(norm(p)).mul(l, axis=0)
        Q = {"last week": y.shift(7).loc[T], "last week's shape": up(shape(y).shift(7).loc[T], lev), "foundation models, direct": np.exp(f), "system": up(f, lev), "system, energy known": up(f, true)}
        day = pd.DataFrame({n: (100 * (q / act - 1).abs()).mean(axis=1).where(ok) for n, q in Q.items()}).dropna()
        d = (day["system"] - day["last week's shape"]).to_numpy(float)
        r = A.test_series(d)
        energy = (100 * (lev / true - 1).abs()).reindex(day.index).mean()                       # error of the mean demand of the day, the same days
        rows.append(dict(series=s, days=len(day), **day.mean().to_dict(), daily_energy=energy, times=day["system"].mean() / energy, change=100 * (day["system"].mean() / day["last week's shape"].mean() - 1), p=r["p"], ratio=float((x.mean(axis=1) * 24 / 1000 / C.Yact[s].reindex(x.index)).loc[T[0]:].median())))
    t = pd.DataFrame(rows)
    t.to_csv(core.RESULTS / "tables/s_hourly_regions.csv", index=False)
    print(t.round(3).to_string())


# ---------------------------------------------------------------- quarter hours of one state: Delhi (exploratory)
DEL = (pd.Timestamp("2023-05-01"), pd.Timestamp("2026-01-12"))               # the load file begins on 1 April 2023; the models need about 21 days of history


def delhi_blocks():
    """Day x 96 table in MW from the 5-minute load of the state centre of Delhi (columns timestamp, load_MW). The file is not part of this repository: see SOURCES.json."""
    d = pd.read_csv(os.environ["DELHI_FILE"])
    time_ = pd.to_datetime(d.timestamp, format="%d-%m-%Y %H:%M")
    v = pd.to_numeric(d.load_MW, errors="coerce")
    s = pd.Series(v.where(v > 0).to_numpy(), index=time_)
    s = s[~s.index.duplicated()]
    g = s.resample("15min")
    q = g.mean().where(g.count() >= 1)                                          # one value of three is enough for a quarter hour
    x = pd.DataFrame(dict(day=q.index.normalize(), b=q.index.hour * 4 + q.index.minute // 15, v=q.to_numpy())).pivot(index="day", columns="b", values="v").reindex(columns=range(96))
    x = x.reindex(pd.date_range(x.index[0], x.index[-1]))
    m = x.stack().rolling(9, center=True, min_periods=3).median().unstack()     # a jump of more than 30 % for less than an hour is an error of the display
    x = x.where((x / m - 1).abs() < .3)
    few = x.isna().sum(axis=1) <= 6
    return x.interpolate(axis=1, limit_direction="both").where(few)


def delhi_fm(model, context_steps=2048, batch=16):
    import torch
    import fm as Z
    torch.set_num_threads(int(os.environ.get("THREADS", 1)))
    Z.H = LEAD * 96
    root = WEIGHTS / MODELS[model]
    m = {"chronos2": lambda: Z.Chronos2(str(root)), "chronos3s": lambda: Z.Chronos3(str(root), "chronos3s"), "timesfm3": lambda: Z.TimesFM3(str(root), batch=batch)}[model]()
    x = filled(delhi_blocks()).ffill()
    T = pd.date_range(*DEL)
    y = np.log(x.to_numpy(float).ravel()); pos = {t: i for i, t in enumerate(x.index)}
    H = [y[max(0, (pos[t] - LEAD + 1) * 96 - context_steps):(pos[t] - LEAD + 1) * 96] for t in T]
    t0, Q = time.time(), []
    for i in range(0, len(H), batch):
        Q.append(m(H[i:i + batch], batch=batch)[:, -96:, 4])
        if i // batch % 10 == 0:
            print(model, "Delhi", i + len(Q[-1]), "of", len(H), round(time.time() - t0), "s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"delhi_{model}.npz", day=T.values.astype("datetime64[D]"), P=np.concatenate(Q).astype(np.float32))


def delhi():
    import analysis as A
    import combine as K
    import run_local as R
    C = context.Context("energy")
    T = pd.date_range(*DEL)
    x = delhi_blocks()
    y, act = filled(x), x.reindex(T)
    ok = act.notna().all(axis=1)
    j = C.names.index("Delhi")
    e = pd.Series(np.exp(K.combination("energy", "L2")[:, j, LEAD - 1]), index=C.idx[R.origins(C)] + pd.Timedelta(days=LEAD))
    k = (x.mean(axis=1) * 24 / 1000 / C.Yact["Delhi"].reindex(x.index)).rolling(28, min_periods=10).median().shift(LEAD)
    lev, true = (e * 1000 / 24 * k.reindex(e.index)).reindex(T), (C.Yact["Delhi"].reindex(T) * 1000 / 24 * k.reindex(T))
    f = pd.DataFrame(sum(np.load(OUT / f"delhi_{m}.npz")["P"].astype(float) for m in MODELS) / len(MODELS), index=T, columns=x.columns)
    norm = lambda p: p.sub(np.log(np.exp(p).mean(axis=1)), axis=0)
    up = lambda p, l: np.exp(norm(p)).mul(l, axis=0)
    Q = {"last week": y.shift(7).loc[T], "last week's shape": up(shape(y).shift(7).loc[T], lev), "foundation models, direct": np.exp(f), "system": up(f, lev), "system, energy known": up(f, true)}
    day = pd.DataFrame({n: (100 * (q / act - 1).abs()).mean(axis=1).where(ok) for n, q in Q.items()}).dropna()
    rows = []
    for tag, on in (("all days", day.index >= T[0]), ("2023 from May", day.index.year == 2023), ("2024", day.index.year == 2024), ("2025 to January 2026", day.index.year >= 2025)):
        d = day[on]
        r = A.test_series((d["system"] - d["last week's shape"]).to_numpy(float))
        w = A.test_series((d["system"] - d["last week"]).to_numpy(float))
        P = Q["system"].loc[d.index]; Y = act.loc[d.index]
        rows.append(dict(days=tag, n=len(d), **d.mean().to_dict(), median=d["system"].median(), daily_energy=(100 * (lev / true - 1).abs()).reindex(d.index).mean(), change=100 * (d["system"].mean() / d["last week's shape"].mean() - 1), p=r["p"],
                         change_week=100 * (d["system"].mean() / d["last week"].mean() - 1), p_week=w["p"], below_2=100 * (d["system"] < 2).mean(),
                         peak_error=float((100 * (P.max(axis=1) / Y.max(axis=1) - 1).abs()).mean()), peak_time=float(((P.idxmax(axis=1) - Y.idxmax(axis=1)).abs() <= 4).mean() * 100),
                         ratio=float((x.mean(axis=1) * 24 / 1000 / C.Yact["Delhi"].reindex(x.index)).loc[d.index].median())))
    t = pd.DataFrame(rows)
    t["times"] = t["system"] / t["daily_energy"]
    t.to_csv(core.RESULTS / "tables/s_quarter_delhi.csv", index=False)
    day.rename_axis("date").round(4).to_csv(core.RESULTS / "tables/s_quarter_delhi_daily.csv")
    print(t.round(3).T.to_string())


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])

"""Exploratory: the system against the day-ahead forecasts of single state load despatch centres (rules in docs/ops_v1/PROTOCOL_CHANGES.md, 2 January 2027).

python official_states.py build FOLDER     FOLDER holds the part "states" of download_official.py -> data/ops_v1/source/official_states_blocks.csv.gz, official_states_days.csv
python official_states.py analyse          tables x_official_states*.csv

Sources: annexures of the minutes of the Southern Regional Power Committee (meetings 213, 237, 240 and 242) and two slides of the Western Regional Load Despatch Centre in the
minutes of the Western Regional Power Committee (meetings 608 and 610). Quarter hours in MW, daily energies in GWh, errors in %.
"""
import io
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import core
import official as O

SRC, TAB = core.DATA / "source", core.RESULTS / "tables"
COL = ["day_ahead", "intraday", "week_ahead", "month_ahead", "demand"]
SOUTH = ("Andhra Pradesh", "Karnataka", "Kerala", "Tamil Nadu", "Telangana")

# Daily errors (MAPE in %) printed on the charts of the western centre; None: no label on the bar, value taken from its height. (y of zero, y and value of the highest mark of the axis), in pixels
WEST = {
    ("Maharashtra", "2026-09"): ((435.5, 36, 7), [2.3, 2.7, 3.7, 2.0, 3.2, 3.7, 2.1, 1.8, 2.2, 1.9, 2.4, 2.3, 2.6, 3.4, 5.0, 3.3, 3.2, 2.9, 2.9, 3.5, 1.8, 3.0, 4.1, 2.8, 4.0, 2.6, 4.8, 4.2, 6.9, 3.9]),
    ("Gujarat", "2026-09"): ((435.5, 25, 20), [1.7, 1.5, 1.9, 1.6, 5.0, 2.9, 2.8, 4.1, 1.7, 2.6, 5.5, 2.8, 14.0, 19.4, 11.9, 8.5, 4.6, 6.7, 3.7, 4.3, 3.3, 5.1, 3.7, 3.8, 2.1, 3.3, 2.2, 3.2, 2.6, 1.9]),
    ("MP", "2026-09"): ((412, 54, 17.5), [4.8, 2.5, 5.9, 10.8, 6.6, 2.6, 2.8, 4.2, 4.9, 4.4, 4.0, 6.9, 6.1, 2.2, 1.4, 2.3, 1.9, 1.9, 1.0, 2.6, 1.9, 4.1, 2.3, 3.1, 8.7, 18.4, 3.8, 6.8, 6.0, 3.2]),
    ("Chhattisgarh", "2026-09"): ((412, 46, 30), [8.2, 6.2, 8.4, 6.5, 5.0, 4.7, 4.0, 3.5, 5.5, 7.2, 17.6, 12.6, 8.1, 7.2, 8.2, 3.3, 4.5, 3.9, 3.6, 4.7, 3.7, 4.5, 11.4, 11.1, 26.0, 30.8, 5.0, 3.1, 4.1, 4.1]),
    ("Maharashtra", "2026-11"): ((425, 56, 12), [1.9, 2.0, 2.6, 3.1, 1.8, 1.7, 3.5, 10.2, 4.8, 1.9, 1.4, 1.9, 9.5, 9.7, 4.0, 8.8, 1.9, 1.7, 2.5, 2.3, 2.0, 4.1, 2.9, 2.0, 3.1, 3.3, None, None, 2.0, 2.1]),
    ("Gujarat", "2026-11"): ((425, 57, 18), [4.3, 1.4, 1.3, 2.5, 4.0, 5.4, 7.9, 15.7, 11.6, 6.4, 3.9, 1.9, 3.0, 1.8, 1.7, 3.0, 1.7, 2.7, 3.4, 13.7, 12.7, 6.8, 6.1, 5.9, 9.2, 6.5, 7.0, 9.1, 8.8, 8.5]),
    ("Chhattisgarh", "2026-11"): ((425, 56, 30), [5.2, 2.5, 4.7, 3.2, 2.1, 5.2, 2.3, 26.6, 17.9, 11.1, 11.5, 4.6, 3.1, 3.3, 3.1, 2.4, 2.3, 2.5, 3.7, 7.2, 7.0, 5.6, 3.3, 5.8, 4.7, 10.9, 13.4, 10.2, 14.6, 12.0]),
    ("MP", "2026-11"): ((425, 57, 7), [2.9, 3.6, 2.7, 1.8, 1.7, 4.2, 1.8, 6.5, 4.4, 1.8, 2.7, 2.2, 2.9, 3.6, 2.2, 1.7, 2.1, 1.3, 2.3, 2.7, 2.3, 2.0, 1.7, 1.8, 2.1, 1.7, 2.1, 2.1, 2.0, 1.3]),
}
# Telangana, March 2026: the errors stand in a picture of a table (day-ahead and week-ahead, 1 to 31 March)
TELANGANA = ([3.16, 3.34, 2.84, 3.60, 4.65, 2.44, 1.79, 1.81, 2.18, 1.78, 2.32, 1.78, .72, .72, 3.09, 3.86, 3.21, 12.34, 6.22, 7.28, 4.89, 1.83, 2.37, 2.02, 2.91, 2.07, 3.37, 4.59, 2.66, 1.96, 13.96],
             [3.99, 2.84, 4.83, 2.91, 4.08, 5.69, 5.72, 5.89, 6.36, 5.15, 4.31, 5.28, 4.33, 4.82, 3.77, 4.72, 3.18, 17.81, 11.86, 9.78, 3.37, 1.87, 3.03, 3.82, 3.08, 3.48, 6.27, 3.30, 3.46, 3.24, 13.99])


# ---------------------------------------------------------------- data
def files(folder):
    """(meeting, file name) -> bytes; the archives are opened, the files of meeting 243 are the same as those of 242."""
    import libarchive
    out = {}
    for p in sorted(Path(folder).glob("south moma*")):
        k = int(re.search(r"moma(\d+)", p.name)[1])
        if p.suffix == ".rar":
            with libarchive.file_reader(str(p)) as a:
                for e in a:
                    b = b"".join(e.get_blocks())
                    assert len(b) == e.size, e.pathname
                    out[k, Path(e.pathname).name] = b
        elif p.suffix != ".done":
            out[k, p.name.split(" ", 2)[2]] = p.read_bytes()
    same = {n: b for (k, n), b in out.items() if k == 242}
    assert all(same[n] == b for (k, n), b in out.items() if k == 243)
    return {k: b for k, b in out.items() if k[0] != 243}


def pick(F, k, *words):
    n = [n for (m, n) in F if m == k and all(w in n for w in words)]
    assert len(n) == 1, (k, words, n)
    return F[k, n[0]]


def long_sheet(b, area):
    """Sheet Forecast_Actual of Karnataka, Tamil Nadu and Telangana; the errors of the sheet Consolidated MAPE as a check."""
    x = pd.ExcelFile(io.BytesIO(b))
    d = x.parse("Forecast_Actual").iloc[:, :7].set_axis(["date", "block", *COL], axis=1).dropna(subset=["date", "block"])
    d = d[pd.to_datetime(d.date, errors="coerce").notna()].assign(date=lambda v: pd.to_datetime(v.date), area=area)
    d[["block", *COL]] = d[["block", *COL]].apply(pd.to_numeric, errors="coerce")
    m = x.parse("Consolidated MAPE", header=None)
    i = next(k for k in range(5) if str(m.iloc[k, 0]).strip() == "Date")
    m = m.iloc[i + 1:, [0, 1, 3]].set_axis(["date", "mape_day_ahead", "mape_week_ahead"], axis=1)
    m = m[pd.to_datetime(m.date, errors="coerce").notna()].assign(date=lambda v: pd.to_datetime(v.date), area=area)
    m[["mape_day_ahead", "mape_week_ahead"]] = 100 * m[["mape_day_ahead", "mape_week_ahead"]].apply(pd.to_numeric, errors="coerce")
    return d, m


def kerala(b):
    x = pd.ExcelFile(io.BytesIO(b))
    g = x.parse("Blkwise comparison", header=None)
    rows = []
    for c in range(2, g.shape[1], 2):
        day = pd.to_datetime(g.iloc[1, c], errors="coerce")
        if pd.isna(day):
            continue
        assert str(g.iloc[0, c]).startswith("Actual") and str(g.iloc[0, c + 1]).startswith("Forecast")
        q = g.iloc[2:98]
        assert list(q[0].astype(int)) == list(range(1, 97))
        rows.append(pd.DataFrame(dict(date=day, block=range(1, 97), day_ahead=pd.to_numeric(q[c + 1]).to_numpy(), demand=pd.to_numeric(q[c]).to_numpy(), area="Kerala")))
    m = x.parse("Graph (3)", header=None).iloc[:, :2].set_axis(["date", "mape_day_ahead"], axis=1)
    m = m[[isinstance(v, (pd.Timestamp,)) or hasattr(v, "year") for v in m.date]].dropna().assign(date=lambda v: pd.to_datetime(v.date), area="Kerala", mape_day_ahead=lambda v: 100 * v.mape_day_ahead.astype(float))
    return pd.concat(rows), m


def andhra_blocks(b):
    x = pd.ExcelFile(io.BytesIO(b))
    out = {}
    for s, name in (("Forecast", "day_ahead"), ("Actual", "demand")):
        g = x.parse(s, header=None)
        r = next(k for k in range(8) if str(g.iloc[k, 0]).strip() == "Date")
        q = g[pd.to_numeric(g[0], errors="coerce").between(1, 96)].iloc[:96]
        assert list(q[0].astype(int)) == list(range(1, 97))
        days = pd.to_datetime(g.iloc[r, 1:], errors="coerce").dropna()
        out[name] = pd.DataFrame(q[days.index].astype(float).to_numpy(), index=range(1, 97), columns=days.to_numpy()).stack()
    d = pd.DataFrame(out).rename_axis(["block", "date"]).reset_index()
    return d.assign(area="Andhra Pradesh")


def andhra_charts(b, month):
    """Daily energies (million units) and errors over the quarter hours, from the data behind the charts of the slides."""
    from pptx import Presentation
    S = {}
    for s in Presentation(io.BytesIO(b)).slides:
        for h in s.shapes:
            if h.has_chart:
                for p in h.chart.plots[0].series:
                    S.setdefault(p.name, list(p.values))
    days = pd.date_range(f"{month}-01", periods=len(S["FORECAST(MU)"]))
    assert len(days) == days[0].days_in_month
    return pd.DataFrame(dict(area="Andhra Pradesh", date=days, energy_day_ahead=S["FORECAST(MU)"], energy_demand=S["Actuals(MU)"], mape_day_ahead=100 * np.array(S["Day Ahead"], float), mape_week_ahead=100 * np.array(S["Week ahead"], float)))


def puducherry(b):
    g = pd.ExcelFile(io.BytesIO(b)).parse("Error Analysis", header=None)
    r = next(k for k in range(8) if str(g.iloc[k, 0]).strip() == "Date")
    assert [str(v).strip() for v in g.iloc[r, 1:4]] == ["Day Ahead Error %", "Intraday Error %", "Week Ahead MAPE (%)"]
    q = g.iloc[r + 1:, [0, 1, 3]].set_axis(["date", "mape_day_ahead", "mape_week_ahead"], axis=1)
    q = q[pd.to_datetime(q.date, errors="coerce").notna()].assign(date=lambda v: pd.to_datetime(v.date), area="Puducherry")
    q[["mape_day_ahead", "mape_week_ahead"]] = 100 * q[["mape_day_ahead", "mape_week_ahead"]].apply(pd.to_numeric, errors="coerce")
    return q


def west(folder):
    """The printed values, each checked against the height of its bar."""
    from PIL import Image
    rows, worst = [], 0
    for month, name, order in (("2026-09", "608_Minutes", ["Maharashtra", "Gujarat", "MP", "Chhattisgarh"]), ("2026-11", "610_OCCM", ["Maharashtra", "Gujarat", "Chhattisgarh", "MP"])):
        p = [p for p in Path(folder).glob("west *pages.pdf") if name in p.name]
        assert len(p) == 1
        with tempfile.TemporaryDirectory() as t:
            subprocess.run(["pdfimages", "-png", str(p[0]), t + "/i"], check=True)
            im = [i for i in (Image.open(f) for f in sorted(Path(t).glob("*.png"))) if i.mode == "RGB" and i.width > 800]
            assert len(im) == 4
            for area, i in zip(order, im):
                (y0, y1, top), printed = WEST[area, month]
                a = np.asarray(i.convert("HSV")).astype(int)
                bar = (a[:, :, 1] > 90) & (a[:, :, 2] > 120)
                foot = bar[int(y0) - 5:int(y0) - 2].all(0)                                     # the bars just above the axis
                x = np.flatnonzero(foot)                                                       # 30 bars at equal distances from the first to the last
                slot = (x[-1] - x[0] + 1) / 29.8
                span = [(int(round(x[0] + k * slot)), int(round(x[0] + (k + .8) * slot))) for k in range(30)]
                for d, (l, r), v in zip(pd.date_range(month + "-01", periods=30), span, printed):
                    y = np.flatnonzero(bar[:int(y0), l + 2:r - 2].mean(1) > .5).min() - .5
                    h = (y0 - y) / (y0 - y1) * top
                    if v is not None:
                        worst = max(worst, abs(h - v) - top / (y0 - y1))
                        assert abs(h - v) < .06 + 2 * top / (y0 - y1), (area, d.date(), v, h)
                    rows.append(dict(area=area, date=d, mape_day_ahead=v if v is not None else round(h, 1)))
    print("western charts: largest difference between a printed value and its bar, beyond one pixel:", round(worst, 3), "% points")
    return pd.DataFrame(rows)


def build(folder):
    F = files(folder)
    blocks, days = [], []
    for k, area, words in ((237, "Karnataka", ("KPTCL", "Demand Estimate")), (240, "Karnataka", ("KPTCL", "Demand Estimate")), (242, "Karnataka", ("KPTCL", "Demand Estimate")),
                           (240, "Tamil Nadu", ("TN", "Demand Estimate")), (242, "Tamil Nadu", ("TN", "Demand Estimate")), (242, "Telangana", ("TG",))):
        d, m = long_sheet(pick(F, k, *words), area)
        blocks.append(d); days.append(m)
    for k, w in ((237, "KSEBL"), (240, "KSEB"), (242, "Forecast comparison")):
        d, m = kerala(pick(F, k, w))
        blocks.append(d); days.append(m)
    blocks.append(andhra_blocks(pick(F, 240, "AP JUNE-2026")))
    for k, month in ((237, "2026-03"), (240, "2026-06"), (242, "2026-08")):
        days.append(andhra_charts(pick(F, k, "APSLDC PPT"), month))
    for k in (213, 237, 240, 242):
        days.append(puducherry(pick(F, k, "Puducherry" if k == 213 else "PED")))
    days.append(pd.DataFrame(dict(area="Telangana", date=pd.date_range("2026-03-01", periods=31), mape_day_ahead=TELANGANA[0], mape_week_ahead=TELANGANA[1])))
    days.append(west(folder))
    b = pd.concat(blocks)[["area", "date", "block", *COL]].astype({"block": int}).sort_values(["area", "date", "block"])
    assert not b.duplicated(["area", "date", "block"]).any()
    d = pd.concat(days)[["area", "date", "energy_day_ahead", "energy_demand", "mape_day_ahead", "mape_week_ahead"]].dropna(subset=["mape_day_ahead", "energy_demand"], how="all").sort_values(["area", "date"])
    assert not d.duplicated(["area", "date"]).any()
    print(b.groupby(["area", b.date.dt.strftime("%Y-%m")]).agg(days=("date", "nunique"), blocks=("demand", "count"), forecasts=("day_ahead", "count"), week=("week_ahead", "count")))
    print(d.groupby(["area", d.date.dt.strftime("%Y-%m")]).mape_day_ahead.agg(["size", "mean"]).round(2))
    own = (100 * (b.demand - b.day_ahead).abs() / b.demand).groupby([b.area, b.date]).mean()
    c = d.set_index(["area", "date"]).mape_day_ahead.to_frame("given").join(own.rename("computed"), how="inner")
    c["difference"] = (c.given - c.computed).abs()
    print("errors over the quarter hours, given by the centre against computed here:", c.groupby("area").difference.agg(["size", "median", "max"]).round(3).to_string(), sep="\n")
    b.round(2).to_csv(SRC / "official_states_blocks.csv.gz", index=False)
    d.round(3).to_csv(SRC / "official_states_days.csv", index=False)


# ---------------------------------------------------------------- comparison
def records():
    """One row for each state and day: official forecast and demand of the state centre, and ours."""
    b = pd.read_csv(SRC / "official_states_blocks.csv.gz", parse_dates=["date"])
    d = pd.read_csv(SRC / "official_states_days.csv", parse_dates=["date"]).set_index(["area", "date"])
    g = b.groupby(["area", "date"]).agg(n=("demand", "count"), m=("day_ahead", "count"), w=("week_ahead", "count"), fe=("day_ahead", "sum"), we=("week_ahead", "sum"), ae=("demand", "sum"), fp=("day_ahead", "max"), ap=("demand", "max"))
    g[["fe", "we", "ae"]] /= 4000
    g["blocks"] = (100 * (b.demand - b.day_ahead).abs() / b.demand).groupby([b.area, b.date]).mean()
    g.loc[(g.n < 96) | (g.m < 96), ["fe", "ae", "fp", "ap", "blocks"]] = np.nan
    g.loc[(g.n < 96) | (g.w < 96), "we"] = np.nan
    g = g.join(d, how="outer")
    chart = g.fe.isna() & g.energy_demand.notna()                                 # Andhra Pradesh in March and August: daily energies only
    g.loc[chart, "fe"], g.loc[chart, "ae"] = g.energy_day_ahead, g.energy_demand
    g["mape"] = g.blocks.fillna(g.mape_day_ahead)
    g = g.reset_index()
    for target, y in (("energy", "e"), ("peak", "p")):
        Y = O.demand(target)
        g[y] = [Y[a].get(t, np.nan) for a, t in zip(g.area, g.date)]
        j = [core.SERIES.index(a) for a in g.area]
        monday = g.date - pd.to_timedelta(g.date.dt.dayofweek, "D")
        for name, file in O.SYSTEMS:
            org, P = O.ours(target, file)
            f = lambda o, h: np.where((i := org.get_indexer(o)) >= 0, P[i, j, h - 1], np.nan)
            g[f"{target} {name}"] = 100 * np.abs(f(g.date - pd.Timedelta(days=2), 2) / g[y] - 1)
            if name == "BharatLoad":
                g[f"{target} one day later"] = 100 * np.abs(f(g.date - pd.Timedelta(days=1), 1) / g[y] - 1)
                h = (g.date.dt.dayofweek + 8).to_numpy()
                g[f"{target} week"] = 100 * np.abs(f(monday - pd.Timedelta(days=8), h) / g[y] - 1)
        g[f"{target} last week"] = [100 * abs(Y[a].get(t - pd.Timedelta(days=7), np.nan) / v - 1) for a, t, v in zip(g.area, g.date, g[y])]
    g["energy official"], g["peak official"], g["energy week official"] = 100 * (g.fe / g.ae - 1).abs(), 100 * (g.fp / g.ap - 1).abs(), 100 * (g.we / g.ae - 1).abs()
    g["record"] = 100 * (g.ae / g.e - 1)
    return g


def interval(z, a, b, draws=5000, seed=0):
    """Change of the mean error in % with a 95 % interval. Weeks of days are drawn, the same days for all states; the mean over the states counts every state once."""
    A, B = (z.pivot(index="date", columns="area", values=c) for c in (a, b))
    week = (A.index - pd.Timestamp("2024-01-01")).days // 7
    u, rng = np.unique(week), np.random.default_rng(seed)
    part = np.array([[np.r_[np.nansum(M[week == w], 0), np.isfinite(M[week == w]).sum(0)] for w in u] for M in (A.to_numpy(), B.to_numpy())])
    n = A.shape[1]
    k = rng.integers(0, len(u), (draws, len(u)))
    with np.errstate(invalid="ignore", divide="ignore"):
        s = part[:, k].sum(2)
        m = np.nanmean(s[:, :, :n] / s[:, :, n:], 2)
    return (100 * (A.mean().mean() / B.mean().mean() - 1), *np.percentile(100 * (m[0] / m[1] - 1), [2.5, 97.5]))


def analyse():
    g = records()
    g.round(4).to_csv(TAB / "x_official_states_days.csv", index=False)
    s = g[g.area.isin(SOUTH) & g.fe.notna()].copy()
    s["same"] = s.record.abs() <= 3
    print("record of the centre against the daily report, difference in %:\n", s.groupby("area").record.describe().round(2).to_string())
    rows = []
    for days, x in (("same record", s[s.same]), ("all", s)):
        for target in ("energy", "peak"):
            for system in ("BharatLoad", "with all additions", "one day later", "last week"):
                z = x[x[f"{target} official"].notna() & x[f"{target} {system}"].notna()]
                for area, v in [*z.groupby("area"), ("mean of the states", z)]:
                    c = interval(v, f"{target} {system}", f"{target} official")
                    m = lambda col: v.groupby("area")[col].mean().mean()
                    rows.append(dict(days=days, target=target, system=system, area=area, n=len(v), ours=m(f"{target} {system}"), official=m(f"{target} official"), official_blocks=m("blocks"), ours_median=v.groupby("area")[f"{target} {system}"].median().mean(),
                                     official_median=v.groupby("area")[f"{target} official"].median().mean(), change=c[0], low=c[1], high=c[2], closer=100 * (v[f"{target} {system}"] < v[f"{target} official"]).mean()))
        z = x[x["energy week official"].notna() & x["energy week"].notna()]
        for area, v in [*z.groupby("area"), ("mean of the states", z)]:
            c = interval(v, "energy week", "energy week official")
            m = lambda col: v.groupby("area")[col].mean().mean()
            rows.append(dict(days=days, target="energy, coming week", system="BharatLoad", area=area, n=len(v), ours=m("energy week"), official=m("energy week official"), change=c[0], low=c[1], high=c[2], closer=100 * (v["energy week"] < v["energy week official"]).mean()))
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "x_official_states.csv", index=False)
    print(t[t.system.isin(["BharatLoad", "with all additions"])].round(2).to_string())
    q = s[s.blocks.notna()]
    factor = q.blocks.mean() / q["energy official"].mean()
    w = g[g.fe.isna() & g.mape.notna() & g["energy BharatLoad"].notna()]
    r = w.groupby("area").agg(n=("date", "size"), official_blocks=("mape", "mean"), official_median=("mape", "median"), ours=("energy BharatLoad", "mean"), ours_median=("energy BharatLoad", "median"), additions=("energy with all additions", "mean"), last_week=("energy last week", "mean")).reset_index()
    r = pd.concat([r, pd.DataFrame([dict(area="mean of the states", **r.drop(columns="area").mean())])])
    r["factor"], r["ours_scaled"] = factor, r.ours * factor
    r["factor_days"] = len(q)
    r.to_csv(TAB / "x_official_states_blocks.csv", index=False)
    print(r.round(2).to_string())


if __name__ == "__main__":
    build(sys.argv[2]) if sys.argv[1] == "build" else analyse()

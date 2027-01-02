"""Comparison with the forecasts that the load despatch centres publish from January to June 2027: rules in docs/ops_v1/OFFICIAL_2027.md

python official_2027.py collect [FOLDER]   loads the newest public files of the centres, or reads them from the folder "2027" that
                                    download_official.py 2027 has loaded on the author's computer      -> data/ops_v1_official
python official_2027.py run         the comparisons, made once after the last day                        -> data/ops_v1_official/result_2027.csv
python official_2027.py power       the same comparisons on windows of the same length in the back-test  -> results/ops_v1/tables/s_official_power.csv

The registered test (prospective.py) and its rules are not touched by this program. It was written before the first target day (4 January 2027).
"""
import datetime as dt
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import core
import official as O

OUT = Path(os.environ.get("OPS_OFFICIAL", core.ROOT / "data/ops_v1_official"))
FIRST, LAST = pd.Timestamp(os.environ.get("TEST_FIRST", "2027-01-04")), pd.Timestamp(os.environ.get("TEST_LAST", "2027-06-30"))        # other days only to try out the program
SINCE = pd.Timestamp("2026-12-25")                                           # files from here on are collected, so that the reading can be checked before the test begins
REGIONS = ("NR", "ER", "SR", "WR")
LEAST = {"day": 120, "week": 20}                                             # with fewer valid days or weeks the result is only described
LAGS = {"day": 28, "week": 4}


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).replace(microsecond=0)


# ---------------------------------------------------------------- collecting
def add(name, new, key):
    f = OUT / name
    old = pd.read_csv(f) if f.exists() else None
    new = new if old is None else pd.concat([old, new[old.columns]])
    new.drop_duplicates(key, keep="first").sort_values(key).to_csv(f, index=False)        # a value that was stored once is not changed later


def collect(folder=None):
    from download_official import collect_new
    OUT.mkdir(parents=True, exist_ok=True)
    known = set(pd.read_csv(OUT / "files.csv").query("values > 0").file) if (OUT / "files.csv").exists() else set()          # a file that could not be read is loaded again
    state, files = [], []
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        if folder:
            tmp = Path(folder)
            state = [(a, b + " (author's computer)") for a, b in json.loads((tmp / "answers.json").read_text()).items()]
        else:
            state = collect_new(tmp, known)
        if (tmp / "newest daily notes/newest_daily_notes.txt").exists():
            pd.DataFrame([l.split("\t") for l in (tmp / "newest daily notes/newest_daily_notes.txt").read_text("utf8").splitlines()], columns=["published", "note"]).to_csv(OUT / "newest_daily_notes.csv", index=False)
        read = dict(east=O.east, north=O.north, south=O.south)
        for part, f in read.items():
            for p in sorted((tmp / part).glob("*")) if (tmp / part).exists() else []:       # one file at a time: a file that cannot be read must not stop the others
                if p.name.removesuffix(".txt.gz") in known:
                    continue
                with tempfile.TemporaryDirectory() as one:
                    (Path(one) / part).mkdir(); (Path(one) / part / p.name).write_bytes(p.read_bytes())
                    try:
                        d = pd.DataFrame(f(Path(one)), columns=["region", "date", "block", "day_ahead", "intraday", "demand"])
                    except Exception as e:
                        print("not read:", p.name, type(e).__name__, e); d = pd.DataFrame()
                if len(d):
                    for m, g in d.groupby(d.date.str[:7]):
                        add(f"blocks_{m}.csv", g, ["region", "date", "block"])
                files.append((part, p.name.removesuffix(".txt.gz"), len(d), str(now())))
        for p in sorted((tmp / "country week").glob("*.pdf")):
            if p.name in known:
                continue
            try:
                made, week, f, dev = O.chart(p)
                row = {"week": str(week.date()), "made": str(made.date()), "file": p.name, "check": round(dev, 3), **{f"q{i}": v for i, v in enumerate(np.round(f).astype(int))}}
                add("week_charts.csv", pd.DataFrame([row]), ["week", "made"]); k = 672
            except Exception as e:
                print("not read:", p.name, type(e).__name__, e); k = 0
            files.append(("country week", p.name, k, str(now())))
        for p in sorted((tmp / "country week error").glob("*.txt.gz")):
            if p.name.removesuffix(".txt.gz") in known:
                continue
            try:
                w = O.weekly(p); add("week_errors.csv", pd.DataFrame([dict(week=str(w[0].date()), energy_error=w[1], peak_error=w[2])]), ["week"]); k = 1
            except Exception as e:
                print("not read:", p.name, type(e).__name__, e); k = 0
            files.append(("country week error", p.name.removesuffix(".txt.gz"), k, str(now())))
    if files:
        add("files.csv", pd.DataFrame(files, columns=["source", "file", "values", "loaded"]), ["source", "file"])
    add("log.csv", pd.DataFrame([dict(time=str(now()), source=a, answer=b) for a, b in state]), ["time", "source"])


# ---------------------------------------------------------------- the comparisons
def two_sided(a, b, kind):
    """a: our errors, b: official errors, one value per day or week in order, missing ones as nan. Test of Diebold and Mariano, two-sided."""
    from analysis import newey_west
    from scipy.stats import norm
    a, b = np.asarray(a, float), np.asarray(b, float)
    on = np.isfinite(a) & np.isfinite(b)
    r = dict(n=int(on.sum()))
    if on.any():
        r |= dict(ours=a[on].mean(), official=b[on].mean(), change_pct=100 * (a[on].mean() / b[on].mean() - 1), closer_pct=100 * (a[on] < b[on]).mean())
    if on.sum() >= LEAST[kind]:
        m, se, _ = newey_west(np.where(on, a - b, np.nan), LAGS[kind])
        r |= dict(t=m / se, p=2 * norm.sf(abs(m / se)))
    return r


def holm(d):
    import analysis as A
    if "p" in d and d.p.notna().any():
        d.loc[d.p.notna(), "p_holm"] = A.holm(d.p[d.p.notna()])
        d["better"] = np.where(d.p.isna(), "too few values, described only", np.where(~(d.p_holm < .05), "not clear", np.where(d.t < 0, "BharatLoad", "official forecast")))
    return d


def official_days(d):
    """Daily energy from the quarter hours of the centres and the days that count: all 96 quarter hours, records of the demand within 3 %, no faulty forecast."""
    g = d.groupby(["region", "date"]).agg(n=("demand", "count"), m=("day_ahead", "count"), f=("day_ahead", "sum"), a=("demand", "sum")).reset_index()
    g[["f", "a"]] /= 4000
    E = O.demand("energy")
    g["y"] = [E[r].get(t, np.nan) for r, t in zip(g.region, g.date)]
    g["valid"] = (g.n == 96) & (g.m == 96) & ((100 * (g.a / g.y - 1)).abs() <= 3)
    g["faulty"] = (g.f / g.a > O.FAULTY) | (g.f / g.a < 1 / O.FAULTY)
    g["error"] = 100 * (g.f / g.a - 1).abs()
    return g


def run():
    import daily as D
    days, rows = pd.date_range(FIRST, LAST), []
    s = pd.read_csv(D.OUT / "scores.csv", parse_dates=["origin", "target_date"])
    made = pd.to_datetime(s.made, utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    s = s[(s.quantity == "energy") & (made < s.target_date)]
    Y = O.demand("energy")
    g = official_days(pd.concat([pd.read_csv(p, parse_dates=["date"]) for p in sorted(OUT.glob("blocks_*.csv"))]))
    for r in REGIONS:
        x = s[(s.horizon == 2) & (s.area == r)].set_index("target_date").forecast.reindex(days)
        o = g[(g.region == r) & g.valid & ~g.faulty].set_index("date").error.reindex(days)
        rows.append(dict(no={"NR": "O2", "ER": "O3", "SR": "O4", "WR": "O5"}[r], comparison=f"{r}, energy of the next day", faulty_days=int((g.region.eq(r) & g.valid & g.faulty & g.date.isin(days)).sum()), **two_sided(100 * (x / Y[r].reindex(days) - 1).abs(), o, "day")))
    a, b, W = [], [], [w for w in pd.date_range(FIRST, LAST - pd.Timedelta(days=6)) if w.dayofweek == 0][1:]            # Mondays; the forecast of Grid-India for the first one was public before the rules
    c = pd.read_csv(OUT / "week_charts.csv", parse_dates=["week", "made"]).sort_values(["week", "made"]).drop_duplicates("week").set_index("week")
    for w in W:
        d = pd.date_range(w, periods=7)
        y = Y.India.reindex(d)
        f = D.OUT / f"forecast_{(w - pd.Timedelta(days=6)).date()}.csv"
        v = np.nan
        if f.exists():
            z = pd.read_csv(f, parse_dates=["target_date"])
            z = z[(z.area == "India") & (z.quantity == "energy") & (pd.to_datetime(z.made, utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None) < w)].set_index("target_date").forecast.reindex(d)
            v = z.sum(min_count=7)
        q = c.loc[w, [f"q{i}" for i in range(672)]].to_numpy(float).sum() / 4000 if w in c.index and c.made[w] < w else np.nan
        t = y.sum(min_count=7)
        a.append(100 * abs(v / t - 1)); b.append(100 * abs(q / t - 1))
    rows.insert(0, dict(no="O1", comparison="India, energy of the coming week", **two_sided(a, b, "week")))
    r = holm(pd.DataFrame(rows))
    r.round(4).to_csv(OUT / "result_2027.csv", index=False)
    print(r.round(4).to_string(index=False))


def power():
    """How often each comparison would have been clear in windows of the same length in the back-test."""
    t = core.RESULTS / "tables"
    g = pd.read_csv(t / "x_official_regions_days.csv", parse_dates=["date"])
    n, rows = len(pd.date_range(FIRST, LAST)), []
    for r, x in g[~g.faulty].groupby("region"):
        x = x.set_index("date")
        for a in pd.date_range(x.index.min().replace(day=1), x.index.max(), freq="MS"):
            d = pd.date_range(a, periods=n)
            if d[-1] <= x.index.max():
                rows.append(dict(comparison=f"{r}, energy of the next day", first=a.date(), **two_sided(x["energy BharatLoad"].reindex(d), x["energy official"].reindex(d), "day")))
    w = pd.read_csv(t / "x_official_weeks_all.csv", parse_dates=["week"]).dropna(subset=["chart_energy", "energy BharatLoad"]).sort_values("week")
    k = len([d for d in pd.date_range(FIRST, LAST - pd.Timedelta(days=6)) if d.dayofweek == 0]) - 1
    for i in range(0, len(w) - k + 1, 4):
        z = w.iloc[i:i + k]
        rows.append(dict(comparison="India, energy of the coming week", first=z.week.iloc[0].date(), **two_sided(z["energy BharatLoad"], z.chart_energy, "week")))
    d = pd.DataFrame(rows); d.to_csv(t / "s_official_power.csv", index=False)
    d = d[d.p.notna()]
    print(d.groupby("comparison").agg(windows=("p", "size"), ours_better=("p", lambda p: 100 * ((p < .05) & (d.t[p.index] < 0)).mean()), official_better=("p", lambda p: 100 * ((p < .05) & (d.t[p.index] > 0)).mean()), least=("change_pct", "min"), most=("change_pct", "max")).round(1).to_string())


if __name__ == "__main__":
    dict(collect=lambda: collect(*sys.argv[2:3]), run=run, power=power)[sys.argv[1]]()

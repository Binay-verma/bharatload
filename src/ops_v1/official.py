"""Exploratory: the system against official forecasts of Grid-India and of four regional load despatch centres (files loaded on 2 January 2027 with download_official.py).

python official.py build FOLDER     FOLDER holds the unpacked send_*.zip -> data/ops_v1/source/official_regions.csv.gz, official_weeks.csv, official_week_curves.csv.gz
python official.py analyse          tables x_official_*.csv

Rules, written down before the comparison (PROTOCOL_CHANGES.md, 2 January 2027):
Regions, day-ahead: the forecast for day D is published about noon of day D - 1; ours is the forecast with horizon 2 (demand up to day D - 2), as in the main study. Every side is judged by its
own record of the demand. Days on which the two records of the energy differ by more than 3 %, or without all 96 quarter hours, are left out.
Country, coming week: weeks from Saturday were forecast on the Friday before (date of the file), so ours starts from the demand up to Thursday (horizons 2 to 8); weeks from Monday are due on the Wednesday
before, so ours starts from the demand up to Tuesday (horizons 6 to 12). Errors as published: total energy of the week and highest demand of the week.
"""
import gzip
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import core

SRC = core.DATA / "source"
TAB = core.RESULTS / "tables"
WRONG_DATE = {"12-06-2026", "13-06-2026", "14-06-2026", "23-05-2026"}       # northern files with the date of another day inside; the demand in them is that of the day in the file name


# ---------------------------------------------------------------- data
def text(p):
    return gzip.open(p, "rt", encoding="utf8").read()


def south(folder):
    """Table of a day: block, day-ahead forecast, intraday forecast (blank on some days), demand and the two differences."""
    rows = []
    for p in sorted((folder / "south").glob("*.txt.gz")):
        for l in text(p).splitlines():
            m = re.match(r"\s*(\d{1,2})\s+\d\d:\d\d\s*-\s*\d\d:\d\d\s+(.*)", l)
            v = [float(x.replace(",", "")) for x in re.findall(r"-?[\d,]*\.?\d+", m[2])] if m else []
            if len(v) in (3, 5):
                a, i, c = (v[0], v[1], v[2]) if len(v) == 5 else (v[0], np.nan, v[1])
                assert abs(c - a - v[-2 if len(v) == 5 else -1]) < 1.5, (p.name, l)
                rows.append(("SR", p.name[:10], int(m[1]), a, i, c))
    return rows


def west(folder):
    rows = []
    for p in sorted((folder / "west").glob("Load*.txt.gz")):
        d = re.search(r"(\d\d)_(\d\d)_(\d{4})", p.name)
        t = text(p)
        q = re.search(r"For Date:\s*(\d\d)-(\d\d)-(?:20)?(\d\d)", t)
        if (q[1], q[2], "20" + q[3]) != d.groups():                                # one file (13 February 2025) holds the table of the next day
            print("other date inside, left out:", p.name); continue
        for l in t.splitlines():
            m = re.match(r"\s*(\d{1,2})\s+\d\d:\d\d\s*-\s*\d\d:\d\d\s+(.*)", l)
            v = [float(x.replace(",", "")) for x in re.findall(r"-?[\d,]*\.?\d+", m[2])] if m else []
            if len(v) == 5 and abs(v[2] - v[0] - v[3]) < 2.5:
                rows.append(("WR", f"{d[3]}-{d[2]}-{d[1]}", int(m[1]), *v[:3]))
    return rows


def east(folder):
    """Same table as in the west. The day is the one in the file name; files with another date inside are left out, and of two files for a day the second one, if it is not the same."""
    rows, other, seen = [], [], {}
    for p in sorted((folder / "east").glob("day *.txt.gz")):
        n, t = re.search(r"(\d\d)[-_]?(\d\d)[-_]?(20\d\d)", p.name[24:]), text(p)
        q = re.search(r"For\s*Date\s*:?\s*(\d\d[-./]\w{2,3}[-./]\d{2,4})", t)
        day = f"{n[3]}-{n[2]}-{n[1]}" if n else p.name[4:14]
        if not q or str(pd.to_datetime(q[1], dayfirst=True, format="mixed").date()) != day:
            other.append(day); continue
        one = []                                                                   # a row: number and time of the block, two forecasts, demand, two differences; since December 2026 some files have every value on a line of its own
        for b, v in re.findall(r"\b(\d{1,2})\s+\d\d:\d\d\s*-\s*\d\d:\d\d((?:\s+-?[\d,]*\.?\d+(?:[eE]-?\d+)?){5})(?!\S)", t):
            v = [float(x.replace(",", "")) for x in v.split()]
            if abs(v[2] - v[0] - v[3]) < 2.5 and abs(v[2] - v[1] - v[4]) < 2.5:
                one.append(("ER", day, int(b), *v[:3]))
        if len(one) > 96:                                                          # one file holds the same table twice
            one = list(dict.fromkeys(one))
        if day in seen:
            print("second file for", day, "the same" if seen[day] == one else f"different, {len(seen[day])} and {len(one)} blocks"); continue
        seen[day] = one; rows += one
    print("east: other date inside, left out:", len(other), other)
    return rows


def north(folder):
    import openpyxl
    rows = []
    for p in sorted((folder / "north").glob("*.xlsx")):
        g = list(openpyxl.load_workbook(p, data_only=True).worksheets[0].iter_rows(values_only=True))
        name = re.search(r"(\d\d)[-_](\d\d)[-_](\d{4})", p.name)
        day = pd.Timestamp(f"{name[3]}-{name[2]}-{name[1]}")
        assert pd.to_datetime(g[2][1]) == day or "-".join(name.groups()) in WRONG_DATE, p.name
        f = lambda x: float(x) if isinstance(x, (int, float)) else np.nan
        rows += [("NR", str(day.date()), int(r[0]), *map(f, r[2:5])) for r in g[5:] if isinstance(r[0], (int, float)) and 1 <= r[0] <= 96]
    return rows


def chart(p):
    """Making date, title week and the 672 quarter-hour values (MW) of a week-ahead chart, read from the vector line and the grid lines; and the largest difference in % from the peaks printed beside the line."""
    import pdfplumber
    with pdfplumber.open(p) as d:
        m = re.search(r"D:(\d{8})", str(d.metadata.get("CreationDate") or ""))
        made = pd.Timestamp(m[1]) if m else pd.NaT
        t = " ".join((d.pages[0].dedupe_chars().extract_text() or "").split()).replace("‐", "-")
        w = re.findall(r"(\d{1,2})\s*-\s*([A-Z][a-z]{2})\s*-\s*(20\d\d)", t)
        week = pd.Timestamp(" ".join(w[-1])) - pd.Timedelta(days=6) if w else pd.NaT
        n = re.search(r"(\d{1,2})\s*-\s*([A-Z][a-z]{2})\s*-\s*(20\d\d)", Path(p).name)
        if n and week + pd.Timedelta(days=1) < made <= pd.Timestamp(" ".join(n.groups())):            # the chart for 4 January 2027 still has the title of the week before
            week = pd.Timestamp(" ".join(n.groups()))
        for pg in d.pages:
            C = [c for c in pg.curves if len(c["pts"]) >= 450]
            if not C:
                continue
            W = pg.dedupe_chars(tolerance=1.5).extract_words(x_tolerance=2, y_tolerance=2)
            red = lambda c: any(str(c.get(k)) in ("(1.0, 0.0, 0.0)", "(1, 0, 0)") for k in ("stroking_color", "non_stroking_color"))
            line = [c for c in C if all(b[0] >= a[0] - 1e-6 for a, b in zip(c["pts"], c["pts"][1:]))]
            c = max([c for c in line if red(c)] or line or C, key=lambda c: len(c["pts"]))
            X, Y = np.array(c["pts"], float).T
            x0, x1 = X.min(), X.max()
            at = np.linspace(x0, x1, 672)
            if c in line:
                y = np.interp(at, X, Y)
            else:                                                            # the line is stored as its outline: middle between the upper and the lower edge
                y = pd.Series([(Y[np.abs(X - t) <= .75].min() + Y[np.abs(X - t) <= .75].max()) / 2 if (np.abs(X - t) <= .75).any() else np.nan for t in at]).interpolate().to_numpy()
            tick = [(float(v["text"]), (v["top"] + v["bottom"]) / 2) for v in W if re.fullmatch(r"\d{6}", v["text"]) and int(v["text"]) % 500 == 0 and v["x1"] < x0]
            if len(tick) < 3:
                return made, week, None, np.nan
            grid = np.array([l["top"] for l in pg.lines + pg.rects + pg.curves if abs(l["top"] - l["bottom"]) < .3 and l["x1"] - l["x0"] > 200])
            val, pos = np.array(tick).T
            near = np.array([grid[np.abs(grid - q).argmin()] if len(grid) and np.abs(grid - q).min() < 6 else np.nan for q in pos])
            ok = np.isfinite(near)
            a, b = (near[ok], val[ok]) if ok.sum() >= 3 else (pos, val)
            for _ in range(2):                                               # a label that does not belong to the axis is dropped
                k = np.polyfit(a, b, 1); r = np.abs(np.polyval(k, a) - b)
                if r.max() > 30 and len(a) > 3:
                    a, b = np.delete(a, r.argmax()), np.delete(b, r.argmax())
            f = np.polyval(np.polyfit(a, b, 1), y)
            dev = [0.0]
            for v in W:
                if re.fullmatch(r"\d{6}", v["text"]) and v["x0"] > x0:
                    i = int(round(((v["x0"] + v["x1"]) / 2 - x0) / (x1 - x0) * 671))
                    dev.append(100 * np.abs(f[max(0, i - 14):i + 15] / float(v["text"]) - 1).min())
            return made, week, f, max(dev)
    return made, week, None, np.nan


def weekly(p):
    t = text(p)
    b = pd.to_datetime(re.search(r"For week\s*:\s*\S+\s*to\s*(\d\d-\d\d-\d\d)", t)[1], format="%d-%m-%y")      # the last day; one report has a wrong first day
    return b - pd.Timedelta(days=6), float(re.search(r"Energy Consumption\s*([\d.]+)\s*%", t)[1]), float(re.search(r"Peak demand\s*([\d.]+)\s*%", t)[1])


def build(folder):
    folder = Path(folder)
    d = pd.DataFrame(south(folder) + west(folder) + north(folder) + east(folder), columns=["region", "date", "block", "day_ahead", "intraday", "demand"])
    assert not d.duplicated(["region", "date", "block"]).any()
    d.to_csv(SRC / "official_regions.csv.gz", index=False)
    print(d.groupby("region").date.agg(["nunique", "min", "max"]))
    e = pd.DataFrame([weekly(p) for p in (folder / "country week error").glob("*.txt.gz")], columns=["week", "energy_error", "peak_error"]).set_index("week")
    rows = []
    for p in sorted((folder / "country week").glob("*.pdf")):
        made, week, f, dev = chart(p)
        if f is not None:
            rows.append(dict(week=week, made=made, file=p.name, check=dev, f=f))
    c = pd.DataFrame(rows)
    late = c.made >= c.week + pd.Timedelta(days=1)
    print("charts", len(c), "| largest difference from a printed peak in %", round(c.check.max(), 3), "| made after the week began:", int(late.sum()), "| twice:", int(c.week.duplicated().sum()))
    c = c.sort_values(["week", "made"]).drop_duplicates("week")                # a later version of the same week is not used
    c.drop(columns="f").set_index("week").join(e, how="outer").rename_axis("week").to_csv(SRC / "official_weeks.csv")
    pd.DataFrame(np.round(np.stack(c.f), 0).astype(int), index=pd.Index(c.week.dt.date, name="week")).to_csv(SRC / "official_week_curves.csv.gz")


# ---------------------------------------------------------------- comparison
def demand(target):
    """The study's values, only where they count; days after the study from the daily program, if its folder is there."""
    import daily as D
    return D.panel(target).where(D.panel(target, "scored").astype(bool))


def ours(target, system="combination_L2"):
    z = np.load(core.RESULTS / f"forecasts/{target}_{system}.npz")
    P = np.exp(np.where(z["step"] == -32768, np.nan, z["ref"][:, :, None].astype(float) + z["step"] * 1e-4))
    return pd.DatetimeIndex(z["origin"].astype("datetime64[D]")), P


def compare(a, b, block, lags, draws=5000, seed=0):
    """a: our errors, b: official errors of the same days or weeks. One-sided test that ours are smaller, and the change of the mean with a moving-block bootstrap."""
    import analysis as A
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = np.asarray(a)[ok], np.asarray(b)[ok]
    n, rng = len(a), np.random.default_rng(seed)
    i = (rng.integers(0, n - block + 1, (draws, int(np.ceil(n / block))))[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    lo, hi = np.percentile(100 * (a[i].mean(1) / b[i].mean(1) - 1), [2.5, 97.5])
    d = a - b
    se = A.newey_west(d, lags)[1]
    from scipy.stats import norm
    return dict(n=n, ours=a.mean(), official=b.mean(), ours_median=np.median(a), official_median=np.median(b), change=100 * (a.mean() / b.mean() - 1), low=lo, high=hi, closer=100 * (a < b).mean(), p=norm.cdf(d.mean() / se))


SYSTEMS = (("BharatLoad", "combination_L2"), ("with all additions", "additions_L3"))
FAULTY = 1.5                                                                    # a file whose forecast is more than 1.5 times or less than 2/3 of the demand of the day is taken as faulty


def regions():
    d = pd.read_csv(SRC / "official_regions.csv.gz", parse_dates=["date"]).query("date <= '2026-12-24'")     # target days of the study
    g = d.groupby(["region", "date"]).agg(n=("demand", "count"), m=("day_ahead", "count"), fe=("day_ahead", "sum"), ae=("demand", "sum"), fp=("day_ahead", "max"), ap=("demand", "max")).reset_index()
    g[["fe", "ae"]] /= 4000
    mape = (100 * (d.demand - d.day_ahead).abs() / d.demand).groupby([d.region, d.date]).mean()
    g["blocks"] = [mape[k] for k in zip(g.region, g.date)]
    E, P = demand("energy"), demand("peak")
    g["e"], g["p"] = [E[r].get(t, np.nan) for r, t in zip(g.region, g.date)], [P[r].get(t, np.nan) for r, t in zip(g.region, g.date)]
    full = (g.n == 96) & (g.m == 96)
    near = (100 * (g.ae / g.e - 1)).abs() <= 3
    print("days", g.groupby("region").size().to_dict(), "| complete", full.groupby(g.region).sum().to_dict(), "| records differ by more than 3 %", (full & ~near & g.e.notna()).groupby(g.region).sum().to_dict())
    x, (org, F) = g[full & (g.fe / g.ae).between(1 / FAULTY, FAULTY)], ours("energy")     # the same comparison with the days on which the two records differ by more than 3 %
    v = F[org.get_indexer(x.date - pd.Timedelta(days=2)), [core.SERIES.index(r) for r in x.region], 1]
    x = x.assign(ours=100 * np.abs(v / x.e - 1), official=100 * np.abs(x.fe / x.ae - 1))[(org.get_indexer(x.date - pd.Timedelta(days=2)) >= 0) & x.e.notna()]
    any_record = x.groupby("region").agg(days=("date", "size"), ours=("ours", "mean"), official=("official", "mean"))
    any_record.round(4).to_csv(TAB / "x_official_regions_any_record.csv"); print("with all days, whatever the record:\n", any_record.round(3).to_string())
    g = g[full & near].copy()
    bad = (g.fe / g.ae > FAULTY) | (g.fe / g.ae < 1 / FAULTY)
    print("faulty official forecasts:", g[bad][["region", "date"]].assign(ratio=(g.fe / g.ae).round(2)).to_string(index=False))
    g["faulty"] = bad
    g["record"] = 100 * (g.ae / g.e - 1)
    rows, days = [], []
    for target, y, f, a in (("energy", "e", "fe", "ae"), ("peak", "p", "fp", "ap")):
        last = {r: demand(target)[r].shift(7) for r in g.region.unique()}
        for name, file in SYSTEMS:
            org, F = ours(target, file)
            at = org.get_indexer(g.date - pd.Timedelta(days=2))
            j = [core.SERIES.index(r) for r in g.region]
            v = np.where(at >= 0, F[at, j, 1], np.nan)
            g[f"{target} {name}"] = 100 * np.abs(v / g[y] - 1)
            g[f"{target} {name} signed"] = 100 * (v / g[y] - 1)
        org, F = ours(target)                                                   # the same system one day later: it then knows the whole day before the target day, more than a centre can know at noon
        at = org.get_indexer(g.date - pd.Timedelta(days=1))
        v = np.where(at >= 0, F[at, j, 0], np.nan)
        g[f"{target} BharatLoad, one day later"], g[f"{target} BharatLoad, one day later signed"] = 100 * np.abs(v / g[y] - 1), 100 * (v / g[y] - 1)
        g[f"{target} official"] = 100 * np.abs(g[f] / g[a] - 1)
        g[f"{target} official signed"] = 100 * (g[f] / g[a] - 1)
        g[f"{target} last week"] = [100 * abs(last[r].get(t, np.nan) / x - 1) for r, t, x in zip(g.region, g.date, g[y])]
        for r, x in g.groupby("region"):
            x = x.sort_values("date")
            for name, days in [(n, k) for n, _ in SYSTEMS for k in (("without faulty files", "all") if x.faulty.any() else ("all",))] + [("BharatLoad, one day later", "without faulty files" if x.faulty.any() else "all")]:
                ok = x[f"{target} {name}"].notna() & x[f"{target} official"].notna() & ((days == "all") | ~x.faulty)
                z = x[ok]
                if len(z) < 60:
                    continue
                rows.append(dict(region=r, target=target, system=name, days=days, first=z.date.min().date(), last=z.date.max().date(), **compare(z[f"{target} {name}"].to_numpy(), z[f"{target} official"].to_numpy(), 28, 28),
                                 last_week=z[f"{target} last week"].mean(), bias_ours=z[f"{target} {name} signed"].mean(), bias_official=z[f"{target} official signed"].mean(), record=z.record.median(), official_blocks=z.blocks.mean()))
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "x_official_regions.csv", index=False)
    print(t.drop(columns=["first", "last"]).round(3).to_string())
    g.drop(columns=["n", "m"]).round(4).to_csv(TAB / "x_official_regions_days.csv", index=False)
    y = g[~g.faulty].assign(half=g.date.dt.year.astype(str) + np.where(g.date.dt.month < 7, " first half", " second half")).groupby(["region", "half"]).agg(days=("date", "size"), **{k: (v, "mean") for k, v in {"ours energy": "energy BharatLoad", "official energy": "energy official", "ours peak": "peak BharatLoad", "official peak": "peak official"}.items()})
    y.round(3).to_csv(TAB / "x_official_regions_periods.csv"); print(y.round(2).to_string())


def notes():
    """Which energy error do the daily notes of Grid-India give: that of the total of the day or a mean over the time blocks? A mean over the blocks could not be smaller than the error of the total, apart from rounding and weights."""
    d = pd.read_csv(SRC / "gs_gridindia_forecast_error_daily.csv.gz")
    b = d[d.measure == "demand_met"]
    r = dict(days=len(b), blocks=b.da_demand_err_pct.mean(), energy=b.da_energy_err_pct.mean(), energy_not_larger=100 * (b.da_energy_err_pct <= b.da_demand_err_pct + 0.1).mean(), energy_below_half_percent=100 * (b.da_energy_err_pct < 0.5).mean(), smallest_energy=b.da_energy_err_pct.min(), smallest_blocks=b.da_demand_err_pct.min())
    pd.DataFrame([r]).round(4).to_csv(TAB / "x_official_notes.csv", index=False); print(r)
    rows = []                                                                     # India, day-ahead, as in the tests of the paper, but with the interval of the other comparisons of this file
    for target, x, col in (("energy", d, "da_energy_err_pct"), ("peak", d[d.measure == "peak"], "da_demand_err_pct")):
        y, (org, F) = demand(target).India, ours(target)
        t = pd.DatetimeIndex(pd.to_datetime(x.date)); at = org.get_indexer(t - pd.Timedelta(days=2))
        v = np.where(at >= 0, F[at, 39, 1], np.nan)
        a = 100 * np.abs(v / y.reindex(t).to_numpy() - 1)
        rows.append(dict(target=target, first=t[np.isfinite(a)].min().date(), last=t[np.isfinite(a)].max().date(), **compare(a, x[col].to_numpy(), 28, 28)))
    pd.DataFrame(rows).to_csv(TAB / "x_official_india.csv", index=False); print(pd.DataFrame(rows).round(3).to_string())


def weeks():
    w = pd.read_csv(SRC / "official_weeks.csv", parse_dates=["week", "made"]).set_index("week")
    c = pd.read_csv(SRC / "official_week_curves.csv.gz", index_col=0, parse_dates=True)
    Y = {t: demand(t).India for t in ("energy", "peak")}
    rows = []
    for a in w.index:
        d = pd.date_range(a, periods=7)
        r = dict(week=a, made=w.made[a], published_energy=w.energy_error[a], published_peak=w.peak_error[a])
        e, p = Y["energy"].reindex(d).to_numpy(), Y["peak"].reindex(d).to_numpy()
        if not (np.isfinite(e).all() and np.isfinite(p).all()) or a < pd.Timestamp("2023-01-01"):
            continue
        if a.dayofweek not in (0, 5):                                             # the axis of one chart begins one day before the week in its file name
            continue
        lead = 2 if a.dayofweek == 5 else 6                                      # first horizon: Saturday weeks 2, Monday weeks 6
        r["lead"] = lead
        if a in c.index:
            f = c.loc[a].to_numpy(float).reshape(7, 96)
            fe, fp = f.sum(1) / 4000, f.max(1)
            r |= dict(chart_energy=100 * abs(fe.sum() / e.sum() - 1), chart_peak=100 * abs(fp.max() / p.max() - 1), chart_energy_days=100 * np.abs(fe / e - 1).mean(), chart_peak_days=100 * np.abs(fp / p - 1).mean(), chart_signed=100 * (fe.sum() / e.sum() - 1))
        for name, file in SYSTEMS:
            for t, y in (("energy", e), ("peak", p)):
                org, F = ours(t, file)
                i = org.get_indexer([a - pd.Timedelta(days=lead)])[0]
                v = F[i, 39, lead - 1:lead + 6] if i >= 0 else np.full(7, np.nan)
                x = (v.sum() / y.sum() - 1) if t == "energy" else (v.max() / y.max() - 1)
                r |= {f"{t} {name}": 100 * abs(x), f"{t} {name} days": 100 * np.abs(v / y - 1).mean(), f"{t} {name} signed": 100 * x}
        for t, y in (("energy", e), ("peak", p)):                                 # the last seven known days as the forecast of the week
            z = Y[t].reindex(pd.date_range(a - pd.Timedelta(days=lead + 6), periods=7)).to_numpy()
            r[f"{t} last week"] = 100 * abs(z.sum() / y.sum() - 1) if t == "energy" else 100 * abs(z.max() / y.max() - 1)
        rows.append(r)
    g = pd.DataFrame(rows).set_index("week")
    g.round(4).to_csv(TAB / "x_official_weeks_all.csv")
    both = g.dropna(subset=["published_energy", "chart_energy"])
    print("check of the definition, weeks", len(both), "| correlation energy", round(both.published_energy.corr(both.chart_energy), 3), "peak", round(both.published_peak.corr(both.chart_peak), 3), "| median difference", round((both.published_energy - both.chart_energy).abs().median(), 2), round((both.published_peak - both.chart_peak).abs().median(), 2))
    out = []
    for name, _ in SYSTEMS:
        for t, a, b, what in (("energy", f"energy {name}", "published_energy", "published error, total of the week"), ("peak", f"peak {name}", "published_peak", "published error, highest demand of the week"),
                              ("energy", f"energy {name}", "chart_energy", "charts, total of the week"), ("peak", f"peak {name}", "chart_peak", "charts, highest demand of the week"),
                              ("energy", f"energy {name} days", "chart_energy_days", "charts, mean over the days"), ("peak", f"peak {name} days", "chart_peak_days", "charts, mean over the days")):
            for part, on in (("all weeks", g.lead > 0), ("Saturday weeks", g.lead == 2), ("Monday weeks", g.lead == 6)):
                z = g[on & g[a].notna() & g[b].notna()]
                if len(z) >= 25:
                    out.append(dict(system=name, target=t, against=what, weeks_of=part, first=z.index.min().date(), last=z.index.max().date(), **compare(z[a].to_numpy(), z[b].to_numpy(), 4, 4), last_week=z[f"{t} last week"].mean(), above_5_ours=100 * (z[a] > 5).mean(), above_5_official=100 * (z[b] > 5).mean()))
    t = pd.DataFrame(out)
    t.to_csv(TAB / "x_official_weeks.csv", index=False)
    print(t.drop(columns=["first", "last"]).round(3).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2])
    else:
        regions(); weeks(); notes()

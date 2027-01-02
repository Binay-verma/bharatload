"""Second, independent computation of the main numbers. It shares no code with analysis.py, combine.py or primary.py:
only the published CSV files and the forecast files are read, and everything is done day by day in pandas.

python check_numbers.py      compares with results/ops_v1/tables and stops at the first difference

It reads the forecasts in results/ops_v1/pred. A copy of the repository does not have this folder (about 2 GB, it is made by the runs). The small copies in
results/ops_v1/forecasts are used then; they are rounded to 0.01 %, so differences of up to 0.3 % of a number are allowed.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
DATA, TAB, PRED = ROOT / "data/ops_v1", ROOT / "results/ops_v1/tables", ROOT / "results/ops_v1/pred"
A34 = ["Punjab", "Haryana", "Rajasthan", "Delhi", "UP", "Uttarakhand", "HP", "J&K(UT) & Ladakh(UT)", "Chandigarh", "Chhattisgarh", "Gujarat", "MP", "Maharashtra", "Goa", "DNHDDPDCL",
       "Andhra Pradesh", "Telangana", "Karnataka", "Kerala", "Tamil Nadu", "Puducherry", "Bihar", "DVC", "Jharkhand", "Odisha", "West Bengal", "Sikkim",
       "Arunachal Pradesh", "Assam", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Tripura"]
FIRST, LAST = pd.Timestamp("2023-01-01"), pd.Timestamp("2026-12-24")
SMALL = ROOT / "results/ops_v1/forecasts"
PACKED = "PACKED" in os.environ or not (PRED / "energy_ridge_L2.npz").exists()


def forecast(name, h):
    """Forecasts of one file for horizon h as a table target day x series, in GWh or MW."""
    z = np.load((SMALL if PACKED else PRED) / f"{name}.npz")
    days = pd.DatetimeIndex(z["origin"].astype("datetime64[D]")) + pd.Timedelta(days=h)
    if PACKED:
        k = z["step"][:, :, h - 1]
        P = np.where(k == -32768, np.nan, z["ref"].astype(float) + k * 1e-4)
    else:
        P = z["P"][:, :, h - 1].astype(float)
    return pd.DataFrame(np.exp(P), index=days, columns=[str(s) for s in z["series"]])


def geometric(parts):
    return np.exp(sum(np.log(p) for p in parts) / len(parts))


def combination(target, level, h):
    if PACKED:
        return forecast(f"{target}_combination_{level}", h)
    fm = geometric([forecast(f"{target}_{m}_{level}", h) for m in ("chronos2", "timesfm3", "chronos3s")])
    return geometric([forecast(f"{target}_ridge_{level}", h), forecast(f"{target}_gbm_{level}", h), fm])


def actual(target):
    unit = {"energy": "GWh", "peak": "MW"}[target]
    y = pd.read_csv(DATA / f"{target}_{unit}.csv", index_col=0, parse_dates=True)
    ok = pd.read_csv(DATA / f"{target}_scored.csv", index_col=0, parse_dates=True).astype(bool)
    return y.where(ok[y.columns])


def scale(y, h):
    """Mean absolute change against the same weekday one week earlier over the 728 days up to the origin, listed by target day."""
    d = (y - y.shift(7)).abs()
    s = d.rolling(728, min_periods=180).mean()
    s.index = s.index + pd.Timedelta(days=h)
    return s


def errors(target, F, h):
    y = actual(target)
    d = F.index[(F.index >= FIRST) & (F.index <= LAST)]
    e = (F.loc[d] - y.reindex(d)[F.columns]).abs()
    return e / scale(y, h).reindex(d)[F.columns], 100 * e / y.reindex(d)[F.columns]


def hac(x, lags=28):
    """Mean, standard error and one-sided p-value with Bartlett weights; written with explicit loops."""
    x = x.reindex(pd.date_range(x.index[0], x.index[-1]))
    n = x.notna().sum(); m = x.mean(); u = (x - m).fillna(0.0)
    v = float((u * u).sum())
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * float((u * u.shift(k)).sum())
    se = np.sqrt(v) / n
    return m, se, stats.t.cdf(m / se, n - 1), int(n)


def same(name, a, b, tol):
    if PACKED and tol > 0:
        tol = max(tol, 3e-3 * abs(b))
    ok = abs(a - b) <= tol
    print(f"{'ok ' if ok else 'DIFFERENT'} {name}: {a:.5g} against {b:.5g}")
    assert ok, name


def main():
    for target in ("energy", "peak"):
        ma, mi = pd.read_csv(TAB / f"{target}_mase_areas.csv", index_col=0), pd.read_csv(TAB / f"{target}_mape_india.csv", index_col=0)
        pa = pd.read_csv(TAB / f"{target}_mape_areas.csv", index_col=0)
        for h in (1, 2, 7, 14):
            for label, F in ((f"combination {l}", combination(target, l, h)) for l in ("L0", "L1", "L2", "L2star")):
                s, p = errors(target, F, h)
                same(f"{target} {label} h{h} MASE areas", np.nanmean(s[A34].to_numpy()), ma.loc[label, f"h{h}"], 1e-6)
                same(f"{target} {label} h{h} MAPE areas", np.nanmean(p[A34].to_numpy()), pa.loc[label, f"h{h}"], 1e-6)
                same(f"{target} {label} h{h} MAPE India", np.nanmean(p["India"].to_numpy()), mi.loc[label, f"h{h}"], 1e-6)
    t = pd.read_csv(TAB / "primary_tests.csv").set_index("no")
    diff = lambda A, B, h: (errors("energy", A, h)[0][A34] - errors("energy", B, h)[0][A34]).mean(axis=1)
    raw = {}
    for no, h in (("T1", 2), ("T2", 7), ("T3", 14)):
        raw[no] = hac(diff(combination("energy", "L2", h), combination("energy", "L1", h), h))
    ty = pd.read_csv(DATA / "festival_typed.csv", index_col=0, parse_dates=True).any(axis=1)
    d = diff(combination("energy", "L1", 2), combination("energy", "L0", 2), 2)
    raw["T4"] = hac(d.where(ty.reindex(d.index).astype(bool)))
    fm = geometric([forecast(f"energy_{m}_L2", 2) for m in ("chronos2", "timesfm3", "chronos3s")])
    five = [hac(diff(combination("energy", "L2", 2), B, 2)) for B in (forecast("energy_ridge_L2", 2), forecast("energy_gbm_L2", 2), fm)]
    raw["T5"] = max(five, key=lambda r: r[2])
    m, se, p, n = hac(diff(fm, forecast("energy_gbm_L2", 2), 2))
    raw["T6"] = (m, se, 2 * min(p, 1 - p), n)
    g = pd.read_csv(DATA / "source/gs_gridindia_forecast_error_daily.csv.gz", parse_dates=["date"]).drop_duplicates("date", keep="last").set_index("date")["da_energy_err_pct"].abs()
    ours = errors("energy", combination("energy", "L2", 2), 2)[1]["India"]
    raw["T7"] = hac((ours - g.reindex(ours.index)))
    for no, r in raw.items():
        same(f"{no} mean difference", r[0], t.loc[no, "difference"], 1e-6 * max(1, abs(r[0]) * 1e3))
        same(f"{no} standard error", r[1], t.loc[no, "se"], 1e-5)
        same(f"{no} p", r[2], t.loc[no, "p"], 1e-6 + 1e-3 * r[2])
        same(f"{no} days", r[3], t.loc[no, "days"], 0)
    o = sorted(raw, key=lambda k: raw[k][2]); run = 0
    for i, k in enumerate(o):
        run = max(run, min(1, (7 - i) * raw[k][2]))
        same(f"{k} p after Holm", run, t.loc[k, "p_holm"], 1e-6 + 1e-3 * run)
    later()
    january()
    print("all numbers agree" + (" (small copies of the forecasts, rounded to 0.01 %)" if PACKED else ""))


def quarter_hours():
    """The day-ahead forecast in quarter hours, put together again from its parts and scored on the raw file."""
    q = pd.read_csv(DATA / "source/gs_quarter_hours.csv.gz")
    q["block"] = q.time.str[:2].astype(int) * 4 + q.time.str[3:5].astype(int) // 15
    q = q[q.demand_met_mw > 0].drop_duplicates(["date", "block"]).pivot(index="date", columns="block", values="demand_met_mw").reindex(columns=range(96))
    q.index = pd.DatetimeIndex(q.index)
    q = q.reindex(pd.date_range(q.index[0], q.index[-1]))
    full = q.isna().sum(axis=1) <= 6
    q = q.interpolate(axis=1, limit_direction="both")[full].reindex(q.index)
    energy = pd.read_csv(DATA / "energy_GWh.csv", index_col=0, parse_dates=True)["India"].where(pd.read_csv(DATA / "energy_scored.csv", index_col=0, parse_dates=True)["India"].astype(bool))
    ratio = (q.mean(axis=1) * .024 / energy.reindex(q.index)).rolling(28, min_periods=10).median()
    f = combination("energy", "L2", 2)["India"]
    L = []
    for m in ("chronos2", "timesfm3", "chronos3s"):
        z = np.load(ROOT / f"results/ops_v1/quarter/fm_{m}_test.npz")
        L.append(pd.DataFrame(z["P"].astype(float), index=pd.DatetimeIndex(z["day"])))
    shape = np.exp(sum(L) / 3)
    e = {}
    for day in shape.index:
        if day in q.index and np.isfinite(q.loc[day]).all():
            known = ratio.get(day - pd.Timedelta(days=2), np.nan)
            x = shape.loc[day].to_numpy()
            e[day] = 100 * np.mean(np.abs(f.loc[day] * 1000 / 24 * known * x / x.mean() / q.loc[day].to_numpy() - 1))
    e = pd.Series(e).dropna()
    t = pd.read_csv(TAB / "s_quarter_tests.csv").set_index("no")
    g = pd.read_csv(DATA / "source/gs_gridindia_forecast_error_daily.csv.gz", parse_dates=["date"]).drop_duplicates("date", keep="last")
    g = g[g.measure != "peak"].set_index("date").da_demand_err_pct
    both = e.index.intersection(g.index)
    same("quarter hours, days", len(e), t.loc["Q1", "days"], 0)
    same("quarter hours, mean error", e.mean(), t.loc["Q1", "mean_first"], 2e-4)
    same("quarter hours, days with a published error", len(both), t.loc["Q3", "days"], 0)
    same("quarter hours, mean error on these days", e[both].mean(), t.loc["Q3", "mean_first"], 2e-4)
    same("quarter hours, operator on these days", g[both].mean(), t.loc["Q3", "mean_second"], 1e-6)


def official_forecasts():
    """Official forecasts of four regions, of single states and for the coming week, against the same system."""
    y = {t: actual(t) for t in ("energy", "peak")}
    q = pd.read_csv(DATA / "source/official_regions.csv.gz", parse_dates=["date"])
    t = pd.read_csv(TAB / "x_official_regions.csv").set_index(["region", "target", "system", "days"])
    for region in ("SR", "WR", "NR", "ER"):
        d = q[q.region == region]
        f, a = (d.pivot(index="date", columns="block", values=c) for c in ("day_ahead", "demand"))
        full = f.notna().all(axis=1) & a.notna().all(axis=1)
        f, a = f[full], a[full]
        e = y["energy"][region].reindex(f.index)
        good = ((a.sum(axis=1) / 4000 / e - 1).abs() <= 0.03) & (f.sum(axis=1) / a.sum(axis=1)).between(1 / 1.5, 1.5)
        for target, official in (("energy", f.sum(axis=1) / a.sum(axis=1) - 1), ("peak", f.max(axis=1) / a.max(axis=1) - 1)):
            ours = (combination(target, "L2", 2)[region] / y[target][region] - 1).reindex(f.index)[good].dropna()
            r = t.loc[region, target, "BharatLoad", "without faulty files" if region in ("NR", "ER") else "all"]
            same(f"{region}, {target}: days", len(ours), r.n, 0)
            same(f"{region}, {target}: our error", 100 * ours.abs().mean(), r.ours, 1e-3)
            same(f"{region}, {target}: official error", 100 * official[ours.index].abs().mean(), r.official, 1e-6)
    b = pd.read_csv(DATA / "source/official_states_blocks.csv.gz", parse_dates=["date"])
    c = pd.read_csv(DATA / "source/official_states_days.csv", parse_dates=["date"]).set_index(["date", "area"])
    t = pd.read_csv(TAB / "x_official_states.csv").set_index(["days", "target", "system", "area"])
    f, a, top_f, top_a = (getattr(b.groupby(["date", "area"])[k], how)().unstack() for k, how in (("day_ahead", "sum"), ("demand", "sum"), ("day_ahead", "max"), ("demand", "max")))
    charts = c[c.energy_demand.notna()]
    f, a = (x.div(4000).combine_first(charts[k].unstack()) for x, k in ((f, "energy_day_ahead"), (a, "energy_demand")))
    keep = {"all": a.notna(), "same record": (a / y["energy"].reindex(a.index)[a.columns] - 1).abs() <= .03}
    for target, official in (("energy", f / a - 1), ("peak", top_f / top_a - 1)):
        ours = (combination(target, "L2", 2) / y[target] - 1).reindex(official.index)[official.columns]
        for days, on in keep.items():
            on = on.reindex(official.index)[official.columns] & ours.notna() & official.notna()
            r = t.loc[days, target, "BharatLoad", "mean of the states"]
            same(f"states, {target}, {days}: days", int(on.to_numpy().sum()), r.n, 0)
            same(f"states, {target}, {days}: our error, mean of the states", 100 * ours.where(on).abs().mean().mean(), r.ours, 2e-3)
            same(f"states, {target}, {days}: official error", 100 * official.where(on).abs().mean().mean(), r.official, 1e-3)
    t = pd.read_csv(TAB / "x_official_states_blocks.csv").set_index("area")
    ours = (combination("energy", "L2", 2) / y["energy"] - 1).abs().mul(100)
    for s in t.index[:-1]:
        d = c.xs(s, level="area").mape_day_ahead
        d = d[(s != "Telangana") | (d.index < "2026-04-01")]
        both = ours[s].reindex(d.index).notna()
        same(f"{s}, quarter hours: official error", d[both].mean(), t.official_blocks[s], 1e-3)
        same(f"{s}, quarter hours: our error of the energy", ours[s].reindex(d.index).mean(), t.ours[s], 2e-3)
    w = pd.read_csv(DATA / "source/official_weeks.csv", parse_dates=["week"]).set_index("week")
    t = pd.read_csv(TAB / "x_official_weeks.csv")
    t = t[(t.system == "BharatLoad") & t.against.str.startswith("published")].set_index(["target", "weeks_of"])
    F = {(k, h): combination(k, "L2", h)["India"] for k in ("energy", "peak") for h in range(2, 13)}
    for target, column, top in (("energy", "energy_error", pd.Series.sum), ("peak", "peak_error", pd.Series.max)):
        e = {}
        for a in w.index[w[column].notna()]:
            lead = {5: 2, 0: 6}.get(a.dayofweek)
            days = pd.date_range(a, periods=7)
            true = {k: y[k]["India"].reindex(days) for k in y}
            if lead is None or any(v.isna().any() for v in true.values()):
                continue
            e[a] = 100 * abs(top(pd.Series([F[target, lead + i].get(x, np.nan) for i, x in enumerate(days)])) / top(true[target]) - 1)
        e = pd.Series(e)
        for tag, on in (("all weeks", e.index.dayofweek < 7), ("Saturday weeks", e.index.dayofweek == 5), ("Monday weeks", e.index.dayofweek == 0)):
            r = t.loc[target, tag]
            same(f"coming week, {target}, {tag}: weeks", on.sum(), r.n, 0)
            same(f"coming week, {target}, {tag}: our error", e[on].mean(), r.ours, 1e-3)
            same(f"coming week, {target}, {tag}: official error", w[column][e.index[on]].mean(), r.official, 1e-6)


def single_states():
    """Nine states on the last 28 days of the study, and the quarter hours of Delhi (only if DELHI_FILE names the load file)."""
    t = pd.read_csv(TAB / "s_energymap_states.csv").set_index("area").iloc[:9]
    for target in ("energy", "peak"):
        for h in (1, 2):
            e = (100 * (combination(target, "L2", h) / actual(target) - 1).abs()).loc["2026-11-27":"2026-12-24", t.index].median()
            same(f"nine states, {target}, h{h}, mean of the medians", e.mean(), t[f"ours_{target}_h{h}"].mean(), 1e-4)
            same(f"nine states, {target}, h{h}, largest difference", (e - t[f"ours_{target}_h{h}"]).abs().max(), 0, 1e-4 if not PACKED else .03)
    if "DELHI_FILE" not in os.environ:
        print("--  quarter hours of Delhi: not checked, the load file is not here")
        return
    d = pd.read_csv(os.environ["DELHI_FILE"])
    d["time"] = pd.to_datetime(d.timestamp, dayfirst=True)
    d = d[pd.to_numeric(d.load_MW, errors="coerce") > 0].drop_duplicates("time")
    d["day"], d["block"] = d.time.dt.normalize(), d.time.dt.hour * 4 + d.time.dt.minute // 15
    q = d.groupby(["day", "block"]).load_MW.mean().unstack().reindex(columns=range(96))
    q = q.reindex(pd.date_range(q.index[0], q.index[-1]))
    flat = pd.Series(q.to_numpy().ravel())
    level = flat.rolling(9, center=True, min_periods=3).median()
    flat = flat.where((flat - level).abs() < .3 * level)
    q = pd.DataFrame(flat.to_numpy().reshape(-1, 96), index=q.index)
    full = q.isna().sum(axis=1) <= 6
    q = q.interpolate(axis=1, limit_direction="both")[full].reindex(q.index)
    ratio = (q.mean(axis=1) * .024 / actual("energy")["Delhi"].reindex(q.index)).rolling(28, min_periods=10).median()
    f, e = combination("energy", "L2", 2)["Delhi"], {}
    shape = []
    for m in ("chronos2", "timesfm3", "chronos3s"):
        z = np.load(ROOT / f"results/ops_v1/quarter/delhi_{m}.npz")
        shape.append(pd.DataFrame(z["P"].astype(float), index=pd.DatetimeIndex(z["day"])))
    shape = np.exp(sum(shape) / 3)
    for day in shape.index:
        if q.loc[day].notna().all():
            x = shape.loc[day].to_numpy()
            e[day] = 100 * np.mean(np.abs(f.loc[day] * 1000 / 24 * ratio.get(day - pd.Timedelta(days=2), np.nan) * x / x.mean() / q.loc[day].to_numpy() - 1))
    e = pd.Series(e)
    k = pd.read_csv(TAB / "s_quarter_delhi_daily.csv", index_col=0, parse_dates=True)
    e = e.reindex(k.index)                                                           # the table keeps the days on which every method has a value
    t = pd.read_csv(TAB / "s_quarter_delhi.csv").set_index("days")
    same("quarter hours of Delhi, days", e.notna().sum(), t.loc["all days", "n"], 0)
    same("quarter hours of Delhi, mean error", e.mean(), t.loc["all days", "system"], 2e-3)


def later():
    """Numbers that were added after the main tests: quarter hours, rain with humidity and sunshine, all additions together, transformer, longer history, weekly energy."""
    quarter_hours()
    official_forecasts()
    single_states()
    y = actual("energy")
    big = [str(a) for a in np.load(DATA / "weather_l3.npz")["areas"]]

    def change(A, B, h, first, columns, target="energy"):
        a, b = (errors(target, X, h)[0][columns].loc[first:] for X in (A, B))
        a, b = a.where(b.notna()), b.where(a.notna())
        return 100 * (np.nansum(a.to_numpy()) / np.nansum(b.to_numpy()) - 1)
    t = pd.read_csv(TAB / "s_l3.csv")
    t = t[(t.model == "combination") & (t.period == "all")].set_index(["series", "horizon"]).change
    for h in () if PACKED else (2, 7):                                               # level L3 alone is not among the small copies
        for tag, columns in (("areas", big), ("India", ["India"])):
            same(f"rain, humidity, sunshine: change h{h} {tag}", change(combination("energy", "L3", h), combination("energy", "L2", h), h, "2024-03-01", columns), t[tag, h], 1e-3)
    t = pd.read_csv(TAB / "x_together.csv")
    t = t[(t.period == "all") & t.system.str.contains("network")].set_index(["series", "horizon"]).change

    def everything(h):
        if PACKED:
            return forecast("energy_additions_L3", h)
        four = combination("energy", "L3both", h), forecast("energy_gru-both_L2", h)
        return np.exp(.75 * np.log(four[0]) + .25 * np.log(four[1]))
    for h in (2, 7):
        for tag, columns in (("23 large areas", big), ("India", ["India"])):
            same(f"all additions: change h{h} {tag}", change(everything(h), combination("energy", "L2", h), h, "2024-07-15", columns), t[tag, h], 1e-3)
    t = pd.read_csv(TAB / "x_together_peak.csv")
    t = t[t.system.str.contains("network")].set_index(["series", "horizon"]).change
    for h in (2, 7, 14):
        if PACKED:
            peak = forecast("peak_additions_L3", h)
        else:
            peak = np.exp(.75 * np.log(combination("peak", "L3both", h)) + .25 * np.log(forecast("peak_gru-both_L2", h)))
        for tag, columns in (("23 large areas", big), ("34 areas", A34), ("India", ["India"])):
            same(f"all additions, peak: change h{h} {tag}", change(peak, combination("peak", "L2", h), h, "2024-07-15", columns, "peak"), t[tag, h], 2e-3)
    if not PACKED:                                                                   # the transformer and the models with demand from 2013 are not among the small copies
        t = pd.read_csv(TAB / "x_transformer.csv").set_index(["series", "system", "horizon"])
        u = pd.read_csv(TAB / "x_long_history.csv")
        u = u[(u.model == "combination") & (u["days"] == "all days")].set_index(["series", "horizon"]).change
        for h in (2, 7):
            main_, net = combination("energy", "L2", h), forecast("energy_attention_L2", h)
            four = np.exp(.75 * np.log(main_) + .25 * np.log(net))
            fm = geometric([forecast(f"energy_{m}_L2", h) for m in ("chronos2", "timesfm3", "chronos3s")])
            old = geometric([forecast("energy_ridge-long_L2", h), forecast("energy_gbm-long_L2", h), fm])
            for tag, columns in (("34 areas", A34), ("India", ["India"])):
                same(f"transformer: MASE h{h} {tag}", np.nanmean(errors("energy", net, h)[0][columns].to_numpy()), t.MASE[tag, "transformer", h], 1e-6)
                same(f"transformer as fourth member: change h{h} {tag}", change(four, main_, h, FIRST, columns), t.change[tag, "with the transformer", h], 1e-3)
                same(f"demand from 2013: change h{h} {tag}", change(old, main_, h, FIRST, columns), u[{"34 areas": "areas"}.get(tag, tag), h], 1e-3)
    g = pd.read_csv(DATA / "source/gs_gridindia_forecast_error_daily.csv.gz", parse_dates=["date"]).drop_duplicates("date", keep="last").set_index("date").da_energy_err_pct
    e = errors("energy", everything(2), 2)[1]["India"].loc["2024-07-15":].dropna()
    e = e[e.index.isin(g.index)]
    t = pd.read_csv(TAB / "x_together_operator.csv").set_index("system")
    k = [i for i in t.index if "network" in i][0]
    same("all additions: days with a published error", len(e), t.loc[k, "days"], 0)
    same("all additions: error for India on these days", e.mean(), t.loc[k, "mean"], 1e-4)
    same("operator on the same days", g[e.index].mean(), t.loc["operator, published", "mean"], 1e-6)
    parts = [combination("energy", "L2", h) for h in range(8, 15)]
    monday = [d for d in pd.date_range(FIRST, LAST, freq="W-MON") if d + pd.Timedelta(days=6) <= LAST]
    w = pd.DataFrame({d: 100 * (sum(parts[i].loc[d + pd.Timedelta(days=i)] for i in range(7)) / sum(y.loc[d + pd.Timedelta(days=i)] for i in range(7)) - 1).abs() for d in monday}).T
    t = pd.read_csv(TAB / "s_weekly.csv")
    t = t[t.system == "combination L2"].set_index("series").MAPE
    same("energy of a week, areas", w[A34].mean().mean(), t["34 areas"], 1e-4)
    same("energy of a week, India", w["India"].mean(), t["India"], 1e-4)


def january():
    """Numbers that were added in January 2027: evening forecast, peak against two other projects, yearly energy of the Ministry of Power, newer foundation models, checked festival calendar."""
    z = np.load(SMALL / "evening_h2.npz")
    days, t = pd.DatetimeIndex(z["origin"].astype("datetime64[D]")) + pd.Timedelta(days=2), pd.read_csv(TAB / "x_evening.csv").set_index(["target", "model", "series"])
    evening = {k: pd.DataFrame(np.exp(z[k].astype(float)), index=days, columns=[str(x) for x in z["series"]]) for k in ("energy", "peak")}
    groups = (("34 areas", A34), ("India", ["India"]))
    for target in ("energy", "peak"):
        a, q = errors(target, evening[target], 2)
        for tag, columns in groups:
            same(f"evening forecast, {target}, {tag}: MASE", np.nanmean(a[columns].to_numpy()), t.MASE_evening[target, "combination", tag], 1e-5)
            same(f"evening forecast, {target}, {tag}: MAPE", np.nanmean(q[columns].to_numpy()), t.MAPE_evening[target, "combination", tag], 1e-4)
    t = pd.read_csv(TAB / "s_peak_projects.csv").set_index("area")
    for name, F in (("ours", combination("peak", "L2", 2)), ("evening", evening["peak"])):
        q = errors("peak", F, 2)[1]
        for n, first, last in ((32, "2026-01-03", "2026-12-24"), (13, "2026-01-01", "2026-12-22")):
            c = t[f"{name}_{n}"].dropna()
            same(f"peak of {n} states in 2026, {name}", q.loc[first:last, list(c.index)].mean().mean(), c.mean(), 1e-4)
            same(f"peak of {n} states in 2026, number of states", len(c), n, 0)
    o, t, y = pd.read_csv(DATA / "source/official_yearly_energy.csv", index_col=0), pd.read_csv(TAB / "s_official_years.csv").set_index("area"), pd.read_csv(DATA / "energy_GWh.csv", index_col=0, parse_dates=True)
    for year, first, last in (("2022-23", "2022-04-01", "2023-03-31"), ("2024-25", "2024-04-01", "2025-03-31")):
        for a in ("India", "Uttar Pradesh" if "Uttar Pradesh" in y else "UP", "Sikkim"):
            v = y.loc[first:last, a].reindex(pd.date_range(first, last))
            same(f"energy of {year} against the ministry, {a}", 100 * (v.fillna(v.mean()).sum() / o.loc[a, year] - 1), t.loc[a, year], 1e-3)
    there = lambda f: (SMALL if PACKED else PRED).joinpath(f + ".npz").exists()
    single = pd.read_csv(TAB / "n_single.csv").set_index(["target", "series", "model"])
    swap = pd.read_csv(TAB / "n_changes.csv").set_index(["target", "series", "horizon", "variant"]).change
    for target in ("energy", "peak"):
        old = {m: forecast(f"{target}_{m}_L2", 2) for m in ("ridge", "gbm", "chronos2", "timesfm3", "chronos3s")}
        three = geometric([old[m] for m in ("chronos2", "timesfm3", "chronos3s")])
        ours = errors(target, geometric([old["ridge"], old["gbm"], three]), 2)[0]
        for m in ("toto2_4m", "toto2_22m", "toto2_313m", "t0gamma", "timestral", "tirex2"):
            if not there(f"{target}_{m}_L2"):
                continue
            F = forecast(f"{target}_{m}_L2", 2)
            a, q = errors(target, F, 2)
            four = errors(target, geometric([old["ridge"], old["gbm"], np.exp((3 * np.log(three) + np.log(F)) / 4)]), 2)[0]
            for tag, columns in groups:
                same(f"{m}, {target}, {tag}: MASE", np.nanmean(a[columns].to_numpy()), single.loc[(target, tag, m), "MASE h2"], 1e-5)
                same(f"{m}, {target}, {tag}: MAPE", np.nanmean(q[columns].to_numpy()), single.loc[(target, tag, m), "MAPE h2"], 1e-4)
                u, v = four[columns], ours[columns].where(four[columns].notna())
                d = 100 * (np.nansum(u.where(v.notna()).to_numpy()) / np.nansum(v.to_numpy()) - 1)
                assert abs(d - swap[target, tag, 2, f"{m} as fourth member of FM"]) < (0.03 if PACKED else 1e-3), (m, target, tag, d)
                print(f"ok  {m} as fourth member, {target}, {tag}: change {d:.3f}")
    if there("energy_toto2_1b_L2"):                                                     # from every fourth day
        a, q = errors("energy", forecast("energy_toto2_1b_L2", 2), 2)
        t = pd.read_csv(TAB / "n_subset.csv").set_index(["target", "series", "horizon", "model"])
        ours = errors("energy", combination("energy", "L2", 2), 2)[0]
        for tag, columns in groups:
            same(f"toto2_1b, energy, {tag}: MASE", np.nanmean(a[columns].to_numpy()), t.MASE["energy", tag, 2, "toto2_1b"], 1e-5)
            same(f"toto2_1b, energy, {tag}: MAPE", np.nanmean(q[columns].to_numpy()), t.MAPE["energy", tag, 2, "toto2_1b"], 1e-4)
            same(f"BharatLoad on the days of toto2_1b, {tag}: MASE", np.nanmean(ours[columns].where(a[columns].notna()).to_numpy()), t.MASE["energy", tag, 2, "system"], 1e-5)
    # more weather models: BharatLoad with the mean of several temperature forecasts
    big = [str(a) for a in np.load(DATA / "weather_l3.npz")["areas"]]
    t = pd.read_csv(TAB / "x_more_weather.csv")
    t = t[t.model == "combination"].set_index(["first", "input", "horizon", "series"])
    for k, name, first in (("five", "five models", "2024-07-15"), ("aifs", "with AIFS", "2025-08-01")):
        for h in (2, 7):
            def system(w):
                if (SMALL / f"energy_weather-{w}_L2.npz").exists() and PACKED:
                    return forecast(f"energy_weather-{w}_L2", h)
                f = {m: forecast(f"energy_{m}_L2", h) for m in ("ridge", "chronos2", "timesfm3", "chronos3s", f"shift-w-{w}", f"gbm-w-{w}")}
                return geometric([f["ridge"] * f[f"shift-w-{w}"], geometric([f[m] for m in ("chronos2", "timesfm3", "chronos3s")]) * f[f"shift-w-{w}"], f[f"gbm-w-{w}"]])
            (a, q), (b, _) = errors("energy", system(k), h), errors("energy", system("both"), h)
            for tag, columns in (("areas", big), ("India", ["India"])):
                u, v = a.loc[first:, columns].to_numpy(), b.loc[first:, columns].to_numpy()
                r = t.loc[first, name, h, tag]
                same(f"{name}, {tag}, h{h}: error", np.nanmean(q.loc[first:, columns].to_numpy()), r.MAPE, 1e-4)
                d = 100 * (np.nanmean(u) / np.nanmean(v) - 1)
                assert abs(d - r.change) < (0.1 if PACKED else 2e-2), (name, tag, h, d, r.change)
                print(f"ok  {name}, {tag}, h{h}: change {d:.3f} against {r.change:.3f}")
    # checked calendar: the flags of every area are made again here from the two lists of dates
    typed = pd.read_csv(DATA / "festival_typed.csv", index_col=0, parse_dates=True)
    dates, fix = pd.read_csv(DATA / "festival_dates.csv", parse_dates=["date"]), pd.read_csv(DATA / "festival_corrections.csv", parse_dates=["old", "new"])
    parts = {}
    for c in typed.columns:
        cut = max(c.rfind("+"), c.rfind("-"))
        parts[c] = (c[:cut], int(c[cut:])) if cut > 0 else (c, 0)
    t = pd.read_csv(TAB / "x_festival_check.csv").set_index(["what", "model", "horizon", "series", "days"])
    members = ("ridge", "gbm", "chronos2", "timesfm3", "chronos3s")
    get = lambda level, h: (lambda f: geometric([f["ridge"], f["gbm"], geometric([f[m] for m in members[2:]])]))({m: forecast(f"energy_{m}_{level}", h) for m in members})
    # AIFS in the system with all additions, from the stored forecasts of both versions
    full = pd.read_csv(TAB / "x_aifs_full.csv")
    full = full[full.new_input == "all members"].set_index(["target", "horizon", "series"])
    for target in ("energy", "peak"):
        for h in (2, 7):
            def stored(name):
                z = np.load(SMALL / f"{name}.npz"); k = z["step"][:, :, h - 1]
                return pd.DataFrame(np.exp(np.where(k == -32768, np.nan, z["ref"].astype(float) + k * 1e-4)), index=pd.DatetimeIndex(z["origin"].astype("datetime64[D]")) + pd.Timedelta(days=h), columns=[str(s) for s in z["series"]])
            old_ = stored(f"{target}_additions_L3")
            if target == "energy":
                old_ = old_ * (get("L2fest", h) / get("L2", h)) ** .75
            (a, q), (b, _) = errors(target, stored(f"{target}_additions-aifs_L3"), h), errors(target, old_, h)
            for tag, columns in (("23 areas", big), ("India", ["India"])):
                u, v, r = a.loc["2025-08-01":, columns].to_numpy(), b.loc["2025-08-01":, columns].to_numpy(), full.loc[target, h, tag]
                same(f"all additions with AIFS, {target}, {tag}, h{h}: error", np.nanmean(q.loc["2025-08-01":, columns].to_numpy()), r.MAPE_three, 2e-3)
                d = 100 * (np.nanmean(u) / np.nanmean(v) - 1)
                assert abs(d - r.change) < 0.1, (target, tag, h, d, r.change)
                print(f"ok  all additions with AIFS, {target}, {tag}, h{h}: change {d:.3f} against {r.change:.3f}")
    for h in (2, 7):
        a, b = (errors("energy", get(level, h), h)[0][A34] for level in ("L2fest", "L2"))
        festival = pd.DataFrame(False, index=a.index, columns=A34)
        for s in A34:
            mine = fix[[x.startswith("all") and s not in [k.strip() for k in x[8:].split(";")] or s in [k.strip() for k in x.split(";")] for x in fix.areas]]
            for c, (family, k) in parts.items():
                d = list(dates[dates.family == family].date)
                new = [dict(zip(mine[mine.family == family].old, mine[mine.family == family].new)).get(x, x) for x in d]
                festival.loc[festival.index.isin(pd.DatetimeIndex(d + new) + pd.Timedelta(days=k)), s] = True
        for tag, on in (("all days", festival | True), ("festival days", festival), ("other days", ~festival)):
            u, v = a.where(on).to_numpy(), b.where(on).to_numpy()
            d, r = 100 * (np.nansum(u) / np.nansum(v) - 1), t.change["all changes", "system", h, "34 areas", tag]
            assert abs(d - r) < (0.05 if PACKED else 1e-3), (h, tag, d, r)
            print(f"ok  checked calendar, {tag}, h{h}: change {d:.3f} against {r:.3f}")


if __name__ == "__main__":
    main()

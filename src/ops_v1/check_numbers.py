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
    single_states()
    y = actual("energy")
    big = [str(a) for a in np.load(DATA / "weather_l3.npz")["areas"]]

    def change(A, B, h, first, columns):
        a, b = (errors("energy", X, h)[0][columns].loc[first:] for X in (A, B))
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


if __name__ == "__main__":
    main()

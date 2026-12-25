"""Second, independent computation of the main numbers. It shares no code with analysis.py, combine.py or primary.py:
only the published CSV files and the forecast files are read, and everything is done day by day in pandas.

python check_numbers.py      compares with results/ops_v1/tables and stops at the first difference
"""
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


def forecast(name, h):
    """Forecasts of one file for horizon h as a table target day x series, in GWh or MW."""
    z = np.load(PRED / f"{name}.npz")
    days = pd.DatetimeIndex(z["origin"].astype("datetime64[D]")) + pd.Timedelta(days=h)
    return pd.DataFrame(np.exp(z["P"][:, :, h - 1].astype(float)), index=days, columns=[str(s) for s in z["series"]])


def geometric(parts):
    return np.exp(sum(np.log(p) for p in parts) / len(parts))


def combination(target, level, h):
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
                same(f"{target} {label} h{h} MASE areas", np.nanmean(s[A34].to_numpy()), ma.loc[label, f"h{h}"], 6e-5)
                same(f"{target} {label} h{h} MAPE areas", np.nanmean(p[A34].to_numpy()), pa.loc[label, f"h{h}"], 6e-5)
                same(f"{target} {label} h{h} MAPE India", np.nanmean(p["India"].to_numpy()), mi.loc[label, f"h{h}"], 6e-5)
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
    print("all numbers agree")


if __name__ == "__main__":
    main()

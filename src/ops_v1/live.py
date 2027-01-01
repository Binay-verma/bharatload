"""The live forecast: 14 days after the last published day, for all 40 series, energy and peak.

python live.py prepare FOLDER   only without a GPU: reads the foundation-model files of the latest origins (fm_gpu.py with LAST_ORIGINS=380) and
                       writes them in the layout of the back-test; run it with OPS_RESULTS set to a scratch folder that holds the ridge and LightGBM files
python live.py write   takes the last origin of every back-test file at level L2 and writes
                       data/ops_v1/live/live_forecast_<origin>.csv (median, 10 % and 90 % points)
python live.py score PANEL_ENERGY.csv PANEL_PEAK.csv   compares it with values published later (same layout as energy_GWh.csv)
python live.py week    the days from 25 to 31 December 2026, before the registered test begins: this forecast and the daily forecasts made since then (daily.py)
                       -> results/ops_v1/tables/s_live_week.csv
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import analysis as A
import combine as K
import context
import core
import run_local as R

OUT = core.DATA / "live"
UNIT = {"energy": "GWh", "peak": "MW"}


def prepare(folder):
    from fm_effects import SMALL, target_effects, unpack_forecast
    for target in ("energy", "peak"):
        files = {m: Path(folder) / f"{target}_{m}_L2.npz" for m in SMALL}
        if not all(f.exists() for f in files.values()):
            print("not complete:", target); continue
        C = context.Context(target)
        org = R.origins(C)
        k = len(np.load(files[SMALL[0]])["M"])
        first = (len(org) - k) // R.EVERY * R.EVERY                 # the effects are fitted once per block of 28 origins, counted from the first origin
        fx = target_effects(C, org[first:], "L2", modes=["forecast"])["forecast"][-k:]
        for m, f in files.items():
            M, _ = unpack_forecast(dict(np.load(f)))
            P = np.full((len(org), len(C.names), core.H), np.nan)
            P[-k:] = M + fx
            R.save(f"{target}_{m}_L2", C, org, P)


def write():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for target in ("energy", "peak"):
        C = context.Context(target)
        org = R.origins(C)
        F = A.Frame(C, org)
        P = K.combination(target, "L2")
        dec = A.error_deciles_at(F, P, len(org) - 1)
        last = C.idx[org[-1]]
        for j, s in enumerate(C.names):
            for h in range(1, core.H + 1):
                m = P[-1, j, h - 1]
                q = np.exp(m + dec[j, h - 1])
                rows.append(dict(origin=last.date(), target_date=(last + pd.Timedelta(days=h)).date(), horizon=h, quantity=target, unit=UNIT[target],
                                 area=s, forecast=round(float(np.exp(m)), 2), low10=round(float(q[0]), 2), median=round(float(q[4]), 2),
                                 high90=round(float(q[8]), 2)))
    d = pd.DataFrame(rows)
    f = OUT / f"live_forecast_{rows[0]['origin']}.csv"
    d.to_csv(f, index=False)
    print(f.name, d.shape, "sha256", hashlib.sha256(f.read_bytes()).hexdigest())
    print(d[(d.area == "India")].drop(columns=["origin", "area"]).to_string(index=False))
    return d


def score(energy_csv, peak_csv):
    f = sorted(OUT.glob("live_forecast_*.csv"))[-1]
    d = pd.read_csv(f, parse_dates=["target_date"])
    actual = {"energy": pd.read_csv(energy_csv, index_col=0, parse_dates=True), "peak": pd.read_csv(peak_csv, index_col=0, parse_dates=True)}
    d["actual"] = [actual[q][a].get(t, np.nan) for q, a, t in zip(d.quantity, d.area, d.target_date)]
    d["ape"] = 100 * (d.forecast / d.actual - 1).abs()
    d["inside"] = ((d.actual >= d.low10) & (d.actual <= d.high90)).where(d.actual.notna())
    d.to_csv(OUT / f.name.replace("live_forecast", "live_score"), index=False)
    g = d[d.actual.notna()]
    print(g.groupby(["quantity", "horizon"]).agg(series=("ape", "size"), mape=("ape", "mean"), inside80=("inside", "mean")).round(2).to_string())
    print(g[g.area == "India"][["quantity", "target_date", "forecast", "low10", "high90", "actual", "ape"]].round(2).to_string(index=False))


def week(first="2026-12-25", last="2026-12-31"):
    """Forecasts for the days between the end of the study and the registered test, against the published values and against the same weekday of the last known week."""
    D = core.ROOT / "data/ops_v1_daily"
    f = [pd.read_csv(OUT / "live_forecast_2026-12-24.csv").assign(made="2026-12-26 02:14:00+05:30")] + [pd.read_csv(x) for x in sorted(D.glob("forecast_*.csv")) if x.stem[-10:] > "2026-12-24"]
    d = pd.concat(f)
    d = d[(d.target_date >= first) & (d.target_date <= last)].copy()
    Y = {}
    for t, u in UNIT.items():
        new = pd.read_csv(D / f"new_{t}_input.csv", index_col=0).where(pd.read_csv(D / f"new_{t}_scored.csv", index_col=0).astype(bool))
        Y[t] = pd.concat([pd.read_csv(core.DATA / f"{t}_{u}.csv", index_col=0), new])
    back = lambda day: str((pd.Timestamp(day) - pd.Timedelta(days=7)).date())
    d["actual"] = [Y[q].at[t, a] for q, a, t in zip(d.quantity, d.area, d.target_date)]
    d["week_ago"] = [Y[q].at[back(t), a] for q, a, t in zip(d.quantity, d.area, d.target_date)]                 # known on the day of the forecast for horizons up to 7
    d["error"], d["naive"] = 100 * (d.forecast / d.actual - 1).abs(), 100 * (d.week_ago / d.actual - 1).abs()
    d["inside"] = ((d.actual >= d.low10) & (d.actual <= d.high90)).where(d.actual.notna())
    d["before_the_day"] = pd.to_datetime(d.made) < pd.to_datetime(d.target_date).dt.tz_localize("Asia/Kolkata")
    rows = []
    for q in UNIT:
        for tag, x in (("forecast of 24 December, 1 to 7 days ahead", d[(d.origin == "2026-12-24") & (d.horizon <= 7)]), *((f"daily forecasts, {h} day{'s' if h > 1 else ''} ahead", d[d.horizon == h]) for h in (1, 2, 3))):
            x = x[x.quantity == q]
            for name, on in (("34 areas", x.area.isin(core.ALL34)), ("India", x.area == "India")):
                g = x[on & x.actual.notna()]
                rows.append(dict(quantity=q, forecasts=tag, series=name, days=g.target_date.nunique(), values=len(g), error=g.error.mean(), week_ago=g.naive.mean(), inside=100 * g.inside.astype(float).mean(), days_made_before=int(g[g.before_the_day].target_date.nunique())))
    t = pd.DataFrame(rows)
    t.to_csv(core.RESULTS / "tables/s_live_week.csv", index=False)
    print(t.round(2).to_string())


if __name__ == "__main__":
    {"prepare": prepare, "write": write, "score": score, "week": week}[sys.argv[1]](*sys.argv[2:])

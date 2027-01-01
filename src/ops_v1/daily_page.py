"""Page with the newest daily forecast and the errors so far: data/ops_v1_daily/README.md, shown by GitHub with the folder. It only reads the files of daily.py and changes none of them.

python daily_page.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

import core

OUT = Path(os.environ.get("OPS_DAILY", core.ROOT / "data/ops_v1_daily"))
TEST = ("2027-01-01", "2027-06-30")                                            # target days of the registered test


def day(x):
    return pd.Timestamp(x).strftime("%a, %d %b %Y").replace(", 0", ", ")


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])


def main():
    files = sorted(OUT.glob("forecast_*.csv"))
    d = pd.read_csv(files[-1])
    made = pd.Timestamp(d.made.iloc[0])
    i = d[d.area == "India"].pivot(index="target_date", columns="quantity", values=["forecast", "low10", "high90"])
    rows = [[day(t), f"{r['forecast', 'energy']:,.0f}", f"{r['low10', 'energy']:,.0f} to {r['high90', 'energy']:,.0f}", f"{r['forecast', 'peak'] / 1000:,.1f}", f"{r['low10', 'peak'] / 1000:,.1f} to {r['high90', 'peak'] / 1000:,.1f}"] for t, r in i.iterrows()]
    text = ["# Daily forecasts of BharatLoad", "This page is written by the daily job after every new report.",
            f"Last day with known demand: {day(d.origin.iloc[0])}. Forecast made on {day(made)} at {made.strftime('%H:%M')} Indian time. All 40 series are in `{files[-1].name}`.",
            "## India, next 14 days", table(["Day", "Energy, GWh", "80 % range", "Daily peak, GW", "80 % range"], rows)]
    s = pd.read_csv(OUT / "scores.csv", parse_dates=["target_date"])
    s["ape"] = s.error_pct.abs()
    rows = []
    for h, g in s.groupby("horizon"):
        r = [str(h), str(g.target_date.nunique())]
        for q in ("energy", "peak"):
            x = g[g.quantity == q]
            a = x[x.area.isin(core.ALL34)]
            r += [f"{x[x.area == 'India'].ape.mean():.1f}", f"{a.groupby('area').ape.mean().mean():.1f}", f"{100 * a.inside.mean():.0f}"]
        rows.append(r)
    last = s.target_date.max()
    text += ["## Errors so far", f"Mean absolute percentage error on the days from {day(s.target_date.min())} to {day(last)}. Two days ahead is the day-ahead forecast. Single weeks say little; in the back-test of four years the day-ahead error was 1.4 % for the energy of India and 4.0 % over the areas.",
             table(["Days ahead", "Days scored", "Energy: India", "Energy: 34 areas", "Areas inside the 80 % range, %", "Peak: India", "Peak: 34 areas", "Areas inside the 80 % range, %"], rows)]
    f = pd.concat([pd.read_csv(x, usecols=["target_date", "horizon", "area", "quantity", "made"]) for x in files])
    f = f[(f.area == "India") & (f.quantity == "energy") & (f.horizon == 2) & (f.target_date >= TEST[0]) & (f.target_date <= TEST[1])]
    ok = pd.to_datetime(f.made) < pd.to_datetime(f.target_date).dt.tz_localize("Asia/Kolkata")
    text += ["## Registered test", f"The test uses the target days from 1 January to 30 June 2027 (rules: [PROSPECTIVE_2027.md](../../docs/ops_v1/PROSPECTIVE_2027.md), registration: <https://osf.io/ts653>). So far {len(f)} of its 181 days have a day-ahead forecast, {int(ok.sum())} of them made before the day began. "
             "At least 120 are needed. The test is made once, after the last day."]
    (OUT / "README.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")
    print("page written:", OUT / "README.md")


if __name__ == "__main__":
    main()

"""The test on days that nobody knew when the models were fixed: rules in docs/ops_v1/PROSPECTIVE_2027.md

python prospective.py run       the three tests and the coverage from data/ops_v1_daily/scores.csv   -> data/ops_v1_daily/prospective_2027.csv
python prospective.py power     the same three tests on every window of the same length in the back-test -> results/ops_v1/tables/s_prospective_power.csv

Written before the first target day of the test (1 January 2027).
"""
import os
import sys

import numpy as np
import pandas as pd

import analysis as A
import combine as K
import context
import core
import run_local as R

FIRST, LAST = pd.Timestamp(os.environ.get("TEST_FIRST", "2027-01-01")), pd.Timestamp(os.environ.get("TEST_LAST", "2027-06-30"))        # other days only to try out the script
LEAST = 120                                                                  # fewer valid days: no test, only a description
H = 2


def three(india, operator, energy, energy_naive, peak, peak_naive):
    """One value per target day for each comparison (missing days as nan). Returns the three one-sided tests with Holm's correction."""
    rows = []
    for no, text, a, b in (("P1", "India, energy: BharatLoad against the published error of Grid-India", india, operator),
                           ("P2", "34 areas, energy: BharatLoad against the same weekday of last week", energy, energy_naive),
                           ("P3", "34 areas, peak: BharatLoad against the same weekday of last week", peak, peak_naive)):
        a, b = np.asarray(a, float), np.asarray(b, float)
        on = np.isfinite(a) & np.isfinite(b)
        if on.sum() < LEAST:
            rows.append(dict(no=no, comparison=text, days=int(on.sum()))); continue
        r = A.test_series(np.where(on, a - b, np.nan))
        rows.append(dict(no=no, comparison=text, days=r["days"], ours=a[on].mean(), other=b[on].mean(), change_pct=100 * (a[on].mean() / b[on].mean() - 1), t=r["t"], p=r["p"]))
    d = pd.DataFrame(rows)
    if "p" in d and d.p.notna().all():
        d["p_holm"] = A.holm(d.p)
        d["confirmed"] = d.p_holm < .05
    return d


def scales(target):
    """Scale of every area: mean absolute weekly difference known on the last day of the study."""
    C = context.Context(target)
    return pd.Series({s: float(core.mase_scale(C.Yact[s], np.array([C.n - 1]))[0]) for s in core.ALL34})


def run():
    import daily as D
    d = pd.read_csv(D.OUT / "scores.csv", parse_dates=["origin", "target_date"])
    made = pd.to_datetime(d.made, utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    d = d[(d.horizon == H) & d.target_date.between(FIRST, LAST) & (made < d.target_date)]      # made before the target day began
    if d.empty:
        print("no target day of the test has been scored yet"); return
    days = pd.date_range(FIRST, LAST)
    g = pd.read_csv(D.OUT / "operator_errors.csv", parse_dates=["date"]).drop_duplicates("date", keep="last").set_index("date").da_energy_err_pct.abs()
    out = {}
    for t in D.UNIT:
        y = D.panel(t).where(D.panel(t, "scored").astype(bool))
        naive = D.panel(t).shift(7).reindex(days)                             # the same weekday one week before is known two days ahead
        x = d[d.quantity == t].pivot(index="target_date", columns="area", values="forecast").reindex(days)
        s = scales(t)
        ok = x[core.ALL34].notna()
        ours, other = [((v[core.ALL34] - y[core.ALL34].reindex(days)).abs() / s).where(ok) for v in (x, naive)]
        out[t] = ours.mean(axis=1), other.mean(axis=1)
        out[t + " India"] = (100 * (x["India"] / y["India"].reindex(days) - 1).abs())
    r = three(out["energy India"], g.reindex(days), *out["energy"], *out["peak"])
    r.round(4).to_csv(D.OUT / "prospective_2027.csv", index=False)
    print(r.round(4).to_string(index=False))
    a = d[d.area.isin(core.ALL34)]
    print("inside the 80 % range, %:", (100 * a.groupby("quantity").inside.mean()).round(1).to_dict(), "| target days with a valid forecast:", d.target_date.nunique(), "of", len(days))


def power():
    """How often the three tests would have been significant in the back-test, for windows as long as the new test."""
    from primary import operator_error
    n = len(pd.date_range(FIRST, LAST))
    v = {}
    for t in ("energy", "peak"):
        C = context.Context(t); F = A.Frame(C, R.origins(C))
        P, N = K.combination(t, "L2"), K.load(t, "naive", "L0")
        day = pd.DatetimeIndex(F.date[:, H - 1])
        with np.errstate(all="ignore"):
            v[t], v[t + " naive"] = [pd.Series(np.nanmean(F.scaled(p)[:, :34, H - 1], axis=1), index=day) for p in (P, N)]
        if t == "energy":
            v["India"], v["operator"] = pd.Series(F.pct(P)[:, 39, H - 1], index=day), pd.Series(operator_error(F), index=day)
    v = pd.DataFrame({k: s[~s.index.duplicated()] for k, s in v.items()}).loc["2023-01-01":"2026-12-24"]
    rows = []
    for a in pd.date_range("2023-01-01", "2026-12-24", freq="MS"):
        w = v.loc[a:a + pd.Timedelta(days=n - 1)]
        if len(w) == n:
            r = three(w.India, w.operator, w.energy, w["energy naive"], w.peak, w["peak naive"])
            for x in r.itertuples():
                rows.append(dict(first=a.date(), no=x.no, days=x.days, change_pct=getattr(x, "change_pct", np.nan), p=getattr(x, "p", np.nan)))
    d = pd.DataFrame(rows).dropna()
    d.to_csv(core.RESULTS / "tables/s_prospective_power.csv", index=False)
    print(d.groupby("no").agg(windows=("p", "size"), significant=("p", lambda p: 100 * (p < .05).mean()), strict=("p", lambda p: 100 * (p < .05 / 3).mean()), least=("change_pct", "min"), most=("change_pct", "max")).round(2).to_string())


if __name__ == "__main__":
    dict(run=run, power=power)[sys.argv[1]]()

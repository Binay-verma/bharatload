"""The seven primary tests of the protocol and the main accuracy tables.

This file was committed before any forecast for a day after 2022 was scored. Usage: python primary.py
Writes results/ops_v1/tables/*.csv
"""
import numpy as np
import pandas as pd

import analysis as A
import combine as K
import context
import core
import run_local as R

OUT = core.ROOT / "results/ops_v1/tables"
INDIA = slice(39, 40)
REGIONS = slice(34, 39)


def operator_error(F, h=2):
    """Grid-India's published day-ahead energy error (absolute, %), lined up with our horizon-2 target days."""
    g = pd.read_csv(core.DATA / "source/gs_gridindia_forecast_error_daily.csv.gz", parse_dates=["date"])
    g = g.drop_duplicates("date", keep="last").set_index("date")["da_energy_err_pct"].abs()
    return g.reindex(pd.DatetimeIndex(F.date[:, h - 1])).to_numpy()


def primary(F):
    c = {l: K.combination("energy", l) for l in ("L0", "L1", "L2")}
    ridge, gbm, fm = K.load("energy", "ridge", "L2"), K.load("energy", "gbm", "L2"), K.fm("energy", "L2")
    rows = []

    def add(no, text, A_, B_, h, side="less", mask=None):
        r = A.test(F, A_, B_, h, side, mask=mask)
        ch = A.rel_ci(F, A_, B_, h, mask=mask)
        rows.append(dict(no=no, statement=text, horizon=h, days=r["days"], difference=r["mean"], se=r["se"], t=r["t"], p=r["p"],
                         change_pct=ch[0], low=ch[1], high=ch[2]))
    add("T1", "weather forecasts help (combination L2 against L1)", c["L2"], c["L1"], 2)
    add("T2", "weather forecasts help (combination L2 against L1)", c["L2"], c["L1"], 7)
    add("T3", "weather forecasts help (combination L2 against L1)", c["L2"], c["L1"], 14)
    add("T4", "the festival calendar helps on festival days (combination L1 against L0)", c["L1"], c["L0"], 2, mask=F.festival)
    member = [(n, A.test(F, c["L2"], m, 2)) for n, m in (("ridge", ridge), ("LightGBM", gbm), ("FM", fm))]
    worst = max(member, key=lambda x: x[1]["p"])
    add("T5", f"the combination beats each member (closest: {worst[0]})", c["L2"], dict(ridge=ridge, LightGBM=gbm, FM=fm)[worst[0]], 2)
    add("T6", "FM and LightGBM differ (FM L2 against LightGBM L2)", fm, gbm, 2, side="two")
    ours = F.pct(c["L2"])[:, 39, 1]
    op = operator_error(F)
    both = np.isfinite(ours) & np.isfinite(op)
    r = A.test_series(np.where(both, ours - op, np.nan))
    n = both.sum(); rng = np.random.default_rng(0); a, b = ours[both], op[both]
    ix = (rng.integers(0, n - 27, (5000, int(np.ceil(n / 28))))[:, :, None] + np.arange(28)).reshape(5000, -1)[:, :n]
    q = np.percentile(a[ix].sum(1) / b[ix].sum(1) - 1, [2.5, 97.5]) * 100
    rows.append(dict(no="T7", statement="all-India energy: the combination L2 beats Grid-India's published day-ahead error", horizon=2, days=r["days"],
                     difference=r["mean"], se=r["se"], t=r["t"], p=r["p"], change_pct=100 * (a.mean() / b.mean() - 1), low=q[0], high=q[1]))
    d = pd.DataFrame(rows)
    d["p_holm"] = A.holm(d.p)
    d["confirmed"] = d.p_holm < 0.05
    return d, pd.DataFrame([dict(member=n, **r) for n, r in member]), dict(days=int(n), ours=a.mean(), operator=b.mean(), ours_median=np.median(a),
                                                                            operator_median=np.median(b), closer=float((a < b).mean()))


def all_forecasts(target):
    """Every arm that is on disk, in the order of the main table."""
    out = {}
    for m, l in (("naive", "L0"), ("yesterday", "L0"), ("ets", "L0")):
        out[f"{m} {l}"] = K.load(target, m, l)
    for l in ("L0", "L1", "L2", "L2star"):
        for m in ("ridge", "gbm", "gru") + K.SMALL:
            try:
                out[f"{m} {l}"] = K.load(target, m, l)
            except FileNotFoundError:
                pass
        try:
            out[f"FM {l}"] = K.fm(target, l)
            out[f"combination {l}"] = K.combination(target, l)
        except FileNotFoundError:
            pass
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for target in ("energy", "peak"):
        C = context.Context(target)
        F = A.Frame(C, R.origins(C))
        P = all_forecasts(target)
        hs = list(range(1, 15))
        for what, name in (("scaled", "mase"), ("pct", "mape")):
            for s, tag in ((slice(0, 34), "areas"), (REGIONS, "regions"), (INDIA, "india")):
                A.table(F, P, hs, s, what).round(4).to_csv(OUT / f"{target}_{name}_{tag}.csv")
        for h in (1, 2, 7, 14):
            for what, name in (("scaled", "mase"), ("pct", "mape")):
                pd.DataFrame({k: np.nanmean(getattr(F, what)(p)[:, :, h - 1], 0) for k, p in P.items()}, index=C.names).round(4).to_csv(
                    OUT / f"{target}_{name}_by_series_h{h}.csv")
        if target == "energy":
            t, m, o = primary(F)
            t.to_csv(OUT / "primary_tests.csv", index=False); m.to_csv(OUT / "primary_T5_members.csv", index=False)
            pd.Series(o).to_csv(OUT / "primary_T7_operator.csv")
            print(t.round(4).to_string()); print(m.round(4).to_string()); print(o)


if __name__ == "__main__":
    main()

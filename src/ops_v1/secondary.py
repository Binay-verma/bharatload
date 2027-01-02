"""Secondary analyses of the protocol (section 8, last paragraph). Descriptive; no claim of confirmation.

python secondary.py [NAME ...]    writes results/ops_v1/tables/s_*.csv; without a name everything that has its inputs.
"""
import sys

import numpy as np
import pandas as pd

import analysis as A
import combine as K
import context
import core
import run_local as R

OUT = core.RESULTS / "tables"
AREAS, REGIONS, INDIA = slice(0, 34), slice(34, 39), slice(39, 40)
SEASON = {4: "April to June", 5: "April to June", 6: "April to June", 7: "July to September", 8: "July to September", 9: "July to September",
          10: "October to November", 11: "October to November", 12: "December to March", 1: "December to March", 2: "December to March", 3: "December to March"}
# first day on which a model cannot have seen the outcome in training (protocol, section 8)
CLEAN = {"chronos3s": "2025-01-16", "chronos3b": "2025-01-16", "chronos3l": "2025-01-16", "chronos2": "2025-11-01", "timesfm3": "2026-09-01"}
_C, _F = {}, {}


def frame(target):
    if target not in _F:
        _C[target] = context.Context(target)
        _F[target] = A.Frame(_C[target], R.origins(_C[target]))
    return _C[target], _F[target]


def write(d, name, index=True):
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / f"s_{name}.csv", index=index)
    print(f"-- {name}"); print(d.round(4).to_string(max_rows=60))


def dates(F, h):
    return pd.DatetimeIndex(F.date[:, h - 1])


def weather(target="energy"):
    """Value of weather by horizon: L0, L1, L2, L2* and how much of the possible gain the real forecasts deliver."""
    C, F = frame(target)
    c = {l: K.combination(target, l) for l in ("L0", "L1", "L2", "L2star")}
    rows = []
    for s, tag in ((AREAS, "areas"), (INDIA, "India")):
        for h in R.HS:
            m = {l: np.nanmean(F.scaled(c[l])[:, s, h - 1]) for l in c}
            r = dict(series=tag, horizon=h, **{f"mase_{l}": v for l, v in m.items()}, **{f"mape_{l}": np.nanmean(F.pct(c[l])[:, s, h - 1]) for l in c})
            for a, b, n in (("L1", "L0", "festivals"), ("L2", "L1", "weather"), ("L2star", "L2", "perfect"), ("L2star", "L1", "all_weather")):
                r[f"{n}_pct"], r[f"{n}_low"], r[f"{n}_high"] = A.rel_ci(F, c[a], c[b], h, series=s, draws=2000)
            r["share_delivered"] = (m["L1"] - m["L2"]) / (m["L1"] - m["L2star"])
            rows.append(r)
    write(pd.DataFrame(rows), f"weather_{target}", False)


def states(target="energy"):
    """One row per series: errors of the main arms and the test of weather against no weather for that series."""
    C, F = frame(target)
    arms = {"seasonal naive": K.load(target, "naive", "L0"), "ridge": K.load(target, "ridge", "L2"), "LightGBM": K.load(target, "gbm", "L2"), "FM": K.fm(target, "L2")}
    arms |= {f"combination {l}": K.combination(target, l) for l in ("L0", "L1", "L2", "L2star")}
    for h in (1, 2, 7, 14):
        d = pd.DataFrame({k: np.nanmean(F.scaled(p)[:, :, h - 1], 0) for k, p in arms.items()}, index=C.names)
        m = pd.DataFrame({f"MAPE {k}": np.nanmean(F.pct(p)[:, :, h - 1], 0) for k, p in arms.items()}, index=C.names)
        t = []
        for j in range(len(C.names)):
            s = slice(j, j + 1)
            a, b = A.test(F, arms["combination L2"], arms["combination L1"], h, series=s), A.test(F, arms["combination L2"], arms["seasonal naive"], h, series=s)
            t.append(dict(p_weather=a["p"], p_naive=b["p"], days=a["days"]))
        t = pd.DataFrame(t, index=C.names)
        for k in ("p_weather", "p_naive"):
            t.loc[core.ALL34, k + "_bh"] = A.bh(t.loc[core.ALL34, k])
        d["mean GWh or MW"] = C.Yact.loc["2023":].mean()
        write(d.join(m).join(t), f"states_{target}_h{h}")


def periods(target="energy"):
    """By year and by season."""
    C, F = frame(target)
    arms = {"seasonal naive": K.load(target, "naive", "L0")} | {f"combination {l}": K.combination(target, l) for l in ("L0", "L1", "L2", "L2star")}
    rows = []
    for h in (1, 2, 7, 14):
        dt = dates(F, h)
        for by, key in (("year", dt.year.astype(str)), ("season", dt.month.map(SEASON))):
            for g in sorted(set(key[F.test[:, h - 1]])):
                on = (np.asarray(key) == g) & F.test[:, h - 1]
                for s, tag in ((AREAS, "areas"), (INDIA, "India")):
                    rows.append(dict(horizon=h, by=by, group=g, series=tag, days=int(on.sum()),
                                     **{f"MASE {k}": np.nanmean(F.scaled(p)[on][:, s, h - 1]) for k, p in arms.items()},
                                     **{f"MAPE {k}": np.nanmean(F.pct(p)[on][:, s, h - 1]) for k, p in arms.items()}))
    write(pd.DataFrame(rows), f"periods_{target}", False)


def hot(target="energy", share=.05):
    """The hottest 5 % of the test days of every area (measured temperature)."""
    C, F = frame(target)
    T = C.obs[core.ALL34].reindex(C.long).to_numpy(float)
    arms = {f"combination {l}": K.combination(target, l) for l in ("L0", "L1", "L2", "L2star")}
    rows = []
    for h in (1, 2, 3, 5, 7, 10, 14):
        pos = np.minimum(F.org + h, len(C.long) - 1)
        t = np.where(F.test[:, h - 1][:, None], T[pos], np.nan)
        cut = np.nanquantile(t, 1 - share, axis=0)
        on = t >= cut
        rows.append(dict(horizon=h, **{k: np.nanmean(np.where(on, F.scaled(p)[:, AREAS, h - 1], np.nan)) for k, p in arms.items()}))
    write(pd.DataFrame(rows), f"hot_{target}", False)


def festivals(target="energy"):
    """Festival days against other days, and one row per festival family, day-ahead."""
    C, F = frame(target)
    c = {l: K.combination(target, l) for l in ("L0", "L1", "L2")}
    rows = []
    for h in (1, 2, 3, 7, 14):
        for tag, on in (("festival days", F.festival[:, h - 1]), ("other days", ~F.festival[:, h - 1])):
            m = np.repeat(on[:, None], core.H, 1)
            r = dict(horizon=h, days=tag, n=int((on & F.test[:, h - 1]).sum()))
            for s, st in ((AREAS, "areas"), (INDIA, "India")):
                for l in c:
                    r[f"MASE {l} {st}"] = np.nanmean(F.scaled(c[l])[on][:, s, h - 1])
                    r[f"MAPE {l} {st}"] = np.nanmean(F.pct(c[l])[on][:, s, h - 1])
                r[f"L1 vs L0 % {st}"], r[f"low {st}"], r[f"high {st}"] = A.rel_ci(F, c["L1"], c["L0"], h, series=s, mask=m, draws=2000)
            rows.append(r)
    write(pd.DataFrame(rows), f"festival_days_{target}", False)
    fam = pd.Series(C.typed_df.columns).str.replace(r"[+-]\d+$", "", regex=True).to_numpy()
    h, rows = 2, []
    T = np.minimum(F.org + h, len(C.long) - 1)
    for f in pd.unique(fam):
        on = (C.typed[T][:, fam == f].any(1)) & F.test[:, h - 1]
        r = dict(festival=f, days=int(on.sum()))
        for s, st in ((AREAS, "areas"), (INDIA, "India")):
            for l in c:
                r[f"MASE {l} {st}"] = np.nanmean(F.scaled(c[l])[on][:, s, h - 1])
                r[f"MAPE {l} {st}"] = np.nanmean(F.pct(c[l])[on][:, s, h - 1])
        rows.append(r)
    write(pd.DataFrame(rows).sort_values("MASE L0 areas", ascending=False), f"festival_families_{target}", False)


def festival_dates():
    """India, day-ahead energy on the main day of every festival: errors without and with the calendar, and what the calendar changes."""
    C, F = frame("energy")
    c = {l: K.combination("energy", l)[:, 39, 1] for l in ("L0", "L1")}
    T = np.minimum(F.org + 2, len(C.long) - 1)
    rows = []
    for j, f in enumerate(C.typed_df.columns):
        if f[-2] in "+-":                                  # a day around the festival
            continue
        for i in np.flatnonzero((C.typed[T][:, j] > 0) & F.test[:, 1]):
            y, d = F.Y[i, 39, 1], pd.Timestamp(F.date[i, 1])
            rows.append(dict(festival=f, year=d.year, date=d.date(), energy=y, error_without=100 * (np.exp(c["L0"][i]) / y - 1), error_with=100 * (np.exp(c["L1"][i]) / y - 1),
                             calendar=100 * (np.exp(c["L1"][i] - c["L0"][i]) - 1)))
    write(pd.DataFrame(rows), "festival_dates_india", False)


def rain_errors():
    """India, day-ahead energy: signed error against the change of rain between the week before the origin and the target day, and the days with the largest errors.
    Rain is the measured daily sum at one place in each of the 23 large areas, weighted with the energy of the areas. No model of the main system knows it."""
    C, F = frame("energy")
    y, day = F.Y[:, 39, 1], dates(F, 2)
    err = pd.DataFrame({l: 100 * (np.exp(K.combination("energy", l)[:, 39, 1]) / y - 1) for l in ("L1", "L2", "L2star")}, index=day)
    g = pd.read_csv(core.DATA / "source/gs_weather_daily.csv.gz", parse_dates=["date"]).pivot(index="date", columns="state", values="precip_mm")
    w = C.Yact.loc["2023":, g.columns].mean()
    rain = (g * (w / w.sum())).sum(axis=1, min_count=len(w))
    z = np.load(core.DATA / "weather_mean.npz")
    a = C.Yact.loc["2023":, core.ALL34].mean().to_numpy()
    mean = lambda x: pd.Series((x * (a / a.sum())).sum(1), index=pd.DatetimeIndex(z["dates"].astype("datetime64[D]")))
    obs = mean(z["obs"])
    d = err.assign(energy=y, rain=rain.reindex(day), rain_before=rain.rolling(7).mean().shift(2).reindex(day),                    # the seven days up to the origin
                   temperature_error=(mean(z["fc"][1]) - obs).reindex(day), temperature_change=(obs - obs.shift(2)).reindex(day))[F.test[:, 1]].dropna()
    d["change"] = d.rain - d.rain_before
    r = d.groupby(pd.qcut(d.change, 10, labels=range(1, 11)), observed=True).agg(days=("change", "size"), change=("change", "mean"), L1=("L1", "mean"), L2=("L2", "mean"), L2star=("L2star", "mean"),
                                                                                too_high=("L2", lambda e: 100 * (e > 0).mean()))
    write(r.rename_axis("tenth"), "error_rain")
    top = d.loc[d.L2.abs().sort_values(ascending=False).index[:round(.05 * len(d))]]
    over = top[top.L2 > 0]
    write(pd.DataFrame([dict(days=len(d), largest=len(top), too_high=len(over), share_of_all_errors=100 * top.L2.abs().sum() / d.L2.abs().sum(), rain_over=over.rain.mean(), rain_before_over=over.rain_before.mean(),
                             rain_all=d.rain.mean(), wetter_over=int((over.change > 0).sum()), cooler_over=int((over.temperature_change < 0).sum()), temperature_error_over=over.temperature_error.mean(),
                             rank_correlation=d.L2.corr(d.change, method="spearman"), rank_correlation_perfect=d.L2star.corr(d.change, method="spearman"))]), "error_rain_summary", False)
    t = top.head(15).copy()
    T = C.typed_df.loc[t.index]
    t["festival"] = [", ".join(c for c in T.columns if T.loc[k, c] > 0) for k in t.index]
    write(t.rename_axis("date"), "worst_days")


def measures():
    """Other error measures for the main models: India in GWh or MW, areas relative to their mean demand."""
    rows = []
    for target in ("energy", "peak"):
        C, F = frame(target)
        arms = {"seasonal naive": ("naive", "L0"), "exponential smoothing": ("ets", "L0"), "benchmark regression": ("vanilla", "L2"), "ridge": ("ridge", "L2"), "LightGBM": ("gbm", "L2"), "recurrent network": ("gru", "L2")}
        P = {}
        for k, (m, l) in arms.items():
            try:
                P[k] = K.load(target, m, l)
            except FileNotFoundError:
                pass
        P["FM"], P["combination"] = K.fm(target, "L2"), K.combination(target, "L2")
        level = np.nanmean(np.where(F.test[:, None, :], F.Y, np.nan), axis=0)[:, 1]                                        # mean demand of every series in the test period
        for k, p in P.items():
            for h in (1, 2, 7, 14):
                e = np.where(F.test[:, h - 1][:, None], np.exp(p[:, :, h - 1]) - F.Y[:, :, h - 1], np.nan)
                rmse, me = np.sqrt(np.nanmean(e ** 2, 0)), np.nanmean(e, 0)
                rows.append(dict(target=target, model=k, horizon=h, mae_india=np.nanmean(np.abs(e[:, 39])), rmse_india=rmse[39], rmse_india_pct=100 * rmse[39] / level[39], bias_india_pct=100 * me[39] / level[39],
                                 mae_areas_pct=100 * np.mean(np.nanmean(np.abs(e), 0)[AREAS] / level[AREAS]), rmse_areas_pct=100 * np.mean(rmse[AREAS] / level[AREAS]), bias_areas_pct=100 * np.mean(me[AREAS] / level[AREAS])))
    write(pd.DataFrame(rows), "measures", False)


def confidence_set(L, draws=5000, block=28, seed=0):
    """Model confidence set of Hansen, Lunde and Nason (2011) with the largest t value; L: day x model losses. Returns the p-value of every model."""
    n, m = L.shape
    rng = np.random.default_rng(seed)
    s = rng.integers(0, n - block + 1, (draws, int(np.ceil(n / block))))
    ix = (s[:, :, None] + np.arange(block)[None, None]).reshape(draws, -1)[:, :n]
    mean = L.mean(0)
    B = np.stack([L[i].mean(0) for i in ix]) - mean                                              # bootstrap means around the sample means
    left, p, out = list(range(m)), 0.0, np.ones(m)
    while len(left) > 1:
        d = mean[left] - mean[left].mean()
        b = B[:, left] - B[:, left].mean(1, keepdims=True)
        sd = np.sqrt((b ** 2).mean(0))
        t = d / sd
        p = max(p, float(((b / sd).max(1) > t.max()).mean()))
        out[left[int(t.argmax())]] = p
        left.pop(int(t.argmax()))
    return out


def mcs():
    """Which models belong to the set of best models, level L2 (seasonal naive and exponential smoothing without weather)."""
    rows = []
    for target in ("energy", "peak"):
        C, F = frame(target)
        P = {"seasonal naive": K.load(target, "naive", "L0"), "exponential smoothing": K.load(target, "ets", "L0"), "benchmark regression": K.load(target, "vanilla", "L2"), "ridge": K.load(target, "ridge", "L2"),
             "LightGBM": K.load(target, "gbm", "L2"), "recurrent network": K.load(target, "gru", "L2"), "Chronos-2": K.load(target, "chronos2", "L2"), "TimesFM-3.0": K.load(target, "timesfm3", "L2"),
             "Chronos-3-small": K.load(target, "chronos3s", "L2"), "FM": K.fm(target, "L2"), "combination": K.combination(target, "L2")}
        E = {k: F.scaled(p) for k, p in P.items()}
        for s, tag in ((AREAS, "areas"), (INDIA, "India")):
            for h in (1, 2, 3, 5, 7, 10, 14):
                X = np.stack([E[k][:, s, h - 1] for k in P], -1)                                 # day x area x model
                X = np.where(np.isfinite(X).all(-1, keepdims=True), X, np.nan)
                L = np.nanmean(X[np.isfinite(X).any((1, 2))], axis=1)
                q = confidence_set(L)
                rows += [dict(target=target, series=tag, horizon=h, model=k, days=len(L), loss=L[:, i].mean(), p=q[i]) for i, k in enumerate(P)]
    d = pd.DataFrame(rows)
    d["in_set"] = d.p >= .1
    write(d, "mcs", False)


def encodings():
    """Typed flags only, public holidays only, both: ridge and FM, all days and festival days."""
    C, F = frame("energy")
    arms = {"ridge": {"none": K.load("energy", "ridge", "L0"), "public holidays": K.load("energy", "ridge-pooled", "L1"), "typed": K.load("energy", "ridge-typed", "L1"),
                      "both": K.load("energy", "ridge", "L1")}}
    try:
        arms["FM"] = {"none": K.fm("energy", "L0"), "public holidays": K.fm("energy", "L1p"), "typed": K.fm("energy", "L1t"), "both": K.fm("energy", "L1")}
    except FileNotFoundError:
        pass
    rows = []
    for m, d in arms.items():
        for h in (1, 2, 3, 7, 14):
            for tag, on in (("all days", None), ("festival days", F.festival), ("other days", ~F.festival)):
                for enc, p in d.items():
                    e = F.scaled(p)[:, :, h - 1]
                    e = e if on is None else np.where(on[:, h - 1][:, None], e, np.nan)
                    r = dict(model=m, horizon=h, days=tag, coding=enc, MASE=np.nanmean(e[:, AREAS]))
                    q = F.pct(p)[:, 39, h - 1]
                    r["MAPE India"] = np.nanmean(q if on is None else np.where(on[:, h - 1], q, np.nan))
                    if enc != "none":
                        r["change %"], r["low"], r["high"] = A.rel_ci(F, p, d["none"], h, mask=on, draws=2000)
                    rows.append(r)
    write(pd.DataFrame(rows), "encodings", False)


FM_ARMS = [("raw", "L0"), ("raw, whole history", "L0long"), ("own covariates", "native"), ("adjusted, festivals", "L1"), ("adjusted, festivals and temperature", "L2"),
           ("adjusted, 40 series together", "L2x"), ("adjusted, perfect temperature", "L2star")]


def foundation():
    """All foundation-model arms by horizon, and the comparison with LightGBM before and after the last possible training day."""
    C, F = frame("energy")
    P = {}
    for m in K.SMALL + ("chronos3b", "chronos3l"):
        for name, l in FM_ARMS:
            try:
                P[(m, name)] = K.load("energy", m, l)
            except FileNotFoundError:
                pass
    for a in ("L2", "L2star", "native"):
        try:
            P[("chronos2", {"L2": "fine-tuned, adjusted", "L2star": "fine-tuned, adjusted, perfect temperature", "native": "fine-tuned, own covariates"}[a])] = K.load("energy", "chronos2tuned", a)
        except FileNotFoundError:
            pass
    ref = {"ridge": K.load("energy", "ridge", "L2"), "LightGBM": K.load("energy", "gbm", "L2")}
    d = A.table(F, {**{(k, ""): v for k, v in ref.items()}, **P}, R.HS)
    write(d, "foundation_mase")
    write(A.table(F, {**{(k, ""): v for k, v in ref.items()}, **P}, R.HS, INDIA, "pct"), "foundation_mape_india")
    rows = []
    for (m, name), p in P.items():
        if name not in ("raw", "adjusted, festivals and temperature", "own covariates"):
            continue
        cut = np.datetime64(CLEAN[m])
        for h in (1, 2, 7, 14):
            late = F.date >= cut
            for tag, on in (("before", ~late), ("after", late)):
                r = dict(model=m, arm=name, horizon=h, period=tag, first_clean_day=CLEAN[m], days=int((on[:, h - 1] & F.test[:, h - 1]).sum()))
                for k, q in ref.items():
                    r[f"vs {k} %"], r[f"{k} low"], r[f"{k} high"] = A.rel_ci(F, p, q, h, mask=on, draws=2000)
                rows.append(r)
    write(pd.DataFrame(rows), "foundation_clean_days", False)


def clean_pairs():
    """Exploratory. Two foundation models of which only one can have seen the later days in training: if that mattered, the clean model would
    lose ground when its clean period begins. Windows end on 31 August 2026, the last day before TimesFM-3.0 is clean as well."""
    C, F = frame("energy")
    w = lambda a, b: (F.date >= np.datetime64(a)) & (F.date < np.datetime64(b))
    start, end = "2023-01-01", CLEAN["timesfm3"]
    rows = []
    for l, arm in (("L0", "raw"), ("L2", "adjusted")):
        for a, b, stop in (("chronos3s", "timesfm3", end), ("chronos3l", "timesfm3", end), ("chronos3s", "chronos2", CLEAN["chronos2"]), ("chronos3l", "chronos2", CLEAN["chronos2"]), ("chronos2", "timesfm3", end)):
            pa, pb = K.load("energy", a, l), K.load("energy", b, l)
            for h in (2, 7):
                r = dict(clean=a, other=b, arm=arm, horizon=h)
                for tag, on in (("before", w(start, CLEAN[a])), ("after", w(CLEAN[a], stop))):
                    r[f"{tag} %"], r[f"{tag} low"], r[f"{tag} high"] = A.rel_ci(F, pa, pb, h, mask=on, draws=2000)
                    r[f"{tag} days"] = int((on[:, h - 1] & F.test[:, h - 1] & np.isfinite(F.Y[:, 39, h - 1])).sum())
                rows.append(r)
    write(pd.DataFrame(rows), "foundation_pairs", False)


def ranges(target="energy"):
    """Coverage and quantile score of the combination's ranges and of the models' own deciles."""
    C, F = frame(target)
    own = {}
    for l in ("L0", "L1", "L2", "L2star"):
        own[f"combination {l}"] = K.ranges(F, K.combination(target, l))
    own["seasonal naive"] = K.ranges(F, K.load(target, "naive", "L0"))
    for m in K.SMALL:
        own[f"{m} L2, own deciles"] = K.load(target, m, "L2", "Q")
        own[f"{m} L2, own errors"] = K.ranges(F, K.load(target, m, "L2"))
    try:
        own["GRU L2, own deciles"] = K.load(target, "gru", "L2", "Q")
    except FileNotFoundError:
        pass
    rows, bya, bys = [], {}, []
    for k, Q in own.items():
        cv, cr = A.coverage(F, Q), A.crps(F, Q)
        w = np.where(F.test[:, None, :], np.exp(Q[..., 8]) - np.exp(Q[..., 0]), np.nan) / F.scale[:, :, None]
        for h in R.HS:
            rows.append(dict(arm=k, horizon=h, coverage=np.nanmean(cv[:, AREAS, h - 1]), crps=np.nanmean(cr[:, AREAS, h - 1]), width=np.nanmean(w[:, AREAS, h - 1]),
                             coverage_india=np.nanmean(cv[:, 39, h - 1]), crps_india=np.nanmean(cr[:, 39, h - 1])))
        if k == "combination L2":
            ex = []
            for h in (2, 7):
                dt = dates(F, h)
                for a in ("India", "UP", "Tamil Nadu", "Delhi"):
                    j = C.names.index(a)
                    ex.append(pd.DataFrame(dict(area=a, horizon=h, date=dt, actual=F.Y[:, j, h - 1], forecast=np.exp(K.combination(target, "L2")[:, j, h - 1]),
                                                low=np.exp(Q[:, j, h - 1, 0]), high=np.exp(Q[:, j, h - 1, 8])))[F.test[:, h - 1]])
            pd.concat(ex).to_csv(OUT / f"s_example_{target}.csv", index=False)
            bya = {f"h{h}": np.nanmean(cv[:, :, h - 1], 0) for h in (1, 2, 7, 14)}
            for h in (2, 7, 14):
                ss = dates(F, h).month.map(SEASON)
                for g in sorted(set(ss)):
                    bys.append(dict(horizon=h, season=g, coverage=np.nanmean(cv[np.asarray(ss == g)][:, AREAS, h - 1]), coverage_india=np.nanmean(cv[np.asarray(ss == g)][:, 39, h - 1])))
            levels = [dict(horizon=h, decile=i + 1, share_below=np.nanmean(np.where(np.isfinite(F.Y[:, AREAS, h - 1]) & F.test[:, h - 1][:, None] & np.isfinite(Q[:, AREAS, h - 1, i]),
                                                                                    np.log(F.Y[:, AREAS, h - 1]) <= Q[:, AREAS, h - 1, i], np.nan))) for h in (1, 2, 7, 14) for i in range(9)]
    write(pd.DataFrame(rows), f"ranges_{target}", False)
    write(pd.DataFrame(bya, index=C.names), f"coverage_by_series_{target}")
    write(pd.DataFrame(bys), f"coverage_by_season_{target}", False)
    write(pd.DataFrame(levels), f"reliability_{target}", False)


def reconciled():
    """Forecasts that add up: areas, regions, India."""
    C, F = frame("energy")
    P = K.combination("energy", "L2")
    Rc = K.reconcile(F, P)
    bottom = P.copy()                                            # simple alternative: add the states up
    G = np.exp(P)
    for i, (r, m) in enumerate(core.AREAS.items()):
        bottom[:, 34 + i] = np.log(G[:, [core.ALL34.index(a) for a in m]].sum(1))
    bottom[:, 39] = np.log(G[:, :34].sum(1))
    rows = []
    for h in R.HS:
        for s, tag in ((AREAS, "areas"), (REGIONS, "regions"), (INDIA, "India")):
            r = dict(horizon=h, series=tag)
            for k, p in (("direct", P), ("added up", bottom), ("reconciled", Rc)):
                r[f"MAPE {k}"] = np.nanmean(F.pct(p)[:, s, h - 1]); r[f"MASE {k}"] = np.nanmean(F.scaled(p)[:, s, h - 1])
            r["reconciled vs direct %"], r["low"], r["high"] = A.rel_ci(F, Rc, P, h, series=s, draws=2000)
            rows.append(r)
    write(pd.DataFrame(rows), "reconciled", False)
    R.save("energy_reconciled_L2", C, F.org, Rc)


def operator():
    """All-India energy: our errors and the errors that Grid-India publishes for its own day-ahead forecast."""
    from primary import operator_error
    C, F = frame("energy")
    op = operator_error(F)
    arms = {f"combination {l}": K.combination("energy", l) for l in ("L0", "L1", "L2", "L2star")} | {"ridge L2": K.load("energy", "ridge", "L2")}
    try:
        arms["reconciled L2"] = K.load("energy", "reconciled", "L2")
    except FileNotFoundError:
        pass
    E = {k: F.pct(p)[:, 39, 1] for k, p in arms.items()}
    ok = np.isfinite(op) & np.isfinite(E["combination L2"])
    dt = dates(F, 2)
    day = pd.DataFrame({"operator": op, **E}, index=dt)[ok]
    day.index.name = "date"
    write(day, "operator_daily")
    rows = [dict(period="all", days=len(day), **{f"mean {k}": v for k, v in day.mean().items()}, **{f"median {k}": v for k, v in day.median().items()},
                 **{f"days above 3 % {k}": float((day[k] > 3).mean()) for k in ("operator", "combination L2")}, closer=float((day["combination L2"] < day.operator).mean()))]
    for y, g in day.groupby(day.index.year):
        rows.append(dict(period=str(y), days=len(g), **{f"mean {k}": v for k, v in g.mean().items()}, **{f"median {k}": v for k, v in g.median().items()},
                         **{f"days above 3 % {k}": float((g[k] > 3).mean()) for k in ("operator", "combination L2")}, closer=float((g["combination L2"] < g.operator).mean())))
    write(pd.DataFrame(rows), "operator", False)


def operator_peak():
    """The same for the peak of the day. Up to 13 January 2026 the operator's notes give the error of the daily peak, later another measure."""
    C, F = frame("peak")
    g = pd.read_csv(core.DATA / "source/gs_gridindia_forecast_error_daily.csv.gz", parse_dates=["date"]).drop_duplicates("date", keep="last")
    g = g[g.measure == "peak"].set_index("date")["da_demand_err_pct"].abs()
    op = g.reindex(pd.DatetimeIndex(F.date[:, 1])).to_numpy()
    rows = []
    for l in ("L0", "L1", "L2", "L2star"):
        e = F.pct(K.combination("peak", l))[:, 39, 1]
        ok = np.isfinite(e) & np.isfinite(op)
        t = A.test_series(np.where(ok, e - op, np.nan))
        rows.append(dict(level=l, days=int(ok.sum()), first=str(dates(F, 2)[ok].min().date()), last=str(dates(F, 2)[ok].max().date()), operator=op[ok].mean(), ours=e[ok].mean(), operator_median=np.median(op[ok]),
                         ours_median=np.median(e[ok]), closer=float((e[ok] < op[ok]).mean()), difference=t["mean"], p_one_sided=t["p"]))
    write(pd.DataFrame(rows), "operator_peak", False)


def volume():
    """Absolute errors added over the 34 areas in GWh per day, and as a share of India's energy."""
    C, F = frame("energy")
    arms = {"seasonal naive": K.load("energy", "naive", "L0")} | {f"combination {l}": K.combination("energy", l) for l in ("L0", "L1", "L2", "L2star")}
    rows = []
    for h in (1, 2, 3, 7, 14):
        full = np.isfinite(F.ae(arms["combination L2"])[:, AREAS, h - 1]).all(1)
        tot = F.Y[full][:, AREAS, h - 1].sum(1).mean()
        rows.append(dict(horizon=h, days=int(full.sum()), energy=tot, **{k: F.ae(p)[full][:, AREAS, h - 1].sum(1).mean() for k, p in arms.items()}))
    d = pd.DataFrame(rows)
    for k in arms:
        d[f"{k} %"] = 100 * d[k] / d.energy
    write(d, "volume", False)


def temperature():
    """Error of the archived temperature forecasts by lead, raw and corrected, against the seasonal normal."""
    z = np.load(core.DATA / "weather_mean.npz")
    d = pd.DatetimeIndex(z["dates"].astype("datetime64[D]"))
    obs = z["obs"]
    rmse = lambda x, on: float(np.sqrt(np.nanmean((x[on] - obs[on]) ** 2)))
    rows = []
    for tag, a, b in (("development", "2021-07-01", "2022-12-31"), ("test", "2023-01-01", "2026-12-24")):
        on = np.asarray((d >= a) & (d <= b))
        cut = np.nanquantile(obs[on], .95, axis=0)
        for l in range(1, core.H + 1):
            e = z["fc"][l - 1][on] - obs[on]
            rows.append(dict(period=tag, lead=l, raw=rmse(z["raw"][min(l, 7) - 1], on) if l <= 7 else np.nan, corrected=rmse(z["fc"][l - 1], on), normal=rmse(z["normal"], on),
                             bias=float(np.nanmean(e)), bias_hot_days=float(np.nanmean(np.where(obs[on] >= cut, e, np.nan)))))
    write(pd.DataFrame(rows), "temperature_forecast", False)


def effects():
    """What stage 1 has learnt by the last origin: response to temperature and effect of every festival variable, in per cent of the demand."""
    C, F = frame("energy")
    eff = R.make_effects(C, "L2")
    b = eff.fit(C.n - 1)
    nf, k = eff.nf, eff.nw // 3
    grid = np.arange(0, 41, .5)
    obs = C.obs[core.ALL34].loc["2019":].to_numpy(float)
    rows = []
    for j, s in enumerate(core.ALL34):
        w = b[s][nf + eff.np_:]
        g = core.hinge_basis(grid, C.W.knots[s].to_numpy()) @ (w[:k] + w[k:2 * k] + w[2 * k:])          # the same temperature on all four days
        lo, hi = np.nanquantile(obs[:, j], [.01, .99])
        on = (grid >= lo) & (grid <= hi)
        rows += [dict(area=s, temperature=t, effect=v) for t, v in zip(grid[on], 100 * (np.exp(g[on] - g[on].min()) - 1))]
    e = pd.DataFrame(rows)
    write(e, "effects_temperature", False)
    # the same effects in the form of Harish et al. (2020): days above 30 degC against days of 21 to 24 degC
    rows = []
    for s in core.ALL34:
        q, T = e[e.area == s], C.obs[s].loc["2019":C.idx[-1]].dropna()
        f = lambda x: np.log1p(np.interp(x, q.temperature, q.effect) / 100).mean()
        hot, mild = T[T > 30], T[(T >= 21) & (T <= 24)]
        rows.append(dict(area=s, days_above_30=len(hot), days_21_to_24=len(mild), change=100 * (np.exp(f(hot) - f(mild)) - 1) if len(hot) and len(mild) else np.nan))
    write(pd.DataFrame(rows), "effects_hot_days", False)
    cols, rows = list(C.typed_df.columns), []
    past = np.arange(C.n) >= C.idx.get_loc(pd.Timestamp("2019-01-01"))
    for j, f in enumerate(cols):
        on = (C.typed[:C.n, j] > 0) & past
        for s in C.names:
            share = float(np.nanmean(C.pooled[s][:C.n][on]))                                                # part of these days that is a public holiday there
            rows.append(dict(variable=f, area=s, effect=100 * (np.exp(b[s][j] + share * b[s][nf]) - 1), holiday_share=share))
    d = pd.DataFrame(rows)
    write(d, "effects_festivals", False)


def weights():
    """Equal weights against weights fitted on the last 365 days (non-negative, sum one, per series and horizon, every 28 days)."""
    C, F = frame("energy")
    M = [K.load("energy", "ridge", "L2"), K.load("energy", "gbm", "L2"), K.fm("energy", "L2")]
    X = np.stack(M, -1); y = np.log(F.Y); eq = X.mean(-1); fit = np.full_like(eq, np.nan)
    grid = np.array([(i, j, 20 - i - j) for i in range(21) for j in range(21 - i)]) / 20                    # all weights in steps of 5 %
    for a in range(0, len(X), 28):
        for k in range(core.H):
            hi = a - (k + 1)
            if hi < 150:
                continue
            r = slice(max(0, hi - 364), hi + 1)
            e = X[r, :, k] - y[r, :, k][..., None]                                                         # days, series, member
            loss = np.nanmean(np.abs(np.einsum("dsm,gm->dsg", e, grid)), 0)
            w = grid[loss.argmin(1)]
            fit[a:a + 28, :, k] = np.einsum("dsm,sm->ds", X[a:a + 28, :, k], w)
    rows = []
    for h in R.HS:
        for s, tag in ((AREAS, "areas"), (INDIA, "India")):
            c, lo, hi = A.rel_ci(F, fit, eq, h, series=s, draws=2000)
            rows.append(dict(horizon=h, series=tag, equal=np.nanmean(F.scaled(eq)[:, s, h - 1]), fitted=np.nanmean(F.scaled(fit)[:, s, h - 1]), change=c, low=lo, high=hi))
    write(pd.DataFrame(rows), "weights", False)


def published():
    """Errors that open projects report for the same series, and ours for the same target, lead time and period."""
    rows = []
    C, F = frame("energy")
    c = {l: K.combination("energy", l) for l in ("L1", "L2", "L2star")}
    pc = {l: F.pct(p) for l, p in c.items()}
    for h, known, perfect in ((1, 1.16, 1.03), (7, 3.14, 2.25)):
        on = (F.date[:, h - 1] >= np.datetime64("2024-11-12")) & (F.date[:, h - 1] <= np.datetime64("2026-11-11"))
        m = {l: np.nanmean(e[on][:, 39, h - 1]) for l, e in pc.items()}
        rows.append(dict(project="arun0786-co", target="India, energy", horizon=h, period="12 Nov 2024 to 11 Nov 2026", input="weather of the target day unknown", theirs=known, ours=m["L1"], level="L1", days=int(on.sum())))
        rows.append(dict(project="arun0786-co", target="India, energy", horizon=h, period="12 Nov 2024 to 11 Nov 2026", input="measured weather of the target day", theirs=perfect, ours=m["L2star"], level="L2*", days=int(on.sum())))
    on = (F.date[:, 0] >= np.datetime64("2023-01-01")) & (F.date[:, 0] <= np.datetime64("2024-04-27"))
    rows.append(dict(project="sanwal-05", target="states, energy, median", horizon=1, period="1 Jan 2023 to 27 Apr 2024", input="measured weather of the target day", theirs=3.29,
                     ours=np.nanmedian(np.nanmean(pc["L2star"][on][:, AREAS, 0], 0)), level="L2*", days=int(on.sum())))
    on = (F.date[:, 6] >= np.datetime64("2025-01-01")) & (F.date[:, 6] <= np.datetime64("2026-11-30"))
    rows.append(dict(project="suryanshi265", target="India, energy", horizon=7, period="1 Jan 2025 to 30 Nov 2026", input="measured weather of the target day", theirs=3.17,
                     ours=np.nanmean(pc["L2star"][on][:, 39, 6]), level="L2*", days=int(on.sum())))
    C, F = frame("peak")
    # peak of the next day against the last known day, 7 June 2024 to 7 March 2025: Moukthika (2026) reports mean absolute errors of 235.19 MW (random forest) and 258.91 MW (last known day) for 36 states and regions
    on = (F.date[:, 0] >= np.datetime64("2024-06-07")) & (F.date[:, 0] <= np.datetime64("2025-03-07"))
    y = F.Y[on][:, AREAS, 0]
    mae = {k: np.nanmean(np.abs(np.exp(p[on][:, AREAS, 0]) - y)) for k, p in (("last", K.load("peak", "yesterday", "L0")), ("L0", K.combination("peak", "L0")), ("L2", K.combination("peak", "L2")))}
    write(pd.DataFrame([dict(days=int(on.sum()), last_known_day=mae["last"], L0=mae["L0"], L2=mae["L2"], change_L0=100 * (mae["L0"] / mae["last"] - 1), change_L2=100 * (mae["L2"] / mae["last"] - 1), theirs=100 * (235.19 / 258.91 - 1))]), "published_peak", False)
    e = F.pct(K.combination("peak", "L2"))[:, :, 1]
    on = (F.date[:, 1] >= np.datetime64("2024-01-20")) & (F.date[:, 1] <= np.datetime64("2026-12-21"))
    m = np.nanmean(e[on], 0)
    st = [s for s in pd.read_csv(core.DATA / "source/gs_weather_daily.csv.gz").state.unique() if s != "DVC"]
    for t, v, theirs in (("India, peak", m[39], 1.80), ("5 regions, peak, median", np.median(m[REGIONS]), 3.17), ("22 states, peak, median", np.median([m[C.names.index(s)] for s in st]), 4.22)):
        rows.append(dict(project="Grid-Sentinel", target=t, horizon=2, period="20 Jan 2024 to 21 Dec 2026", input="archived weather forecasts", theirs=theirs, ours=v, level="L2", days=int(on.sum())))
    # projects found on 2 January 2027. Gridalytics makes its forecast in the evening before and uses the weather forecast of that evening; ours in the evening: explore.py evening
    g = pd.read_csv(core.DATA / "source/open_projects_peak_2026.csv", index_col=0)
    P = K.combination("peak", "L2")
    z = np.load(core.RESULTS / "forecasts/evening_h2.npz")
    late = np.full_like(P, np.nan); late[:, :, 1] = z["peak"]

    def at(F, P, series, h, a, b):
        on = (F.date[:, h - 1] >= np.datetime64(a)) & (F.date[:, h - 1] <= np.datetime64(b))
        return np.nanmean(F.pct(P)[on][:, [C.names.index(s) for s in series], h - 1], 0), int(on.sum())
    s32, s13 = [list(g.index[g[c].notna()]) for c in g.columns]
    day = lambda a, b: f"{pd.Timestamp(a).day} {pd.Timestamp(a):%b} to {pd.Timestamp(b).day} {pd.Timestamp(b):%b %Y}"
    a, b = "2026-01-03", "2026-12-24"
    for h, theirs in ((2, 3.74), (3, 4.09), (5, 4.63), (8, 5.21)):
        e, n = at(F, P, s32, h, a, b)
        rows.append(dict(project="Gridalytics", target="32 states, peak, mean", horizon=h, period=day(a, b), input="weather forecast of the evening before", theirs=theirs, ours=e.mean(), level="L2", days=n))
    e, n = at(F, late, s32, 2, a, b)
    rows.append(dict(project="Gridalytics", target="32 states, peak, mean", horizon=2, period=day(a, b), input="weather forecast of the evening before", theirs=3.74, ours=e.mean(), level="L2, evening", days=n))
    c, d = "2026-01-01", "2026-12-22"
    x, m = at(F, P, s13, 2, c, d)
    rows.append(dict(project="musunuruchetan", target="13 states, peak, mean", horizon=2, period=day(c, d), input="archived weather forecasts", theirs=3.80, ours=x.mean(), level="L2", days=m))
    t = g.assign(ours_32=pd.Series(at(F, P, s32, 2, a, b)[0], s32), evening_32=pd.Series(e, s32), ours_13=pd.Series(x, s13), evening_13=pd.Series(at(F, late, s13, 2, c, d)[0], s13))
    write(t, "peak_projects")
    q = pd.read_csv(OUT / "s_quarter_daily.csv", index_col=0, parse_dates=True).loc["2026-01-02":"2026-12-24", "system"].dropna()
    rows.append(dict(project="Gridalytics", target="India, hours of the day", horizon=2, period="2 Jan to 24 Dec 2026", input="weather forecast of the evening before", theirs=2.46, ours=q.mean(), level="L2, quarter hours", days=len(q)))
    C, F = frame("energy")
    E = K.combination("energy", "L2")
    for (Fx, Px, tag, theirs) in ((F, E, "India, energy", 2.0), (frame("peak")[1], P, "India, peak", 3.7)):
        e, n = at(Fx, Px, ["India"], 3, "2026-08-09", "2026-11-06")
        rows.append(dict(project="Soham286", target=tag, horizon=3, period="9 Aug to 6 Nov 2026", input="archived weather forecasts", theirs=theirs, ours=e[0], level="L2", days=n))
    write(pd.DataFrame(rows), "published", False)


def weekly():
    """Energy of a whole week, Monday to Sunday, forecast on the first working day of the week before: the deadline of the grid code for weekly estimates.
    The last known day is a Sunday, so the week lies 8 to 14 days ahead. A week counts for an area if all its seven days are scored."""
    C, F = frame("energy")
    on = F.test[:, 7:14].all(1) & (C.idx[F.org].dayofweek == 6)
    Y = F.Y[on][:, :, 7:14].sum(-1)
    arms = {"same as the last known week": K.load("energy", "naive", "L0")} | {f"combination {l}": K.combination("energy", l) for l in ("L0", "L1", "L2", "L2star")}
    E = {k: 100 * np.abs(np.exp(P[on][:, :, 7:14]).sum(-1) / Y - 1) for k, P in arms.items()}
    ref = {"combination L0": "same as the last known week", "combination L1": "combination L0", "combination L2": "combination L1", "combination L2star": "combination L2"}
    rng = np.random.default_rng(0)
    n = int(on.sum())
    ix = (rng.integers(0, n - 3, (2000, int(np.ceil(n / 4))))[:, :, None] + np.arange(4)).reshape(2000, -1)[:, :n]            # blocks of four weeks
    rows = []
    for s, tag in ((AREAS, "34 areas"), (INDIA, "India")):
        for k, e in E.items():
            r = dict(series=tag, system=k, weeks=int(np.isfinite(e[:, 39]).sum()), MAPE=np.nanmean(np.nanmean(e[:, s], 0)), above_5=100 * np.nanmean(np.where(np.isfinite(e[:, s]), e[:, s] > 5, np.nan)))
            if k in ref:
                b = E[ref[k]]
                both = np.isfinite(e[:, s]) & np.isfinite(b[:, s])
                x, y = np.where(both, e[:, s], 0).sum(1), np.where(both, b[:, s], 0).sum(1)
                q = x[ix].sum(1) / y[ix].sum(1) - 1
                r |= dict(against=ref[k], change=100 * (x.sum() / y.sum() - 1), low=100 * np.percentile(q, 2.5), high=100 * np.percentile(q, 97.5))
            rows.append(r)
    write(pd.DataFrame(rows), "weekly", False)


def reserve():
    """Capacity that would have covered the under-forecast of the daily peak on 95 and 99 % of the days, day-ahead forecast: for India, and as the sum of what every area needs alone."""
    C, F = frame("peak")
    arms = {"same weekday of last week": K.load("peak", "naive", "L0")} | {f"combination {l}": K.combination("peak", l) for l in ("L0", "L1", "L2", "L2star")}
    g = pd.read_csv(core.DATA / "source/gs_gridindia_forecast_error_daily.csv.gz", parse_dates=["date"]).drop_duplicates("date", keep="last")
    op = g[g.measure == "peak"].set_index("date")["da_demand_err_pct"].abs().reindex(dates(F, 2)).to_numpy()
    rows = []
    for k, P in arms.items():
        short = np.where(F.test[:, 1][:, None], F.Y[:, :, 1] - np.exp(P[:, :, 1]), np.nan) / 1000                               # GW, positive: forecast too low
        e = F.pct(P)[:, 39, 1]
        ok = np.isfinite(e) & np.isfinite(op)
        rows.append(dict(system=k, days=int(np.isfinite(short[:, 39]).sum()), india_95=np.nanquantile(short[:, 39], .95), india_99=np.nanquantile(short[:, 39], .99), areas_95=np.nanquantile(short[:, AREAS], .95, axis=0).sum(),
                         areas_99=np.nanquantile(short[:, AREAS], .99, axis=0).sum(), operator_days=int(ok.sum()), error_95=np.quantile(e[ok], .95), operator_error_95=np.quantile(op[ok], .95)))
    write(pd.DataFrame(rows), "reserve", False)


def official_states():
    """Day-ahead errors that the state centres of the north-eastern region reported for 35 days (mean over the time blocks of the day), and our errors for the daily energy and the daily peak on the same days."""
    g = pd.read_csv(core.DATA / "source/nerpc_state_errors_dec2024.csv", index_col=0, parse_dates=True)
    rows = []
    E = {}
    for t in ("energy", "peak"):
        C, F = frame(t)
        for k, P in (("combination", K.combination(t, "L2")), ("naive", K.load(t, "naive", "L0"))):
            E[k, t] = pd.DataFrame(F.pct(P)[:, :, 1], index=dates(F, 2), columns=C.names).loc[g.index[0]:g.index[-1], g.columns]
    for s in g.columns:
        r = dict(area=s, days=int((g[s].notna() & E["combination", "energy"][s].notna()).sum()), official_mean=g[s].mean(), official_median=g[s].median())
        for (k, t), e in E.items():
            r[f"{k}_{t}_mean"], r[f"{k}_{t}_median"] = e[s].mean(), e[s].median()
        for t in ("energy", "peak"):
            r[f"closer_{t}"] = 100 * (E["combination", t][s] < g[s])[E["combination", t][s].notna()].mean()
        rows.append(r)
    d = pd.DataFrame(rows)
    m = d[d.area != "NER"].drop(columns="area").mean()
    write(pd.concat([d, pd.DataFrame([dict(area="mean of the seven states", **m)])], ignore_index=True), "official_states", False)


def energymap_states():
    """Median daily errors of the live state forecasts on the website EnergyMap (28 days, read on 26 December 2026) and ours on the last 28 days of the study.
    The website does not say which 28 days it uses and whether its daily error is a mean over hours, so this is a rough comparison."""
    g = pd.read_csv(core.DATA / "source/energymap_states_dec2026.csv", index_col=0)
    r = {}
    for t in ("energy", "peak"):
        C, F = frame(t)
        for k, P in (("ours", K.combination(t, "L2")), ("naive", K.load(t, "naive", "L0"))):
            e = F.pct(P)
            for h in (1, 2):
                x = pd.DataFrame(e[:, :, h - 1], index=dates(F, h), columns=C.names).loc["2026-11-27":"2026-12-24", g.index]
                assert len(x) == 28
                r[f"{k}_{t}_h{h}"], r[f"{k}_{t}_h{h}_mean"] = x.median(), x.mean()
    d = g.join(pd.DataFrame(r)).rename_axis("area").reset_index()
    m = d.drop(columns="area").mean()
    write(pd.concat([d, pd.DataFrame([dict(area="mean of the nine states", **m)])], ignore_index=True), "energymap_states", False)


def named_days():
    """Eight days of 2022 that three southern state centres named because their own forecast errors were large. They lie before the test period."""
    g = pd.read_csv(core.DATA / "source/srpc_named_days_2022.csv", parse_dates=["date"])
    for t in ("energy", "peak"):
        C, _ = frame(t)
        F = A.Frame(C, R.origins(C), first="2022-07-02")
        P = K.combination(t, "L2")
        i = {d: k for k, d in enumerate(dates(F, 2))}
        for h, name in ((2, t),):
            g[name] = [100 * (np.exp(P[i[d], C.names.index(s), h - 1]) / F.Y[i[d], C.names.index(s), h - 1] - 1) for s, d in zip(g.state, g.date)]
    m = dict(state="mean of the absolute values", official_error_pct=g.official_error_pct.mean(), energy=g.energy.abs().mean(), peak=g.peak.abs().mean())
    write(pd.concat([g.assign(date=g.date.dt.date), pd.DataFrame([m])], ignore_index=True), "named_days", False)


def two_percent():
    """Share of days with a day-ahead error below 2 %, the value to which the regulator told the states to bring the error (orders of 14 August and 11 September 2023)."""
    rows = {}
    for t in ("energy", "peak"):
        C, F = frame(t)
        for k, P in (("combination L2", K.combination(t, "L2")), ("combination L0", K.combination(t, "L0")), ("seasonal naive", K.load(t, "naive", "L0"))):
            e = F.pct(P)[:, :, 1]
            rows[f"{t} {k}"] = 100 * np.where(np.isfinite(e), e < 2, np.nan)[np.isfinite(e).any(1)].T
            rows[f"{t} {k}"] = [np.nanmean(x) for x in rows[f"{t} {k}"]]
        rows[f"{t} MAPE"] = np.nanmean(F.pct(K.combination(t, "L2"))[:, :, 1], 0)
    d = pd.DataFrame(rows, index=C.names)
    d.loc["mean of the 34 areas"] = d.loc[core.ALL34].mean()
    d.loc["areas with a mean error below 2 %"] = [np.nan if "MAPE" not in c else float((d.loc[core.ALL34, c] < 2).sum()) for c in d.columns]
    write(d.rename_axis("area").reset_index(), "two_percent", False)


def official_years():
    """Energy of whole financial years in the demand panel against the energy supplied that the Ministry of Power published for every state. The last year ends in February 2026.
    Days without a value count with the mean of the other days."""
    o = pd.read_csv(core.DATA / "source/official_yearly_energy.csv", index_col=0)
    y = pd.read_csv(core.DATA / "energy_GWh.csv", index_col=0, parse_dates=True)
    d = pd.DataFrame({k: 100 * (y.loc[a:b].mean() * len(pd.date_range(a, b)) / o[k] - 1) for k, a, b in (("2022-23", "2022-04-01", "2023-03-31"), ("2023-24", "2023-04-01", "2024-03-31"), ("2024-25", "2024-04-01", "2025-03-31"),
                                                                                                         ("2025-26 to February", "2025-04-01", "2026-02-28"))}).loc[y.columns]
    x = d.loc[core.ALL34].abs()
    d.loc["median of the absolute values, 34 areas"], d.loc["areas within 2 %"] = x.median(), (x < 2).sum()
    write(d.rename_axis("area").reset_index(), "official_years", False)


ALL = dict(weather=weather, weather_peak=lambda: weather("peak"), states=states, states_peak=lambda: states("peak"), periods=periods, periods_peak=lambda: periods("peak"),
           hot=hot, festivals=festivals, encodings=encodings, foundation=foundation, ranges=ranges, ranges_peak=lambda: ranges("peak"), reconciled=reconciled,
           operator=operator, volume=volume, temperature=temperature, effects=effects, weights=weights, published=published, operator_peak=operator_peak, festival_dates=festival_dates, clean_pairs=clean_pairs, rain_errors=rain_errors, measures=measures, mcs=mcs, weekly=weekly, reserve=reserve, official_states=official_states, named_days=named_days, energymap_states=energymap_states, two_percent=two_percent, official_years=official_years)

if __name__ == "__main__":
    for n in (sys.argv[1:] or ALL):
        try:
            ALL[n]()
        except FileNotFoundError as e:
            print("skipped", n, "-", e)

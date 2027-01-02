"""Exploratory runs that were decided after the protocol (listed in docs/ops_v1/PROTOCOL_CHANGES.md). Nothing here enters the
primary tests.

python explore.py weather        a second weather model: data/ops_v1/weather_ecmwf.npz and weather_both.npz
python explore.py shifts         ridge and foundation models with these inputs (only the effects of the target days change)
python explore.py gbm            LightGBM with the three weather inputs, quarters from July 2024
python explore.py gbmfc          LightGBM trained on archived temperature forecasts where they exist (from June 2021)
python explore.py gru            the recurrent network of the main runs, half-years from July 2024, with the mean of both weather models
python explore.py places         ridge with one weather place per area in place of up to three: table x_places
python explore.py preliminary    ridge with one-day-ahead forecasts in place of the last five measured temperatures: table x_preliminary
python explore.py choose         settings of a transformer, chosen on 2021-22 like all other settings: table x_transformer_settings
python explore.py transformer    this transformer in place of the recurrent network, all half-years: table x_transformer
python explore.py together       all additions in one system, step by step (needs level3.py ridge, gbm, fm and explore.py gru): table x_together
python explore.py together_peak  the same additions for the daily peak (needs level3.py ridge peak, gbm peak, fm_here MODEL peak and explore.py gru peak): table x_together_peak
python explore.py target         share of days with an error below 2 % for main system and all additions: table x_target
python explore.py evening        the day-ahead forecast made in the evening before the target day, with a temperature forecast that is one day newer: table x_evening
python explore.py analyse        tables x_weather_models, x_trained_on_forecasts, x_fourth_member, x_ranges_by_season
"""
import json
import os
import sys
import time
import warnings

from pathlib import Path

import numpy as np
import pandas as pd

import context
import core
import run_local as R

FROM = pd.Timestamp("2024-07-01")       # scored from here: the correction of the ECMWF forecasts then has five months of errors


def weather():
    """ECMWF forecasts of 23 states (one place each, archived from 5 February 2024), corrected like the GFS forecasts, and the mean of
    both corrected forecasts. Areas and days without ECMWF keep the GFS value."""
    import weather_build as WB
    pts, _, _, e, c = WB.read_archive(WB.SRC / "weather_archive.zip")
    z = np.load(core.DATA / "weather_mean.npz")
    idx = pd.DatetimeIndex(z["dates"].astype("datetime64[D]"))
    F = lambda a: pd.DataFrame(a.astype(float), index=idx, columns=list(z["areas"]))
    obs, normal, gfs = F(z["obs"]), F(z["normal"]), z["fc"]
    last = obs.dropna(how="all").index[-1]
    name = [m for m in c.model.unique() if "ecmwf" in m][0]
    now = WB.area_means(c[c.model == name].rename(columns={"mean": "v"})[["id", "date", "v"]], pts, "v", idx)
    out = []
    a7 = None
    for h in range(1, core.H + 1):
        if h <= 7:
            r = WB.area_means(e.rename(columns={f"mean_lead{h}": "v"})[["id", "date", "v"]], pts, "v", idx)
            T = last + pd.Timedelta(days=h)
            if r.loc[T].isna().all():
                r.loc[T] = now.loc[T]
            a7 = r
        else:
            r = (a7 - normal).shift(h - 7) + normal
        x = WB.correct(r, obs, normal, h).to_numpy()
        out.append(np.where(np.isfinite(x), x, gfs[h - 1]))
    ec = np.stack(out).astype(np.float32)
    ident = dict(dates=z["dates"], areas=z["areas"], obs=z["obs"], normal=z["normal"])
    np.savez_compressed(core.DATA / "weather_ecmwf.npz", fc=ec, **ident)
    np.savez_compressed(core.DATA / "weather_both.npz", fc=(ec + gfs) / 2, **ident)
    big = [list(z["areas"]).index(a) for a in pts[pts.id.isin(e.id)].area.unique()]
    on = np.asarray((idx >= FROM) & (idx <= last))
    rows = [dict(lead=h, **{k: float(np.sqrt(np.nanmean((f[h - 1][on][:, big] - z["obs"][on][:, big]) ** 2))) for k, f in (("gfs", gfs), ("ecmwf", ec), ("both", (ec + gfs) / 2))}) for h in range(1, core.H + 1)]
    d = pd.DataFrame(rows)
    d.to_csv(core.RESULTS / "tables/x_weather_models_temperature.csv", index=False)
    print(d.round(3).to_string())


def contexts(target="energy"):
    return {k: context.Context(target, weather_file=f"weather_{'mean' if k == 'gfs' else k}.npz") for k in ("gfs", "ecmwf", "both")}


def shifts():
    """Stage 1 is fitted on measured temperatures, so another weather input only changes the effects that are put back."""
    from fm_effects import target_effects
    Cs = contexts()
    C = Cs["gfs"]
    org = R.origins(C)
    eff = R.make_effects(C, "L2")
    E = {k: target_effects(c, org, "L2", eff=eff, modes=["forecast"])["forecast"] for k, c in Cs.items()}
    for k in ("ecmwf", "both"):
        R.save(f"energy_shift-{k}_L2", C, org, E[k] - E["gfs"])


def _quarters(C, org, first, train, predict, tag, keep=.35, rounds=500):
    """The loop of run_local.gbm with other temperatures. train(h) and predict[name](h) give dict series -> date x 3."""
    import gbm as G
    P = {m: np.full((len(org), len(C.names), core.H), np.nan) for m in predict}
    free = R.lockdown_mask(C.idx)
    allo = np.array([i for i in range(40, C.n - 1) if free[i]])
    rng = np.random.default_rng(1)
    pos = np.full(C.n, -1); pos[org] = np.arange(len(org))
    q = list(pd.date_range(first, "2027-01-01", freq="QS"))
    for a, b in zip(q, q[1:]):
        if a > C.idx[-1]:
            break
        u = C.idx.get_indexer([a])[0] - 1
        oo = org[(org > u) & (C.idx[org] < b)]
        if len(oo) == 0:
            continue
        t0 = time.time()
        part = Path(os.environ["KEEP_PARTS"]) / f"{tag.replace(' ', '_')}_{a.date()}.npz" if "KEEP_PARTS" in os.environ else None
        if part and part.exists():                          # quarter finished before an interruption, with the state of the random numbers after it
            z = np.load(part)
            for name in predict:
                P[name][pos[oo]] = z[name]
            rng.bit_generator.state = json.loads(str(z["state"]))
            continue
        for g in R.GROUPS:
            kp = min(1.0, keep * 14 / (len(g) * 2.5))
            tr = pd.concat([G.table(C.ly, C.pooled, C.typed, train, None, allo[allo + h <= u], [h], C.names, True, rng, kp, ("fest", "temp")) for h in g], ignore_index=True)
            m, cols = G.fit(tr, rounds=rounds)
            for name, f in predict.items():
                te = G.table(C.ly, C.pooled, C.typed, f, None, oo, list(g), C.names, False, use=("fest", "temp"))
                p = m.predict(te[cols].to_numpy(np.float32), num_threads=G.PARAMS["num_threads"]) + te["_L"].to_numpy()
                P[name][pos[te["_o"].to_numpy()], te["_j"].to_numpy(), te["h"].to_numpy() - 1] = p
        if part:
            np.savez(part, state=json.dumps(rng.bit_generator.state), **{name: P[name][pos[oo]] for name in predict})
        print(tag, a.date(), round(time.time() - t0), "s", flush=True)
    for name in predict:
        R.save(f"energy_{name}_L2", C, org, P[name])


def gbm():
    Cs = contexts()
    C = Cs["gfs"]
    _quarters(C, R.origins(C), FROM, lambda h: C.temps("perfect"), {f"gbm-{k}": (lambda h, c=c: c.temps("forecast", h)) for k, c in Cs.items()}, "three weather inputs")


def gbmfc():
    C = context.Context("energy")
    late = np.asarray(C.long >= pd.Timestamp("2021-06-01"))[:, None]
    memo = {}

    def train(h):
        if h not in memo:
            p, f = C.temps("perfect"), C.temps("forecast", h)
            memo[h] = {s: (p[s] if s == "last7" else np.where(late, f[s], p[s])) for s in p}
        return memo[h]
    _quarters(C, R.origins(C), R.FIRST, train, {"gbm-trainfc": lambda h: C.temps("forecast", h)}, "trained on forecasts")


def gru(target="energy"):
    """Same seeds and same training as in the main run, so the networks are the same; only the temperature forecast of the target days changes."""
    Cs = contexts(target)
    C = Cs["gfs"]
    org = R.origins(C)
    Q = R.gru(C, "L2", org, start=FROM, others={"both": Cs["both"]})
    main = core.RESULTS / f"pred/{target}_gru_L2.npz"
    if not main.exists():
        return
    main = np.load(main)["P"]
    new = Q["forecast"][..., 4]
    on = np.isfinite(new)
    print("largest difference to the main run with the GFS forecast:", float(np.abs(new - main)[on].max()))


SETTINGS = {"day tokens, 1 layer, width 64": dict(patch=1, layers=1, hidden=64, lr=1e-3), "week tokens, 2 layers, width 64": dict(patch=7, layers=2, hidden=64, lr=1e-3),
            "week tokens, 2 layers, width 96": dict(patch=7, layers=2, hidden=96, lr=1e-3), "week tokens, 2 layers, width 96, learning rate doubled": dict(patch=7, layers=2, hidden=96, lr=2e-3)}


REFERENCE = "recurrent network of the paper (for comparison)"


def network(k):
    """Arguments of gru.train for one setting."""
    from functools import partial
    import attention
    k = dict(k)
    return dict(make=partial(attention.Net, layers=k.pop("layers"), patch=k.pop("patch")), **k)


def choose(half="all"):
    """Every setting with one seed, three half-years from July 2021, data up to 2022 only. Rule: lowest scaled error, mean over the 34 areas and the 14 horizons.
    With the word late the settings are computed from the last to the first and only kept in KEEP_PARTS, so that a second processor core can help."""
    import analysis as A
    C = context.Context("energy", last="2022-12-31")
    org = R.origins(C, "2021-07-01", "2022-12-30")
    F = A.Frame(C, org, first="2021-07-02")
    out, R.OUT = R.OUT, Path(os.environ["KEEP_PARTS"]) / "choose"
    rows = []
    jobs = [(f"choose{i}", tag, network(k)) for i, (tag, k) in enumerate(SETTINGS.items())] + [("choosegru", REFERENCE, {})]
    for name, tag, k in jobs[::-1 if half == "late" else 1]:
        t0 = time.time()
        Q = R.gru(C, "L2", org, seeds=(0,), name=name, start="2021-07-01", first="2021-07-01", **k)
        e = F.scaled(Q["forecast"][..., 4].astype(float))[:, :34]
        rows.append(dict(setting=tag, days=int(np.isfinite(e[:, 0, 0]).sum()), minutes=round((time.time() - t0) / 60, 1), **{f"h{h}": np.nanmean(e[:, :, h - 1]) for h in (1, 2, 3, 7, 14)}, mean=np.mean([np.nanmean(e[:, :, h]) for h in range(core.H)])))
        print(rows[-1], flush=True)
    R.OUT = out
    if half != "late":
        put(rows, "x_transformer_settings")


def transformer(half="all"):
    """The chosen setting in the back-test: same half-years and two seeds as the recurrent network. With the word late only the half-years from July 2024 are
    computed and kept in KEEP_PARTS, so that a second processor core can help."""
    d = pd.read_csv(core.RESULTS / "tables/x_transformer_settings.csv")
    best = d[d.setting != REFERENCE].sort_values("mean").setting.iloc[0]
    print("setting:", best, flush=True)
    C = context.Context("energy")
    if half == "late":
        R.OUT = Path(os.environ["KEEP_PARTS"]) / "late"
        R.gru(C, "L2", R.origins(C), name="attention", start="2024-07-01", **network(SETTINGS[best]))
        return
    R.gru(C, "L2", R.origins(C), name="attention", **network(SETTINGS[best]))
    transformer_table()


def transformer_table():
    """Against the recurrent network and the main system, alone and as fourth member of the combination."""
    import analysis as A
    import combine as K
    import secondary as S
    C, F = S.frame("energy")
    load = lambda m, l="L2": K.load("energy", m, l)
    main, net, att = K.combination("energy", "L2"), load("gru"), load("attention")
    P = {"recurrent network": net, "transformer": att, "mean of both networks": (net + att) / 2, "main system": main, "with the recurrent network": (3 * main + net) / 4, "with the transformer": (3 * main + att) / 4,
         "with the mean of both": (3 * main + (net + att) / 2) / 4, "recurrent network, measured temperature": load("gru", "L2star"), "transformer, measured temperature": load("attention", "L2star")}
    ref = {"transformer": "recurrent network", "mean of both networks": "recurrent network", "with the recurrent network": "main system", "with the transformer": "main system", "with the mean of both": "main system",
           "transformer, measured temperature": "recurrent network, measured temperature"}
    rows = []
    for h in (1, 2, 3, 5, 7, 10, 14):
        for s, name in ((S.AREAS, "34 areas"), (S.INDIA, "India")):
            for k, p in P.items():
                r = dict(horizon=h, series=name, system=k, MASE=np.nanmean(F.scaled(p)[:, s, h - 1]), MAPE=np.nanmean(F.pct(p)[:, s, h - 1]))
                if k in ref:
                    r["against"] = ref[k]
                    r["change"], r["low"], r["high"] = A.rel_ci(F, p, P[ref[k]], h, series=s, draws=2000)
                rows.append(r)
    put(rows, "x_transformer")


def seasonal_deciles(F, P, recent=60, half=45, least=60):
    """Deciles of the own log errors from the last 60 known days together with the 91 days around the same date one year before."""
    import analysis as A
    O, S, HH = P.shape
    r = (np.log(F.Y) - P).astype(np.float32)
    out = np.full((O, S, HH, 9), np.nan, np.float32)
    off = 364 + half + 20
    pad = np.full((off, S), np.nan, np.float32)
    i = np.arange(O)
    for k in range(HH):
        h = k + 1
        x = np.concatenate([pad, r[:, :, k]])
        a = np.lib.stride_tricks.sliding_window_view(x, recent, axis=0)[off + i - h - recent + 1]              # rows i-h-59 .. i-h
        b = np.lib.stride_tricks.sliding_window_view(x, 2 * half + 1, axis=0)[off + i - 364 - half]            # rows i-409 .. i-319
        v = np.concatenate([a, b], -1)
        n = np.isfinite(v).sum(-1)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            q = np.nanquantile(v, A.LEVELS, axis=-1)
        out[:, :, k] = np.where((n >= least)[..., None], np.moveaxis(q, 0, -1), np.nan)
    return out


def scaled_deciles(F, P, half=30., window=365, least=60):
    """Deciles of the own log errors after division by their recent mean size, times the mean size known at the origin.
    Mean size: absolute errors of the days known at the origin, weighted with a half-life of `half` days."""
    O, S, HH = P.shape
    r = (np.log(F.Y) - P).astype(float)
    lam = .5 ** (1 / half)
    out = np.full((O, S, HH, 9), np.nan, np.float32)
    for k in range(HH):
        h, e = k + 1, r[:, :, k]
        num, den, size = np.zeros(S), np.zeros(S), np.full((O, S), np.nan)
        for i in range(h, O):
            ok = np.isfinite(e[i - h])                                                  # the error of the target day i is known then
            num, den = lam * num + np.where(ok, np.abs(e[i - h]), 0.), lam * den + ok
            size[i] = np.where(den > 10, np.maximum(num / np.maximum(den, 1e-9), 1e-4), np.nan)
        z = pd.DataFrame(e / size).rolling(window, min_periods=least)
        for q in range(9):
            out[:, :, k, q] = z.quantile((q + 1) / 10).shift(h).to_numpy() * size
    return out


def put(rows, name):
    d = pd.DataFrame(rows)
    d.to_csv(core.RESULTS / f"tables/{name}.csv", index=False)
    print(f"-- {name}"); print(d.round(3).to_string(max_rows=60))


def analyse():
    import analysis as A
    import combine as K
    import secondary as S
    C, F = S.frame("energy")
    org = R.origins(C)
    mean = lambda d: np.mean([d[m] for m in ("ridge", "LightGBM", "FM")], axis=0)
    base = {"ridge": K.load("energy", "ridge", "L2"), "LightGBM": K.load("energy", "gbm", "L2"), "FM": K.fm("energy", "L2")}
    # 1. a second weather model: 23 areas, target days from 15 July 2024 (every horizon then has its origin in the scored period)
    f = {k: np.load(core.DATA / f"weather_{k}.npz")["fc"] for k in ("mean", "ecmwf")}
    big = [C.names.index(a) for a, on in zip(np.load(core.DATA / "weather_mean.npz")["areas"], (np.abs(f["mean"] - f["ecmwf"]) > 1e-6).any((0, 1))) if on]
    L = A.Frame(C, org, first="2024-07-15")
    P = {}
    for k in ("gfs", "ecmwf", "both"):
        sh = 0 if k == "gfs" else K.load("energy", f"shift-{k}", "L2")
        P[k] = {"ridge": base["ridge"] + sh, "FM": base["FM"] + sh, "LightGBM": K.load("energy", f"gbm-{k}", "L2")}
        P[k]["combination"] = mean(P[k])
    rows = []
    for m in ("ridge", "LightGBM", "FM", "combination"):
        for h in (1, 2, 3, 5, 7):
            for s, tag in ((big, "areas"), ([39], "India")):
                r = dict(model=m, horizon=h, series=tag, n_areas=len(s))
                for k in P:
                    r[f"MASE {k}"] = np.nanmean(L.scaled(P[k][m])[:, s, h - 1])
                    r[f"MAPE {k}"] = np.nanmean(L.pct(P[k][m])[:, s, h - 1])
                for k in ("ecmwf", "both"):
                    r[f"{k} %"], r[f"{k} low"], r[f"{k} high"] = A.rel_ci(L, P[k][m], P["gfs"][m], h, series=s, draws=2000)
                r["days"] = int(np.isfinite(L.scaled(P["both"][m])[:, 39, h - 1]).sum())
                rows.append(r)
    put(rows, "x_weather_models")
    # 2. LightGBM trained on the forecasts that it will get, alone and inside the combination
    new = K.load("energy", "gbm-trainfc", "L2")
    pairs = {"LightGBM": (new, base["LightGBM"]), "combination": (mean({**base, "LightGBM": new}), mean(base))}
    rows = []
    for m, (a, b) in pairs.items():
        for h in R.HS:
            for s, tag in ((S.AREAS, "areas"), (S.INDIA, "India")):
                c, lo, hi = A.rel_ci(F, a, b, h, series=s, draws=2000)
                rows.append(dict(model=m, horizon=h, series=tag, measured=np.nanmean(F.scaled(b)[:, s, h - 1]), forecast=np.nanmean(F.scaled(a)[:, s, h - 1]), change=c, low=lo, high=hi))
    put(rows, "x_trained_on_forecasts")
    # 3. the recurrent network alone and as a fourth member of the combination
    rows = []
    for target in ("energy", "peak"):
        try:
            _, G = S.frame(target)
            b = {"ridge": K.load(target, "ridge", "L2"), "LightGBM": K.load(target, "gbm", "L2"), "FM": K.fm(target, "L2")}
            n = K.load(target, "gru", "L2")
        except FileNotFoundError:
            continue
        c3 = mean(b); c4 = (3 * c3 + n) / 4
        for h in R.HS:
            for s, tag in ((S.AREAS, "areas"), (S.INDIA, "India")):
                r = dict(target=target, horizon=h, series=tag)
                for k, q in (("network", n), ("combination", c3), ("four", c4)):
                    r[f"MASE {k}"] = np.nanmean(G.scaled(q)[:, s, h - 1]); r[f"MAPE {k}"] = np.nanmean(G.pct(q)[:, s, h - 1])
                for k, a, z in (("network vs LightGBM", n, b["LightGBM"]), ("four vs combination", c4, c3)):
                    r[f"{k} %"], r[f"{k} low"], r[f"{k} high"] = A.rel_ci(G, a, z, h, series=s, draws=2000)
                rows.append(r)
    put(rows, "x_fourth_member")
    # 3b. which members the combination needs: every set against the main combination
    rows = []
    for target in ("energy", "peak"):
        try:
            _, G = S.frame(target)
            f = {k: K.load(target, k, "L2") for k in K.SMALL}
            m = {"ridge": K.load(target, "ridge", "L2"), "LightGBM": K.load(target, "gbm", "L2"), "FM": K.fm(target, "L2"), "network": K.load(target, "gru", "L2"),
                 "FM without TimesFM-3.0": (f["chronos2"] + f["chronos3s"]) / 2}
        except FileNotFoundError:
            continue
        c = lambda names: np.mean([m[k] for k in names], axis=0)
        main = c(("ridge", "LightGBM", "FM"))
        for names in (("ridge", "LightGBM", "FM"), ("ridge", "LightGBM"), ("ridge", "FM"), ("LightGBM", "FM"), ("ridge", "LightGBM", "FM without TimesFM-3.0"),
                      ("ridge", "LightGBM", "network"), ("LightGBM", "FM", "network"), ("ridge", "LightGBM", "FM", "network")):
            q = c(names)
            for h in (1, 2, 7, 14):
                for s, tag in ((S.AREAS, "areas"), (S.INDIA, "India")):
                    r = dict(target=target, members=", ".join(names), horizon=h, series=tag, MASE=np.nanmean(G.scaled(q)[:, s, h - 1]), MAPE=np.nanmean(G.pct(q)[:, s, h - 1]))
                    r["change"], r["low"], r["high"] = A.rel_ci(G, q, main, h, series=s, draws=2000)
                    rows.append(r)
    put(rows, "x_members")
    # 4. ranges that follow the season
    p = mean(base)
    Q = {"last 365 days": p[..., None] + A.error_deciles(F, p), "season": p[..., None] + seasonal_deciles(F, p), "scaled": p[..., None] + scaled_deciles(F, p)}
    rows = []
    for name, q in Q.items():
        cv, cr = A.coverage(F, q), A.crps(F, q)
        for h in (1, 2, 7, 14):
            when = pd.DatetimeIndex(F.date[:, h - 1]).month.map(S.SEASON)
            for g in ["all", *sorted(set(when))]:
                on = np.ones(len(when), bool) if g == "all" else np.asarray(when == g)
                rows.append(dict(ranges=name, horizon=h, season=g, coverage=np.nanmean(cv[on][:, S.AREAS, h - 1]), coverage_india=np.nanmean(cv[on][:, 39, h - 1]), score=np.nanmean(cr[on][:, S.AREAS, h - 1])))
    put(rows, "x_ranges_by_season")


def places():
    """Ridge with one weather place per area in place of up to three: how much do more places help? Everything else is unchanged."""
    import analysis as A
    import combine as K
    import secondary as S
    import weather_build as WB
    pts = WB.read_archive(WB.SRC / "weather_archive.zip")[0]
    n = pts.groupby("area").size()
    WB.save(WB.SRC / "weather_archive.zip", core.DATA / "weather_oneplace.npz", extra_points=False)
    C1 = context.Context("energy", weather_file="weather_oneplace.npz")
    org = R.origins(C1)
    if not (R.OUT / "energy_ridge-oneplace_L2star.npz").exists():
        R.ridge(C1, "L2", org, tag="-oneplace")
    C, F = S.frame("energy")
    several = [C.names.index(a) for a in core.ALL34 if n[a] > 1]
    rows = []
    for l, tag in (("L2", "forecast"), ("L2star", "measured")):
        a, b = K.load("energy", "ridge", l), K.load("energy", "ridge-oneplace", l)
        for h in (1, 2, 7, 14):
            for s, name in ((several, "areas with several places"), (S.AREAS, "34 areas"), (S.INDIA, "India")):
                one, more = [np.nanmean(F.scaled(p)[:, s, h - 1]) for p in (b, a)]
                c, lo, hi = A.rel_ci(F, a, b, h, series=s, draws=2000)
                rows.append(dict(temperature=tag, horizon=h, series=name, areas=np.arange(40)[s].size, one_place=one, up_to_three=more, change=c, low=lo, high=hi))
    put(rows, "x_places")


STEPS = ("main system", "+ second weather model", "+ rain, humidity, sunshine", "+ recurrent network")


def preliminary(last=5):
    """How much depends on the last measured temperatures, which are preliminary in real use. Ridge L2 once more, but in the days t - 4 to t of every origin t
    the temperature of the day is taken from the forecast issued one day before it. Its errors are larger than any later correction of a measured value."""
    import analysis as A
    import secondary as S
    C, F = S.frame("energy")
    org, hs = R.origins(C), [1, 2, 7]
    eff = R.make_effects(C, "L2")
    X1 = {s: np.concatenate([v[:C.n] for v in ([C.typed] if eff.nf else []) + ([C.pooled[s]] if eff.np_ else []) + [C.hinges("forecast", 1)[s]]], 1) for s in C.names}
    Y = C.ly[C.names].to_numpy()
    dow, doy = C.idx.dayofweek.to_numpy(), C.idx.dayofyear.to_numpy()
    old = np.load(R.OUT / "energy_ridge_L2.npz")["P"].astype(float)
    new = np.full(old.shape, np.nan)
    row = {t: i for i, t in enumerate(org)}
    for block in [org[i:i + R.EVERY] for i in range(0, len(org), R.EVERY)]:
        u = block[0]
        beta = eff.fit(u)
        lo = max(0, u - 1460)
        for j, s in enumerate(C.names):
            a = Y[:, j] - eff.X[s] @ beta[s]
            a1 = Y[:, j] - X1[s] @ beta[s]
            a[max(block) + 1:] = np.nan
            for h in hs:
                X, z, L = core.lag_features(a, dow, doy, h)
                r = np.arange(lo, u - h + 1)
                r = r[np.isfinite(z[r]) & np.isfinite(X[r]).all(axis=1)]
                b = core.ridge_fit(X[r], z[r], .5 ** ((u - h - r) / R.RIDGE["half_life2"]), k=R.RIDGE["ridge"])
                for t in block:
                    w = slice(t - 799, t + 1)
                    m = a[w].copy()
                    m[-last:] = a1[t - last + 1:t + 1]
                    Xm, _, Lm = core.lag_features(m, dow[w], doy[w], h)
                    fx = np.concatenate(([C.typed[t + h]] if eff.nf else []) + ([C.pooled[s][t + h]] if eff.np_ else []) + [C.hinges("forecast", h)[s][t + h]])
                    new[row[t], j, h - 1] = Lm[-1] + Xm[-1] @ b + fx @ beta[s]
                    if t == block[0] and j == 0 and h == 2:                          # the same steps without the change must give the forecast of the main run
                        X0, _, L0 = core.lag_features(a[w], dow[w], doy[w], h)
                        assert abs(L0[-1] + X0[-1] @ b + fx @ beta[s] - old[row[t], j, h - 1]) < 1e-5
    rows = []
    for h in hs:
        for s, name in ((S.AREAS, "34 areas"), (S.INDIA, "India")):
            c = A.rel_ci(F, new, old, h, series=s, draws=2000)
            rows.append(dict(horizon=h, series=name, measured=np.nanmean(F.scaled(old)[:, s, h - 1]), replaced=np.nanmean(F.scaled(new)[:, s, h - 1]), change=c[0], low=c[1], high=c[2]))
    put(rows, "x_preliminary")


def systems():
    """Main system and additions, log forecasts [origin, series, horizon]. Every step keeps equal weights; nothing is tuned on the scored days."""
    import combine as K
    load = lambda m, l: K.load("energy", m, l)
    sh = load("shift-both", "L2")
    three = lambda l: (load("ridge", l) + load("gbm", l) + K.fm("energy", l)) / 3
    P = {STEPS[0]: K.combination("energy", "L2"), STEPS[1]: (load("ridge", "L2") + sh + K.fm("energy", "L2") + sh + load("gbm-both", "L2")) / 3, STEPS[2]: three("L3both")}
    P[STEPS[3]] = (3 * P[STEPS[2]] + load("gru-both", "L2")) / 4
    P["measured weather"] = (3 * three("L3star") + load("gru", "L2star")) / 4
    return P


def together():
    """The additions one after the other."""
    import analysis as A
    import secondary as S
    from primary import operator_error
    C, F = S.frame("energy")
    org = R.origins(C)
    f = {k: np.load(core.DATA / f"weather_{k}.npz")["fc"] for k in ("mean", "ecmwf")}
    big = [C.names.index(a) for a, on in zip(np.load(core.DATA / "weather_mean.npz")["areas"], (np.abs(f["mean"] - f["ecmwf"]) > 1e-6).any((0, 1))) if on]
    L = A.Frame(C, org, first="2024-07-15")
    P = systems()
    month = pd.DatetimeIndex(L.date.ravel()).month.to_numpy().reshape(L.date.shape)
    rows = []
    for tag, on in (("all", np.ones(L.date.shape, bool)), ("June to September", (month >= 6) & (month <= 9))):
        for h in (1, 2, 3, 5, 7, 10, 14):
            for s, name in ((big, "23 large areas"), (S.AREAS, "34 areas"), (S.INDIA, "India")):
                for k, p in P.items():
                    r = dict(period=tag, horizon=h, series=name, system=k, days=int((np.isfinite(L.scaled(p)[:, 39, h - 1]) & on[:, h - 1]).sum()))
                    for what in ("scaled", "pct"):
                        r[{"scaled": "MASE", "pct": "MAPE"}[what]] = np.nanmean(np.where(on[:, h - 1][:, None], getattr(L, what)(p)[:, s, h - 1], np.nan))
                    if k != STEPS[0]:
                        r["change"], r["low"], r["high"] = A.rel_ci(L, p, P[STEPS[0]], h, series=s, mask=on, draws=2000)
                    rows.append(r)
    put(rows, "x_together")
    # the same systems against the operator's published error, day-ahead, India
    op = operator_error(F)
    E = {k: L.pct(p)[:, 39, 1] for k, p in P.items()}
    ok = np.isfinite(op) & np.isfinite(E[STEPS[0]]) & np.isfinite(E[STEPS[3]])
    d = pd.DataFrame([dict(system="operator, published", days=int(ok.sum()), mean=op[ok].mean(), median=np.median(op[ok]), above_3=100 * (op[ok] > 3).mean())]
                     + [dict(system=k, days=int(ok.sum()), mean=e[ok].mean(), median=np.median(e[ok]), above_3=100 * (e[ok] > 3).mean(), closer=100 * (e[ok] < op[ok]).mean()) for k, e in E.items()])
    put(d, "x_together_operator")
    # ranges of the extended system from its own errors, target days from 2025 on
    G = A.Frame(C, org, first="2025-01-01")
    rows = []
    for k in (STEPS[0], STEPS[3]):
        q = P[k][..., None] + A.error_deciles(G, P[k], least=120)
        cv, cr = A.coverage(G, q), A.crps(G, q)
        rows += [dict(system=k, horizon=h, days=int(np.isfinite(cv[:, 39, h - 1]).sum()), coverage=np.nanmean(cv[:, S.AREAS, h - 1]), coverage_india=np.nanmean(cv[:, 39, h - 1]), score=np.nanmean(cr[:, S.AREAS, h - 1]), score_india=np.nanmean(cr[:, 39, h - 1])) for h in (1, 2, 7, 14)]
    put(rows, "x_together_ranges")


def together_peak():
    """All additions for the daily peak: both weather models together with rain, humidity and sunshine, then the recurrent network. Equal weights, no tuning; same days and areas as for the energy."""
    import analysis as A
    import combine as K
    import new_model_tables as N
    import secondary as S
    C, F = S.frame("peak")
    org = R.origins(C)
    f = {k: np.load(core.DATA / f"weather_{k}.npz")["fc"] for k in ("mean", "ecmwf")}
    big = [C.names.index(a) for a, on in zip(np.load(core.DATA / "weather_mean.npz")["areas"], (np.abs(f["mean"] - f["ecmwf"]) > 1e-6).any((0, 1))) if on]
    L = A.Frame(C, org, first="2024-07-15")
    load = lambda m, l: K.load("peak", m, l)
    P = {STEPS[0]: N.load("peak", "combination"), "+ second weather model, rain, humidity, sunshine": (load("ridge", "L3both") + load("gbm", "L3both") + K.fm("peak", "L3both")) / 3}
    P[STEPS[3]] = (3 * P["+ second weather model, rain, humidity, sunshine"] + load("gru-both", "L2")) / 4
    rows = []
    for h in (1, 2, 3, 5, 7, 10, 14):
        for s, name in ((big, "23 large areas"), (S.AREAS, "34 areas"), (S.INDIA, "India")):
            for k, p in P.items():
                r = dict(horizon=h, series=name, system=k, days=int(np.isfinite(L.scaled(p)[:, 39, h - 1]).sum()), MASE=np.nanmean(L.scaled(p)[:, s, h - 1]), MAPE=np.nanmean(L.pct(p)[:, s, h - 1]))
                if k != STEPS[0]:
                    r["change"], r["low"], r["high"] = A.rel_ci(L, p, P[STEPS[0]], h, series=s, draws=2000)
                rows.append(r)
    put(rows, "x_together_peak")
    z = P[STEPS[3]]
    ref = np.nanmean(z, axis=2)
    step = np.where(np.isfinite(z), np.round((z - ref[:, :, None]) / 1e-4), -32768).astype(np.int16)
    np.savez_compressed(core.RESULTS / "forecasts/peak_additions_L3.npz", origin=C.idx[org].values.astype("datetime64[D]"), series=np.array(C.names), ref=ref, step=step)


def target():
    """The regulator's 2 % for the day-ahead forecast: main system and all additions in the 23 large areas and India, target days from 15 July 2024."""
    import analysis as A
    import secondary as S
    C, F = S.frame("energy")
    f = {k: np.load(core.DATA / f"weather_{k}.npz")["fc"] for k in ("mean", "ecmwf")}
    big = [C.names.index(a) for a, on in zip(np.load(core.DATA / "weather_mean.npz")["areas"], (np.abs(f["mean"] - f["ecmwf"]) > 1e-6).any((0, 1))) if on]
    L = A.Frame(C, R.origins(C), first="2024-07-15")
    rows = []
    for k, p in systems().items():
        e = L.pct(p)[:, :, 1]
        m = np.nanmean(e[:, big], 0)
        low = lambda x: 100 * np.nanmean(np.where(np.isfinite(x), x < 2, np.nan), 0)
        rows.append(dict(system=k, areas_below_2=int((m < 2).sum()), names="; ".join(C.names[j] for j, v in zip(big, m) if v < 2), mean_error=m.mean(), days_below_2=low(e[:, big]).mean(), india_error=np.nanmean(e[:, 39]), india_days_below_2=low(e[:, 39])))
    put(rows, "x_target")


def evening(h=2):
    """The day-ahead forecast made in the evening before the target day and not in the morning. The last known demand is the same, because the report of a day comes the next morning. The temperature forecast for the target
    day is one day newer, and the temperature of the running day is known. Only the temperature inputs of horizon 2 change; no model is trained in another way. This is what the daily job does."""
    import analysis as A
    import combine as K
    import gbm as G
    import new_model_tables as N
    import secondary as S
    from primary import operator_error
    rows, out = [], {}
    for target in ("energy", "peak"):
        C = context.Context(target); org = R.origins(C); F = A.Frame(C, org)
        eff = R.make_effects(C, "L2")
        late, early = C.hinges("forecast", h - 1), C.hinges("forecast", h)
        move = np.full((len(org), len(C.names)), np.nan)                                       # ridge and foundation models: the effect of the temperature of the target day
        for i in range(0, len(org), R.EVERY):
            T, b = org[i:i + R.EVERY] + h, eff.fit(org[i])
            for j, s in enumerate(C.names):
                move[i:i + len(T), j] = (late[s][T] - early[s][T]) @ b[s][eff.nf + eff.np_:]
        g = {k: np.full((len(org), len(C.names)), np.nan) for k in (h, h - 1)}                       # LightGBM: the model of the main run for this horizon reads the newer temperatures
        free = R.lockdown_mask(C.idx)
        allo = np.array([i for i in range(40, C.n - 1) if free[i]])
        pos = np.full(C.n, -1); pos[org] = np.arange(len(org))
        q = list(pd.date_range(R.FIRST, "2027-01-01", freq="QS"))
        for a, b in zip(q, q[1:]):
            u = C.idx.get_indexer([a])[0] - 1
            oo = org[(org > u) & (C.idx[org] < b)]
            m, cols = G.fit(G.table(C.ly, C.pooled, C.typed, lambda k: C.temps("perfect"), None, allo[allo + h <= u], [h], C.names, True, None, 1.0, ("fest", "temp")), rounds=500)
            for k in g:
                te = G.table(C.ly, C.pooled, C.typed, lambda _: C.temps("forecast", k), None, oo, [h], C.names, False, use=("fest", "temp"))
                g[k][pos[te["_o"].to_numpy()], te["_j"].to_numpy()] = m.predict(te[cols].to_numpy(np.float32), num_threads=G.PARAMS["num_threads"]) + te["_L"].to_numpy()
            print(target, a.date(), flush=True)
        old = {k: N.load(target, k) for k in ("ridge", "gbm", "combination")}
        fm = 3 * old["combination"] - old["ridge"] - old["gbm"]
        print(target, "LightGBM against the main run, largest difference:", float(np.nanmax(np.abs(g[h] - old["gbm"][:, :, h - 1]))))
        P = {"ridge": (old["ridge"], move), "LightGBM": (old["gbm"], g[h - 1] - g[h]), "FM": (fm, move), "combination": (old["combination"], (2 * move + g[h - 1] - g[h]) / 3)}
        for k, (p, d) in P.items():
            new = np.full_like(p, np.nan); new[:, :, h - 1] = p[:, :, h - 1] + d
            for s, tag in ((S.AREAS, "34 areas"), (S.INDIA, "India")):
                c = A.rel_ci(F, new, p, h, series=s, draws=2000)
                rows.append(dict(target=target, model=k, series=tag, MASE_morning=np.nanmean(F.scaled(p)[:, s, h - 1]), MASE_evening=np.nanmean(F.scaled(new)[:, s, h - 1]), MAPE_morning=np.nanmean(F.pct(p)[:, s, h - 1]),
                                 MAPE_evening=np.nanmean(F.pct(new)[:, s, h - 1]), change=c[0], low=c[1], high=c[2]))
            if k == "combination":
                out[target] = new[:, :, h - 1].astype(np.float32)
                if target == "energy":
                    op = operator_error(F); e, f = F.pct(new)[:, 39, h - 1], F.pct(p)[:, 39, h - 1]
                    ok = np.isfinite(op) & np.isfinite(e)
                    rows.append(dict(target=target, model="operator, same days", series="India", MAPE_morning=f[ok].mean(), MAPE_evening=e[ok].mean(), operator=op[ok].mean(), days=int(ok.sum())))
    np.savez_compressed(core.RESULTS / "forecasts/evening_h2.npz", origin=C.idx[org].values.astype("datetime64[D]"), series=np.array(C.names), **out)
    put(rows, "x_evening")


if __name__ == "__main__":
    {"target": target, "evening": evening, "together_peak": together_peak, "weather": weather, "shifts": shifts, "gbm": gbm, "gbmfc": gbmfc, "gru": gru, "choose": choose, "transformer": transformer, "transformer_table": transformer_table, "places": places, "preliminary": preliminary, "together": together, "analyse": analyse}[sys.argv[1]](*sys.argv[2:])

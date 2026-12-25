"""Exploratory runs that were decided after the protocol (listed in docs/ops_v1/PROTOCOL_CHANGES.md). Nothing here enters the
primary tests.

python explore.py weather        a second weather model: data/ops_v1/weather_ecmwf.npz and weather_both.npz
python explore.py shifts         ridge and foundation models with these inputs (only the effects of the target days change)
python explore.py gbm            LightGBM with the three weather inputs, quarters from July 2024
python explore.py gbmfc          LightGBM trained on archived temperature forecasts where they exist (from June 2021)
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


def contexts():
    return {k: context.Context("energy", weather_file=f"weather_{'mean' if k == 'gfs' else k}.npz") for k in ("gfs", "ecmwf", "both")}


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


if __name__ == "__main__":
    {"weather": weather, "shifts": shifts, "gbm": gbm, "gbmfc": gbmfc, "analyse": analyse}[sys.argv[1]]()

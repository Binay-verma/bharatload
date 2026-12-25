"""Exploratory runs that were decided after the protocol (listed in docs/ops_v1/PROTOCOL_CHANGES.md). Nothing here enters the
primary tests.

python explore.py weather        a second weather model: data/ops_v1/weather_ecmwf.npz and weather_both.npz
python explore.py shifts         ridge and foundation models with these inputs (only the effects of the target days change)
python explore.py gbm            LightGBM with the three weather inputs, quarters from July 2024
python explore.py gbmfc          LightGBM trained on archived temperature forecasts where they exist (from June 2021)
"""
import sys
import time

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
    d.to_csv(core.ROOT / "results/ops_v1/tables/x_weather_models_temperature.csv", index=False)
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
        for g in R.GROUPS:
            kp = min(1.0, keep * 14 / (len(g) * 2.5))
            tr = pd.concat([G.table(C.ly, C.pooled, C.typed, train, None, allo[allo + h <= u], [h], C.names, True, rng, kp, ("fest", "temp")) for h in g], ignore_index=True)
            m, cols = G.fit(tr, rounds=rounds)
            for name, f in predict.items():
                te = G.table(C.ly, C.pooled, C.typed, f, None, oo, list(g), C.names, False, use=("fest", "temp"))
                p = m.predict(te[cols].to_numpy(np.float32), num_threads=G.PARAMS["num_threads"]) + te["_L"].to_numpy()
                P[name][pos[te["_o"].to_numpy()], te["_j"].to_numpy(), te["h"].to_numpy() - 1] = p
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


if __name__ == "__main__":
    {"weather": weather, "shifts": shifts, "gbm": gbm, "gbmfc": gbmfc}[sys.argv[1]]()

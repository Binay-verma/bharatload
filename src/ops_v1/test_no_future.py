"""Checks that no forecast reads the future: demand and observed weather after an origin are replaced by nonsense and the
forecast of that origin must not change. Also checks the horizon arithmetic of the weather features on known numbers.
Run: python test_no_future.py
"""
import numpy as np
import pandas as pd

import context
import core
import run_local as R
import weather_build as wb

ORIGINS = ["2023-03-05", "2024-08-20", "2025-10-19"]      # near Holi, in the monsoon, the day before Diwali


def spoiled(C, t):
    """A context in which everything measured after position t is garbage."""
    D = context.Context.__new__(context.Context)
    D.__dict__.update(C.__dict__)
    rng = np.random.default_rng(0)
    D.ly = C.ly.copy()
    D.ly.iloc[t + 1:] = D.ly.iloc[t + 1:].to_numpy() + rng.normal(0, 1, D.ly.iloc[t + 1:].shape)
    E = core.load_panel("energy")[0].copy()
    E.iloc[t + 1:] = E.iloc[t + 1:].to_numpy() * rng.uniform(.2, 5, E.iloc[t + 1:].shape)
    D.w = core.shares(E.reindex(D.long))
    po = pd.read_csv(core.DATA / "festival_pooled.csv", index_col=0, parse_dates=True).reindex(D.long)
    D.pooled = core.aggregate({a: po[a].to_numpy(float)[:, None] for a in core.ALL34}, D.w, D.long)
    obs = C.obs.copy()                                                     # same number type, so that rounding is the same as well
    obs.iloc[t + 1:] = rng.uniform(0, 45, obs.iloc[t + 1:].shape).astype(obs.iloc[0].dtype)
    D.obs = obs
    D.W = core.Weather(obs, C.W.fc)
    D._area, D._series = {}, {}
    return D


def ridge_at(C, t, level, hs):
    import two_stage
    eff = R.make_effects(C, level)
    wfc = {h: C.hinges("forecast", h) for h in hs} if level == "L2" else None
    return two_stage.run(C.ly, eff, None, wfc, C.typed, C.pooled, np.array([t]), hs, every=R.EVERY, **R.RIDGE)


def gbm_at(C, t, hs):
    import gbm as G
    use = ("fest", "temp")
    allo = np.arange(t - 700, t - 14, 9)
    rng = np.random.default_rng(1)
    tr = pd.concat([G.table(C.ly, C.pooled, C.typed, lambda h: C.temps("perfect"), None, allo[allo + h <= t], [h], C.names, True, rng, 1.0, use) for h in hs])
    m, cols = G.fit(tr, rounds=30)
    te = G.table(C.ly, C.pooled, C.typed, lambda h: C.temps("forecast", h), None, np.array([t]), hs, C.names, False, use=use)
    return m.predict(te[cols].to_numpy(np.float32)) + te["_L"].to_numpy()


def fm_input_at(C, t, level):
    """What a foundation model sees at origin t (730 days without the stage-1 effects) and the effects put back for the target days."""
    from fm_effects import target_effects
    from make_fm_inputs import CTX, adjusted
    window = adjusted(C, np.array([t]), level)[0][:CTX]
    back = target_effects(C, np.array([t]), level, modes=["forecast"] if level == "L2" else [None])
    return window, back["forecast" if level == "L2" else None]


def weather_correction():
    """Changing the observed temperature after day t must leave every corrected forecast issued at t unchanged."""
    idx, obs, normal, raw, fc, pts, c = wb.build()
    t = idx.get_loc(pd.Timestamp("2024-05-10"))
    o2 = obs.copy(); o2.iloc[t + 1:] = np.random.default_rng(0).uniform(0, 45, o2.iloc[t + 1:].shape)
    for h in (1, 2, 7):
        a = wb.correct(raw[h - 1], obs, normal, h).iloc[t + h].to_numpy()
        b = wb.correct(raw[h - 1], o2, normal, h).iloc[t + h].to_numpy()
        assert np.allclose(a, b), h
    n2 = wb.seasonal_normal(o2.loc[:"2026-12-24"]).iloc[t + 1:t + 15].to_numpy()
    assert np.allclose(n2, normal.iloc[t + 1:t + 15].to_numpy()), "seasonal normal reads the future"


def lead_arithmetic():
    """With obs = 0 and forecasts equal to their lead time, the path at horizon h must read h, h-1, h-2, h-3 (never below 0)."""
    d = pd.date_range("2024-01-01", periods=40)
    obs = pd.DataFrame(0.0, d, core.ALL34)
    fc = {l: pd.DataFrame(float(l), d, core.ALL34) for l in range(1, 15)}
    W = core.Weather(obs, fc, knots=pd.DataFrame(1.0, range(5), core.ALL34))
    for h in range(1, 15):
        got = [x.iloc[30, 0] for x in W.path("forecast", h)]
        assert got == [max(h - k, 0) for k in range(4)], (h, got)


def rain_humidity_sunshine():
    """Level L3: measured rain, humidity and sunshine after day t must not change the corrected forecasts issued at t nor the inputs of the target days."""
    import level3 as L
    import wx
    C = context.Context("energy")
    O = wx.observed(C)
    raw = pd.read_csv(L.RAW, parse_dates=["date"])
    fc = L.forecasts(C)
    for day in ("2024-08-20", "2026-07-05"):
        t = C.long.get_loc(pd.Timestamp(day))
        rng = np.random.default_rng(0)
        bad = {v: x.copy() for v, x in O.items()}
        for x in bad.values():
            x.iloc[t + 1:] = rng.uniform(0, 5, x.iloc[t + 1:].shape)
        for v in L.VARS:
            normal = wb.seasonal_normal(O[v].loc[:C.idx[-1]].astype(float)).reindex(C.long)
            n2 = wb.seasonal_normal(bad[v].loc[:C.idx[-1]].astype(float)).reindex(C.long)
            assert np.allclose(normal.iloc[t + 1:t + 15], n2.iloc[t + 1:t + 15], equal_nan=True), ("seasonal normal", v, day)
            for h in (1, 2, 7):
                r = raw.pivot(index="date", columns="area", values=f"{v}_lead{h}").reindex(C.long)[list(O[v].columns)]
                a, b = [wb.correct(r, o, normal, h).iloc[t + h].to_numpy() for o in (O[v], bad[v])]
                assert np.isfinite(a).all() and np.allclose(a, b), ("correction", v, h, day)
        old = wx.observed
        for h in (1, 2, 7, 14):
            a = wx.extra_features(C, "forecast", h, fc)
            wx.observed = lambda C: bad
            b = wx.extra_features(C, "forecast", h, fc)
            wx.observed = old
            for k in ("Rajasthan", "WR", "India"):
                assert np.isfinite(a[k][t + h]).all() and np.allclose(a[k][t + h], b[k][t + h]), ("inputs", k, h, day)


def quarter_hours():
    """The day-ahead forecast in quarter hours: values after the last known day must not change what the foundation models read, the mean demand or the ranges."""
    import quarter as Q
    q = Q.blocks("quarter")
    y = Q.filled(q)
    for day in ("2025-03-12", "2026-05-21", "2026-11-02"):
        T = pd.Timestamp(day); t = T - pd.Timedelta(days=Q.LEAD)
        rng = np.random.default_rng(0)
        bad = q.copy()
        bad.loc[t + pd.Timedelta(days=1):] = bad.loc[t + pd.Timedelta(days=1):].to_numpy() * rng.uniform(.3, 3, bad.loc[t + pd.Timedelta(days=1):].shape)
        assert np.allclose(y.loc[:t], Q.filled(bad).loc[:t], equal_nan=True), ("window of the foundation models", day)
        old = Q.blocks
        a = Q.level()[0].loc[T]
        Q.blocks = lambda kind: bad if kind == "quarter" else old(kind)
        b = Q.level()[0].loc[T]
        Q.blocks = old
        assert abs(a / b - 1) < 1e-12, ("mean demand", day, a, b)


def festival_part():
    """festival_check.py: separate weights for the festivals, and LightGBM trained on the demand without the festival effects."""
    import festival_check as V
    import gbm as G
    C = V.Checked("energy")
    by, _ = V.flags_by_area(C.long)
    for d in ORIGINS:
        t, out = C.pos(d), []
        D = spoiled(C, t)
        D.flags = core.aggregate(by, D.w, D.long)
        for X in (C, D):
            eff = V.effects(X, bayes=2.0)
            r = V.ridge(X, np.array([t]), eff, hs=[1, 2, 7, 14])
            beta, nf = eff.fit(t), X.flags["India"].shape[1]
            fx = np.stack([X.flags[s] @ beta[s][:nf] for s in X.names], 1)
            ly, allo = X.ly - fx[:X.n], np.arange(t - 700, t - 14, 9)
            m, cols = G.fit(V.tables(X, ly, X.flags, "perfect", allo, [2], True, np.random.default_rng(1), 1.0), rounds=30)
            te = V.tables(X, ly, X.flags, "forecast", np.array([t]), [2], False)
            out.append((r, m.predict(te[cols].to_numpy(np.float32)) + te["_L"].to_numpy() + fx[t + 2]))
        for a, b in zip(*out):
            assert np.isfinite(a).all() and np.allclose(a, b, rtol=0, atol=1e-9), ("festival part", d, np.abs(a - b).max())


if __name__ == "__main__":
    lead_arithmetic(); print("lead times: ok")
    weather_correction(); print("weather correction: ok")
    rain_humidity_sunshine(); print("rain, humidity, sunshine: ok", flush=True)
    quarter_hours(); print("quarter hours: ok", flush=True)
    festival_part(); print("festival part with separate weights: ok", flush=True)
    hs = [1, 2, 7, 14]
    for target in ("energy", "peak"):
        C = context.Context(target)
        for d in ORIGINS:
            t = C.pos(d); D = spoiled(C, t)
            for level in ("L0", "L1", "L2"):
                a, b = ridge_at(C, t, level, hs), ridge_at(D, t, level, hs)
                assert np.allclose(a, b, rtol=0, atol=1e-9), (target, d, level, np.abs(a - b).max())
            for level in ("L1", "L2"):
                for a, b in zip(fm_input_at(C, t, level), fm_input_at(D, t, level)):
                    assert np.isfinite(a).all() and np.allclose(a, b, rtol=0, atol=1e-9), ("foundation model input", target, d, level, np.abs(a - b).max())
            if target == "energy":
                a, b = gbm_at(C, t, hs), gbm_at(D, t, hs)
                assert np.allclose(a, b, rtol=0, atol=1e-9), ("gbm", d, np.abs(a - b).max())
            print(target, d, "ridge L0 L1 L2, foundation-model inputs L1 L2" + (", LightGBM L2" if target == "energy" else "") + ": ok", flush=True)

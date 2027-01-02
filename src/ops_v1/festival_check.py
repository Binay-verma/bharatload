"""Exploratory: the festival calendar checked against official holiday lists, with dates by state, and another way to estimate the festival effects.

The main study uses one date per festival for all states, from the library `holidays`. Some of these dates are a day wrong, and some festivals have another
date in some states (PROTOCOL_CHANGES.md, 2 January 2027). Steps:

python festival_check.py build              data/ops_v1/festival_corrections.csv -> checks, and prints the flags that change
python festival_check.py same               the code of this file with the old calendar gives the ridge forecasts of the main study
python festival_check.py tune               ridge on July 2021 to December 2022: weights of the two means to which the effects are pulled
python festival_check.py tune_bayes         the same with a weight for every festival
python festival_check.py tune_gbm           LightGBM on the same period, with and without the festival effects taken out first
python festival_check.py ridge [dates]      back-test; with the word dates only the calendar changes
python festival_check.py gbm [dates]
python festival_check.py fm MODEL           chronos2 | timesfm3 | chronos3s
python festival_check.py analyse            tables x_festival_check.csv, x_festival_check_days.csv
"""
import os
import sys
import time

import numpy as np
import pandas as pd

import context
import core
import festivals
import run_local as R

FAMILIES = list(festivals.EVENTS)
DEV = ("2021-07-01", "2022-12-16")                       # development period of the protocol; the last target day is 30 December 2022
SETTINGS = core.DATA / "festival_check_settings.json"       # choice after the tune steps: bayes (factor of BayesEffects) and gbm_adjusted


def corrections():
    """area, family, old, new, holidays: one row for each date that is moved in an area. holidays: what happens to the public holiday of the state (move, add or keep)."""
    d = pd.read_csv(core.DATA / "festival_corrections.csv", parse_dates=["old", "new"])
    rows = []
    for r in d.itertuples():
        inside = core.ALL34 if r.areas.startswith("all") else [a.strip() for a in r.areas.split(";")]
        if r.areas.startswith("all but "):
            inside = [a for a in core.ALL34 if a not in [x.strip() for x in r.areas[8:].split(";")]]
        assert set(inside) <= set(core.ALL34), r.areas
        rows += [dict(area=a, family=r.family, old=r.old, new=r.new, holidays=r.holidays) for a in inside]
    out = pd.DataFrame(rows)
    assert not out.duplicated(["area", "family", "old"]).any()
    return out


def flags_by_area(index, corrected=True):
    """dict area -> date x 54: public holiday of the state, then the 53 typed flags, with the dates of that state."""
    base = pd.read_csv(core.DATA / "festival_dates.csv", parse_dates=["date"])
    pooled = pd.read_csv(core.DATA / "festival_pooled.csv", index_col=0, parse_dates=True)
    fix = corrections() if corrected else pd.DataFrame(columns=["area", "family", "old", "new", "holidays"])
    out, moved = {}, []
    for a in core.ALL34:
        t, p = base.copy(), pooled[a].copy()
        for r in fix[fix.area == a].itertuples():
            on = (t.family == r.family) & (t.date == r.old)
            assert on.sum() == 1, (a, r.family, r.old)
            t.loc[on, "date"] = r.new
            shift, days = r.new - r.old, []
            if r.holidays == "add":                         # the list of the state has both days
                p.loc[r.new] = 1
            elif r.holidays == "move" and p.get(r.old, 0):  # the run of holidays of the state's list that contains the old date
                days = [r.old]
                for step in (-1, 1):
                    k = r.old + pd.Timedelta(days=step)
                    while p.get(k, 0) and abs((k - r.old).days) <= 3 and (k.month, k.day) not in ((1, 26), (8, 15), (10, 2), (5, 1)):
                        days.append(k); k += pd.Timedelta(days=step)
                p.loc[days] = 0
                p.loc[[d + shift for d in days]] = 1
            moved.append((a, r.family, str(r.old.date()), str(r.new.date()), len(days)))
        ty = festivals.typed_columns(index, t)
        out[a] = np.concatenate([p.reindex(index).to_numpy(float)[:, None], ty.to_numpy(float)], axis=1)
    return out, moved


class Checked(context.Context):
    """Context whose festival flags may differ between areas. For a region or India a flag is the share of the energy of the areas that have it."""

    def __init__(self, target="energy", corrected=True, **kw):
        super().__init__(target, **kw)
        by, self.moved = flags_by_area(self.long, corrected)
        self.flags = core.aggregate(by, self.w, self.long)


class RegionEffects(core.Effects):
    """Effects that are pulled towards the mean effect of the region, which is itself pulled towards the mean of India."""
    k_region = 2.0

    def fit(self, t, pool=None):
        last = t - 14
        d = np.arange(14, last + 1)
        d = d[self.use[14:last + 1]]
        w = 0.5 ** ((t - d) / self.hl)
        nf = self.np_
        G, g, A, b = {}, {}, {}, {}
        for s in self.names:
            r, D = self.R[s][d], self.D[s][d]
            ok = np.isfinite(r) & np.isfinite(D).all(axis=1)
            r, D, ww = r[ok], D[ok], w[ok]
            c = 4 * np.median(np.abs(r)) + 1e-9
            quiet = ~(np.abs(D[:, :nf]) > 0).any(axis=1)
            r = np.where(quiet, np.clip(r, -3 * c, 3 * c), r)
            G[s] = (D * ww[:, None]).T @ D
            g[s] = (D * ww[:, None]).T @ r
            if s in core.ALL34:                             # festival part after the area's own response to temperature, as in core.Effects
                if self.nw:
                    sd2 = np.maximum(np.diag(G[s])[nf:] / max(w.sum(), 1), 1e-8)
                    K = np.linalg.solve(G[s][nf:, nf:] + np.diag(self.kw * sd2), np.column_stack([G[s][nf:, :nf], g[s][nf:]]))
                    A[s] = G[s][:nf, :nf] - G[s][:nf, nf:] @ K[:, :nf]
                    b[s] = g[s][:nf] - G[s][:nf, nf:] @ K[:, nf]
                else:
                    A[s], b[s] = G[s][:nf, :nf], g[s][:nf]
        india = np.linalg.solve(sum(A.values()) + self.kp * np.eye(nf), sum(b.values()))
        region = {}
        for r, m in core.AREAS.items():
            Ar, br = sum(A[a] for a in m), sum(b[a] for a in m)
            region[r] = india + np.linalg.solve(Ar + self.k_region * np.eye(nf), br - Ar @ india)
        of = {a: r for r, m in core.AREAS.items() for a in m} | {r: r for r in core.AREAS}
        out = {}
        for s in self.names:
            prior = np.zeros(self.p)
            prior[:nf] = region[of[s]] if s in of else india
            pen = np.concatenate([np.full(nf, self.kf), self.kw * np.maximum(np.diag(G[s])[nf:] / max(w.sum(), 1), 1e-8)])
            out[s] = prior + np.linalg.solve(G[s] + np.diag(pen), g[s] - G[s] @ prior)
        return out


class BayesEffects(core.Effects):
    """Every flag has its own weight towards the mean effect over the areas: error variance of the area divided by the variance of the true effect between the areas.

    The second variance is estimated from the spread of the separate estimates of the areas minus their own error variance. A festival that moves demand very differently
    from state to state is thus pulled less towards the mean than a minor one.
    """
    factor, k_region, low, high = 1.0, None, 0.05, 100.0

    def fit(self, t, pool=None):
        last = t - 14
        d = np.arange(14, last + 1)
        d = d[self.use[14:last + 1]]
        w = 0.5 ** ((t - d) / self.hl)
        nf = self.np_
        G, g, A, b, noise = {}, {}, {}, {}, {}
        first = {}
        for s in self.names:
            r, D = self.R[s][d], self.D[s][d]
            ok = np.isfinite(r) & np.isfinite(D).all(axis=1)
            r, D, ww = r[ok], D[ok], w[ok]
            c = 4 * np.median(np.abs(r)) + 1e-9
            quiet = ~(np.abs(D[:, :nf]) > 0).any(axis=1)
            r = np.where(quiet, np.clip(r, -3 * c, 3 * c), r)
            G[s] = (D * ww[:, None]).T @ D
            g[s] = (D * ww[:, None]).T @ r
            sd2 = np.maximum(np.diag(G[s])[nf:] / max(w.sum(), 1), 1e-8)
            pen = np.concatenate([np.full(nf, 2.0), self.kw * sd2]) if self.nw else np.full(nf, 2.0)
            e = r - D @ np.linalg.solve(G[s] + np.diag(pen), g[s])
            noise[s] = float((ww * e ** 2).sum() / ww.sum())
            if s in core.ALL34:
                if self.nw:
                    K = np.linalg.solve(G[s][nf:, nf:] + np.diag(self.kw * sd2), np.column_stack([G[s][nf:, :nf], g[s][nf:]]))
                    A[s] = G[s][:nf, :nf] - G[s][:nf, nf:] @ K[:, :nf]
                    b[s] = g[s][:nf] - G[s][:nf, nf:] @ K[:, nf]
                else:
                    A[s], b[s] = G[s][:nf, :nf], g[s][:nf]
        india = np.linalg.solve(sum(A.values()) + self.kp * np.eye(nf), sum(b.values()))
        alone, error = [], []
        for s in core.ALL34:                                # the estimate of every area for itself, with a very small weight towards the mean so that it always exists
            inv = np.linalg.inv(A[s] + 0.1 * np.eye(nf))
            alone.append(india + inv @ (b[s] - A[s] @ india))
            error.append(noise[s] * np.diag(inv @ A[s] @ inv))
        alone, error = np.stack(alone), np.stack(error)
        between = np.maximum(((alone - india) ** 2 - error).mean(0), 1e-6)
        self.between = between
        out = {}
        for s in self.names:
            prior = np.zeros(self.p)
            prior[:nf] = india
            k = np.clip(self.factor * noise[s] / between, self.low, self.high)
            pen = np.concatenate([k, self.kw * np.maximum(np.diag(G[s])[nf:] / max(w.sum(), 1), 1e-8)])
            out[s] = prior + np.linalg.solve(G[s] + np.diag(pen), g[s] - G[s] @ prior)
        return out


def effects(C, temperature=True, k_region=None, k_flag=None, bayes=None):
    """Effects with the flags of the context. k_region None: pulled towards the mean of India as in the main study; bayes: factor of BayesEffects."""
    we = {s: v[:C.n] for s, v in C.hinges("perfect").items()} if temperature else None
    kw = dict(R.EFFECTS, **({} if k_flag is None else dict(k_flag=k_flag)))
    e = (BayesEffects if bayes else core.Effects if k_region is None else RegionEffects)(C.ly, None, {s: C.flags[s][:C.n] for s in C.names}, we, **kw)
    e.np_ = C.flags[C.names[0]].shape[1]
    if bayes:
        e.factor = bayes
    elif k_region is not None:
        e.k_region = k_region
    return e


def ridge(C, org, eff, hs=R.HS, mode="forecast"):
    import two_stage
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        return two_stage.run(C.ly, eff, None, {h: C.hinges(mode, h) for h in hs}, np.zeros((len(C.long), 0)), C.flags, org, hs, every=R.EVERY, **R.RIDGE)




def tables(C, ly, flags, mode, o, hs, target, rng=None, kp=1.0, typed=True):
    """Rows for LightGBM in the same order as gbm.table, with the festival flags of every series. Flags of regions and India are shares, so all are times 100."""
    import gbm as G
    parts = []
    for h in hs:
        for j, s in enumerate(C.names):
            ty = np.rint(100 * flags[s][:, 1:]) if typed else np.zeros((len(C.long), 0))
            t = G.table(ly, {s: flags[s][:, :1]}, ty, lambda k: C.temps(mode, k), None, o, [h], [s], target, rng, kp, ("fest", "temp"))
            t["_j"] = j
            parts.append(t)
    return pd.concat(parts, ignore_index=True)


def gbm(C, org, adjusted, first=R.FIRST, keep=0.35, rounds=500, setting=None, hs=None):
    """As run_local.gbm at level L2. adjusted: the festival effects of stage 1, fitted again at the start of every quarter, are taken out before and put back after."""
    import gbm as G
    P = np.full((len(org), len(C.names), core.H), np.nan)
    free = R.lockdown_mask(C.idx)
    allo = np.array([i for i in range(40, C.n - 1) if free[i]])
    rng = np.random.default_rng(1)
    pos = np.full(C.n, -1); pos[org] = np.arange(len(org))
    eff = effects(C, **(setting or {})) if adjusted else None
    nf = C.flags[C.names[0]].shape[1]
    q = list(pd.date_range(first, "2032-01-01", freq="QS"))
    for a, b in zip(q, q[1:]):
        if a > C.idx[-1]:
            break
        u = C.idx.get_indexer([a])[0] - 1
        oo = org[(org > u) & (C.idx[org] < b)]
        if len(oo) == 0:
            continue
        t0, ly, back = time.time(), C.ly, None
        if adjusted:
            beta = eff.fit(u)
            fx = {s: C.flags[s] @ beta[s][:nf] for s in C.names}
            ly = C.ly - np.stack([fx[s][:C.n] for s in C.names], 1)
            back = np.stack([fx[s] for s in C.names], 1)
        for g in R.GROUPS:
            if hs is not None and not set(g) & set(hs):
                continue
            kp = min(1.0, keep * 14 / (len(g) * 2.5))
            tr = pd.concat([tables(C, ly, C.flags, "perfect", allo[allo + h <= u], [h], True, rng, kp) for h in g], ignore_index=True)
            m, cols = G.fit(tr, rounds=rounds)
            te = tables(C, ly, C.flags, "forecast", oo, list(g), False)
            p = m.predict(te[cols].to_numpy(np.float32), num_threads=G.PARAMS["num_threads"]) + te["_L"].to_numpy()
            o, j, h = te["_o"].to_numpy(), te["_j"].to_numpy(), te["h"].to_numpy()
            P[pos[o], j, h - 1] = p + (back[o + h, j] if adjusted else 0.0)
        print("gbm", "adjusted" if adjusted else "flags only", a.date(), round(time.time() - t0), "s", flush=True)
    return P


def dev(C):
    """Data up to the end of 2022 only, origins of the development period."""
    return R.origins(C, *DEV)


def score(C, org, P, first="2021-07-02", last="2022-12-31", frame=None):
    """Mean scaled error of the 34 areas: all horizons, two days ahead, and both on festival days of the old calendar."""
    import analysis as A
    F = frame or A.Frame(C, org, first=first, last=last)
    e = F.scaled(P)[:, :34]
    f = F.festival[:, None]
    return dict(mean=np.nanmean([np.nanmean(e[:, :, h - 1]) for h in R.HS]), h2=np.nanmean(e[:, :, 1]),
                festival_mean=np.nanmean([np.nanmean(np.where(f[:, :, h - 1], e[:, :, h - 1], np.nan)) for h in R.HS]), festival_h2=np.nanmean(np.where(f[:, :, 1], e[:, :, 1], np.nan)))


def build():
    C = Checked("energy", names=None)
    d = pd.DataFrame(C.moved, columns=["area", "family", "old", "new", "holidays moved"])
    print(d.groupby(["family", "old", "new"]).agg(areas=("area", "size"), holidays=("holidays moved", "sum")).to_string())
    a, _ = flags_by_area(C.long, False)
    b, _ = flags_by_area(C.long, True)
    n = {s: int((a[s] != b[s]).any(1).sum()) for s in core.ALL34}
    print("days with another flag since December 2018:", n)


def same():
    """With the old calendar and the old way to estimate, this file must give the forecasts of the main study."""
    import combine as K
    C = Checked("energy", corrected=False)
    org = R.origins(C)[::28][:12]
    org = np.concatenate([np.arange(o, o + 28) for o in org])
    P = ridge(C, org, effects(C), hs=[1, 2, 7])
    full = K.load("energy", "ridge", "L2")[np.searchsorted(R.origins(C), org)][:, :, [0, 1, 6]]
    print("ridge: largest difference in logs", float(np.nanmax(np.abs(P[:, :, :3] - full))))


def tune():
    """Two weights: to the mean of the region (k_region) and of the area to that mean (k_flag). None: the mean of India, as in the main study."""
    C0, C = Checked("energy", corrected=False, last="2022-12-31"), Checked("energy", last="2022-12-31")
    org = dev(C)
    rows = [dict(calendar="old", k_region=np.nan, k_flag=2.0, **score(C0, org, ridge(C0, org, effects(C0)))), dict(calendar="checked", k_region=np.nan, k_flag=2.0, **score(C, org, ridge(C, org, effects(C))))]
    for kr in (0.5, 2.0, 8.0):
        for kf in (0.5, 1.0, 2.0, 4.0):
            rows.append(dict(calendar="checked", k_region=kr, k_flag=kf, **score(C, org, ridge(C, org, effects(C, k_region=kr, k_flag=kf)))))
            print(rows[-1], flush=True)
    for kf in (0.5, 1.0, 4.0):
        rows.append(dict(calendar="checked", k_region=np.nan, k_flag=kf, **score(C, org, ridge(C, org, effects(C, k_flag=kf)))))
    d = pd.DataFrame(rows)
    d.to_csv(core.RESULTS / "tables/x_festival_check_tuning.csv", index=False)
    print(d.round(4).to_string())


def tune_bayes():
    """The third way, on the same origins; added to the table of tune()."""
    C = Checked("energy", last="2022-12-31")
    org, f = dev(C), core.RESULTS / "tables/x_festival_check_tuning.csv"
    d = pd.read_csv(f)
    rows = [dict(calendar="checked", k_region=np.nan, k_flag=np.nan, bayes=x, **score(C, org, ridge(C, org, effects(C, bayes=x)))) for x in (0.5, 1.0, 2.0)]
    d = pd.concat([d, pd.DataFrame(rows)], ignore_index=True)
    d.to_csv(f, index=False)
    print(d.round(4).to_string())
    e = effects(C, bayes=1.0); e.fit(C.n - 1)
    names = ["holiday"] + list(C.typed_df.columns)
    print("spread of the effect between the states in %:", {n: round(100 * float(np.sqrt(v)), 1) for n, v in sorted(zip(names, e.between), key=lambda x: -x[1])})


def settings():
    import json
    return json.loads(SETTINGS.read_text())


def tune_gbm():
    C = Checked("energy", last="2022-12-31")
    org, s, rows = dev(C), settings(), []
    for tag, adj in (("flags only", False), ("effects taken out first", True)):
        P = gbm(C, org, adj, first="2021-07-01", setting=dict(bayes=s["bayes"]))
        rows.append(dict(LightGBM=tag, **score(C, org, P)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(core.RESULTS / "tables/x_festival_check_tuning_gbm.csv", index=False)


def run(model, dates_only=False):
    C = Checked("energy")
    org, s = R.origins(C), {} if dates_only else settings()
    how = dict(bayes=s.get("bayes"))
    tag = "L2dates" if dates_only else "L2fest"
    if model == "ridge":
        P = ridge(C, org, effects(C, **how))
    else:
        P = gbm(C, org, bool(s.get("gbm_adjusted")), setting=how)
    R.save(f"energy_{model}_{tag}", C, org, P)


def foundation(name, per=8):
    """One of the three foundation models with the new stage 1; otherwise as in the main study (last 730 days, median)."""
    from pathlib import Path
    import fm as Z
    import make_fm_inputs as M
    C, s = Checked("energy"), settings()
    org = R.origins(C)
    eff = effects(C, bayes=s["bayes"])
    Y, X, E = C.ly.to_numpy(), [], np.full((len(org), len(C.names), core.H), np.nan)
    for i in range(0, len(org), R.EVERY):
        block = org[i:i + R.EVERY]
        b, lo, hi = eff.fit(block[0]), block[0] - M.CTX + 1, min(block[0] + R.EVERY - 1, C.n - 1)
        X.append(np.stack([Y[lo:hi + 1, j] - eff.X[a][lo:hi + 1] @ b[a] for j, a in enumerate(C.names)], 1))
        for h in R.HS:
            for j, a in enumerate(C.names):
                E[i:i + len(block), j, h - 1] = np.concatenate([C.flags[a][block + h], C.hinges("forecast", h)[a][block + h]], 1) @ b[a]
    root = Path(os.environ.get("FM_MODELS", core.ROOT / "models")) / {"chronos2": "chronos-2", "timesfm3": "timesfm-3.0-pytorch", "chronos3s": "chronos-3-small"}[name]
    m = {"chronos2": lambda: Z.Chronos2(str(root)), "chronos3s": lambda: Z.Chronos3(str(root), "chronos3s"), "timesfm3": lambda: Z.TimesFM3(str(root), batch=40 * per)}[name]()
    med, t0 = np.full((len(org), len(C.names), core.H), np.nan), time.time()
    part = Path(os.environ["KEEP_PARTS"]) / f"festival_{name}.npz" if "KEEP_PARTS" in os.environ else None
    if part and part.exists():
        med = np.load(part)["med"]
    todo = [i for i in range(len(org)) if C.idx[org[i]] >= pd.Timestamp("2022-12-18") and not np.isfinite(med[i, 0, 0])]      # the first scored day is 1 January 2023
    for a in range(0, len(todo), per):
        ii = todo[a:a + per]
        H = [X[i // R.EVERY][i % R.EVERY:i % R.EVERY + M.CTX, j] for i in ii for j in range(len(C.names))]
        assert all(len(x) == M.CTX for x in H)
        med[ii] = m(H, batch=40 * per)[:, :, 4].reshape(len(ii), len(C.names), core.H)
        if a // per % 20 == 19:
            print(name, a + per, "of", len(todo), round((time.time() - t0) / 60), "min", flush=True)
            if part:
                np.savez(part, med=med)
    R.save(f"energy_{name}_L2fest", C, org, med + E)


def area_days(C, org, old=True):
    """Masks [origin, area, horizon]: days with any festival flag in either calendar, and days whose flags differ between the calendars."""
    a, _ = flags_by_area(C.long, False)
    b, _ = flags_by_area(C.long, True)
    T = np.minimum(org[:, None] + np.arange(1, core.H + 1)[None], len(C.long) - 1)
    fest = np.stack([((a[s][:, 1:] > 0) | (b[s][:, 1:] > 0)).any(1)[T] for s in core.ALL34], 1)
    other = np.stack([(a[s] != b[s]).any(1)[T] for s in core.ALL34], 1)
    return fest, other, a, b, T


def change(x, y, draws=2000, block=28, seed=0):
    """100 * (sum x / sum y - 1) over the last axes, with a moving-block bootstrap over the days (first axis)."""
    on = np.isfinite(x) & np.isfinite(y)
    a, b = np.where(on, x, 0).sum(1), np.where(on, y, 0).sum(1)
    n, rng = len(a), np.random.default_rng(seed)
    i = (rng.integers(0, n - block + 1, (draws, int(np.ceil(n / block))))[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    r = 100 * (a[i].sum(1) / b[i].sum(1) - 1)
    return 100 * (a.sum() / b.sum() - 1), *np.nanpercentile(r, [2.5, 97.5])


def analyse():
    """Old against checked calendar and effects, two and seven days ahead: every member and the system; single festivals; the corrected days by state."""
    import analysis as A
    import combine as K
    C = context.Context("energy")
    org = R.origins(C)
    F = A.Frame(C, org)
    fest, other, a, b, T = area_days(C, org)
    old = {m: K.load("energy", m, "L2") for m in ("ridge", "gbm", "chronos2", "timesfm3", "chronos3s")}
    new = {m: K.load("energy", m, "L2fest") for m in old}
    for d in (old, new):
        d["fm"] = np.mean([d.pop(m) for m in ("chronos2", "timesfm3", "chronos3s")], axis=0)
        d["system"] = np.mean([d["ridge"], d["gbm"], d["fm"]], axis=0)
    pairs = {("dates only", m): (K.load("energy", m, "L2dates"), old[m]) for m in ("ridge", "gbm")} | {("all changes", m): (new[m], old[m]) for m in ("ridge", "gbm", "fm", "system")}
    rows = []
    for (what, m), (P, Q) in pairs.items():
        for h in (1, 2, 7):
            x, y = F.scaled(P)[:, :34, h - 1], F.scaled(Q)[:, :34, h - 1]
            sx, sy = ((np.exp(Z[:, :34, h - 1]) - F.Y[:, :34, h - 1]) / F.scale[:, :34] for Z in (P, Q))
            for tag, on in (("all days", np.ones(x.shape, bool)), ("festival days", fest[:, :, h - 1]), ("other days", ~fest[:, :, h - 1]), ("corrected days", other[:, :, h - 1])):
                u, v = np.where(on, x, np.nan), np.where(on, y, np.nan)
                c, lo, hi = change(u, v)
                rows.append(dict(what=what, model=m, horizon=h, series="34 areas", days=tag, n=int(np.isfinite(u).sum()), old=np.nanmean(v), new=np.nanmean(u), change=c, low=lo, high=hi,
                                 bias_old=np.nanmean(np.where(on & np.isfinite(y), sy, np.nan)), bias_new=np.nanmean(np.where(on & np.isfinite(x), sx, np.nan))))
            x, y = F.pct(P)[:, 39:, h - 1], F.pct(Q)[:, 39:, h - 1]
            f = F.festival[:, h - 1][:, None]
            for tag, on in (("all days", np.ones(x.shape, bool)), ("festival days", f), ("other days", ~f)):
                u, v = np.where(on, x, np.nan), np.where(on, y, np.nan)
                c, lo, hi = change(u, v)
                rows.append(dict(what=what, model=m, horizon=h, series="India", days=tag, n=int(np.isfinite(u).sum()), old=np.nanmean(v), new=np.nanmean(u), change=c, low=lo, high=hi))
    d = pd.DataFrame(rows)
    d.to_csv(core.RESULTS / "tables/x_festival_check.csv", index=False)
    print(d[d.horizon == 2].round(3).to_string())
    t = A.test(F, new["system"], old["system"], 2)
    print("system, two days ahead, areas: one-sided p", t["p"], "days", t["days"])
    # the change of the forecast put on top of the system with all additions, in which the three members have together the weight 3/4
    from primary import operator_error
    plus = K.load("energy", "additions", "L3")
    both = plus + .75 * (new["system"] - old["system"])
    w = {k: np.load(core.DATA / f"weather_{k}.npz")["fc"] for k in ("mean", "ecmwf")}
    big = [C.names.index(x) for x, on in zip(np.load(core.DATA / "weather_mean.npz")["areas"], (np.abs(w["mean"] - w["ecmwf"]) > 1e-6).any((0, 1))) if on]
    L, rows = A.Frame(C, org, first="2024-07-15"), []
    for h in (2, 7):
        for cut, tag in ((big, "23 large areas"), (slice(0, 34), "34 areas"), (slice(39, 40), "India")):
            for name, base in (("BharatLoad", old["system"]), ("all additions", plus)):
                c, lo, hi = A.rel_ci(L, both, base, h, series=cut, draws=2000)
                rows.append(dict(horizon=h, series=tag, against=name, days=int(np.isfinite(L.scaled(both)[:, 39, h - 1]).sum()), MASE_base=np.nanmean(L.scaled(base)[:, cut, h - 1]), MASE=np.nanmean(L.scaled(both)[:, cut, h - 1]),
                                 MAPE_base=np.nanmean(L.pct(base)[:, cut, h - 1]), MAPE=np.nanmean(L.pct(both)[:, cut, h - 1]), change=c, low=lo, high=hi, p=A.test(L, both, base, h, series=cut)["p"]))
    op = operator_error(F)
    e = [L.pct(z)[:, 39, 1] for z in (old["system"], plus, both)]
    ok = np.isfinite(op) & np.isfinite(e).all(0)
    rows.append(dict(horizon=2, series="India, days with a published error", against="operator", days=int(ok.sum()), MAPE_base=op[ok].mean(), MAPE=e[2][ok].mean(), change=e[1][ok].mean(), low=e[0][ok].mean()))
    d = pd.DataFrame(rows)
    d.to_csv(core.RESULTS / "tables/x_festival_check_together.csv", index=False)
    print(d.round(3).to_string())
    # single festivals, two days ahead: the days of a festival in either calendar
    cols = [f"{f}{k:+d}" if k else f for f, (_, _, o) in festivals.EVENTS.items() for k in o]
    x, y = F.scaled(new["system"])[:, :34, 1], F.scaled(old["system"])[:, :34, 1]
    x1, y1 = F.scaled(new["ridge"])[:, :34, 1], F.scaled(old["ridge"])[:, :34, 1]
    sx, sy = ((np.exp(Z[:, :34, 1]) - F.Y[:, :34, 1]) / F.scale[:, :34] for Z in (new["system"], old["system"]))
    rows = []
    for f in festivals.EVENTS:
        k = [1 + i for i, c in enumerate(cols) if c == f or c.startswith((f + "+", f + "-"))]
        on = np.stack([((a[s][:, k] > 0) | (b[s][:, k] > 0)).any(1)[T[:, 1]] for s in core.ALL34], 1) & np.isfinite(x)
        g = lambda e: float(np.nanmean(np.where(on, e, np.nan)))
        rows.append(dict(festival=f, area_days=int(on.sum()), old=g(y), new=g(x), change=100 * (g(x) / g(y) - 1), bias_old=g(sy), bias_new=g(sx), ridge_old=g(y1), ridge_new=g(x1)))
    d = pd.DataFrame(rows).sort_values("old", ascending=False)
    d.to_csv(core.RESULTS / "tables/x_festival_check_days.csv", index=False)
    print(d.round(3).to_string())
    # the corrections one by one: percentage error of the areas concerned on the days whose flags differ
    fix, pn, po = corrections(), F.pct(new["system"])[:, :34, 1], F.pct(old["system"])[:, :34, 1]
    rn, ro = F.pct(K.load("energy", "ridge", "L2dates"))[:, :34, 1], F.pct(old["ridge"])[:, :34, 1]
    day, rows = C.long[T[:, 1]], []
    for (f, o, n), g in fix[fix.old >= "2023-01-01"].groupby(["family", "old", "new"]):
        k = [1 + i for i, c in enumerate(cols) if c == f or c.startswith((f + "+", f + "-"))]
        near = np.abs((day - o).days) <= 12
        for s in g.area:
            j = core.ALL34.index(s)
            on = near & (a[s][T[:, 1]][:, k] != b[s][T[:, 1]][:, k]).any(1)
            rows.append(dict(festival=f, year=o.year, area=s, days=int(on.sum()), ridge_old=np.nanmean(ro[on, j]), ridge_dates=np.nanmean(rn[on, j]), system_old=np.nanmean(po[on, j]), system_new=np.nanmean(pn[on, j])))
    d = pd.DataFrame(rows)
    d.to_csv(core.RESULTS / "tables/x_festival_check_corrections.csv", index=False)
    print(d.groupby(["festival", "year"])[["ridge_old", "ridge_dates", "system_old", "system_new"]].mean().round(2).to_string())
    # signed errors of the members on the main days of the large festivals, date of the area in the checked calendar
    rows = []
    for f in ("holi", "diwali", "diwali+1", "sankranti", "independence_day", "dussehra"):
        k = 1 + cols.index(f)
        for j, s in enumerate(core.ALL34):
            on = np.flatnonzero((b[s][T[:, 1], k] > 0) & F.test[:, 1])
            for v, P in (("old", old), ("new", new)):
                for m in ("ridge", "gbm", "fm", "system"):
                    rows += [dict(festival=f, area=s, day=str(F.date[i, 1]), model=m, version=v, error=100 * (np.exp(P[m][i, j, 1]) / F.Y[i, j, 1] - 1)) for i in on]
    pd.DataFrame(rows).to_csv(core.RESULTS / "tables/x_festival_check_members.csv", index=False)
    # the demand itself on both dates: difference from the same weekday one and two weeks before and after
    rows = []
    for r in fix.itertuples():
        x = C.ly[r.area].to_numpy()
        x = 100 * np.expm1(x - core.ref_mean(x, C.n))
        k = pd.Timedelta(days=6 if r.family == "chhath" else 0)
        v = [x[C.pos(z + k)] if C.idx[0] <= z + k <= C.idx[-1] else np.nan for z in (r.old, r.new)]
        rows.append(dict(festival=r.family, area=r.area, old=(r.old + k).date(), new=(r.new + k).date(), demand_old_date=v[0], demand_new_date=v[1]))
    pd.DataFrame(rows).to_csv(core.RESULTS / "tables/x_festival_check_demand.csv", index=False)
    print(d[d.area.isin(["Tamil Nadu", "Andhra Pradesh", "Telangana", "Karnataka", "Bihar", "Jharkhand", "West Bengal", "Maharashtra", "Rajasthan", "UP", "Kerala"])].round(1).to_string())


if __name__ == "__main__":
    a = sys.argv[1:]
    {"build": build, "same": same, "tune": tune, "tune_bayes": tune_bayes, "tune_gbm": tune_gbm, "ridge": lambda: run("ridge", "dates" in a), "gbm": lambda: run("gbm", "dates" in a), "fm": lambda: foundation(a[1]), "analyse": analyse}[a[0]]()

"""Exploratory: the same models with demand from 2013 on instead of 2019 (six more years of every festival).

python long_history.py fetch      measured daily mean temperature, December 2012 to March 2019, main place of each of the 34 areas (Open-Meteo archive)
python long_history.py build      state energy 2013 to 2018 from the table of Hunt and Bloomfield (data/raw), festival variables of these years
python long_history.py check      stage 1 without the old years must equal the main system
python long_history.py ridge      ridge model, levels L1 and L2          python long_history.py gbm    LightGBM, level L2
python long_history.py fm         foundation models: effects of the target days from the longer stage 1
python long_history.py analyse    tables x_long_history.csv, x_long_history_festivals.csv
Settings are those of the main system. Forecast files: results/ops_v1/pred/energy_{ridge-long,gbm-long,shift-long}_{L1,L2}.npz
"""
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import context
import core
import run_local as R

FILE_T = core.DATA / "source/temperature_2013_2018.csv.gz"
FILE_Y = core.DATA / "energy_2013_2018_GWh.csv"
START, END = pd.Timestamp("2013-01-01"), pd.Timestamp("2018-12-30")            # the main panel begins on 31 December 2018
NAMES = {"Uttar Pradesh": "UP", "Madhya Pradesh": "MP", "Himachal Pradesh": "HP", "Jammu and Kashmir": "J&K(UT) & Ladakh(UT)", "Damodar Valley Corporation": "DVC"}


def places():
    p = pd.read_csv(io.BytesIO(zipfile.ZipFile(core.DATA / "source/weather_archive.zip").read("points.csv")))
    return p.sort_values("tier").drop_duplicates("area").set_index("area").loc[core.ALL34]


def fetch(start="2012-12-01", end="2019-03-31"):
    """One request per place (about 165 of the service's units), in two hours because of its limit of 5,000 units an hour."""
    import requests
    done = pd.read_csv(FILE_T) if FILE_T.exists() else pd.DataFrame(columns=["area", "date", "mean"])
    parts = [done]
    for a, p in places().iterrows():
        if (done.area == a).any():
            continue
        q = dict(latitude=p.lat, longitude=p.lon, start_date=start, end_date=end, daily="temperature_2m_mean", timezone="Asia/Kolkata")
        for k in range(8):                                  # a request that takes too long still runs at the service: wait before the next one
            try:
                r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=q, timeout=240)
                if r.status_code == 200 or "concurrent" not in r.text:
                    break
            except requests.exceptions.RequestException as x:
                r = None
            print(a, "wait", "" if r is None else r.text[:80], flush=True); time.sleep(75)
        if r is None or r.status_code != 200:
            print(a, "not loaded; run again later", "" if r is None else r.text[:300], flush=True); break
        j = r.json()["daily"]
        parts.append(pd.DataFrame(dict(area=a, date=j["time"], mean=j["temperature_2m_mean"])))
        pd.concat(parts).to_csv(FILE_T, index=False)
        print(a, len(j["time"]), "days, missing", sum(v is None for v in j["temperature_2m_mean"]), flush=True)
        time.sleep(18)


def build():
    """Energy per area; a day counts as missing when no report exists or when the value is far from its neighbours of the same weekday."""
    d = pd.read_csv(core.ROOT / "data/raw/corrected_daily_energy_met_MU.csv")
    d["Date"] = pd.to_datetime(d.Date)
    d = d.set_index("Date").sort_index().rename(columns=NAMES)
    d = d[~d.index.duplicated()].loc[START:END].reindex(pd.date_range(START, END))
    d["DNHDDPDCL"] = d["Dadra and Nagar Haveli"] + d["Daman and Diu"]
    y = d[core.ALL34].where(d[core.ALL34] > 0)
    l = np.log(y)
    ref = pd.concat([l.shift(k) for k in (-14, -7, 7, 14)]).groupby(level=0).median()
    r = l - ref
    wild = r.abs() > np.maximum(.35, 8 * (r - r.median()).abs().median())
    y = y.mask(wild)
    print("days", len(y), "without report", int(d.Delhi.isna().sum()), "values dropped as wild per area", wild.sum()[wild.sum() > 0].to_dict())
    y.round(2).rename_axis("date").to_csv(FILE_Y)


class LongContext(context.Context):
    """The data of the main system with the years 2013 to 2018 in front."""

    def __init__(self, old=True):
        import festivals
        super().__init__("energy")
        self.known = pd.DataFrame(True, index=self.idx, columns=self.names)
        if not old:
            return
        n_new, new_long = self.n, self.long
        y = pd.read_csv(FILE_Y, index_col=0, parse_dates=True)
        have = y.notna()
        y = y.fillna(y.shift(7)).fillna(y.shift(14)).ffill().bfill()                   # only as input of later days, never as a target
        have.loc[:"2014-06-01", "Telangana"] = False                                   # part of Andhra Pradesh before June 2014: filled above, never a target, not added to the totals
        once = y.copy()
        once.loc[:"2014-06-01", "Telangana"] = 0.0
        tot = {**{g: once[m].sum(axis=1) for g, m in core.AREAS.items()}, "India": once[core.ALL34].sum(axis=1)}
        most = lambda m: have[[a for a in m if a != "Telangana"]].mean(axis=1) > .9
        y = y.assign(**tot)[self.names]
        have = have.assign(**{g: most(m) for g, m in core.AREAS.items()}, India=most(core.ALL34))[self.names]
        self.known = pd.concat([have, self.known])
        self.Yin = pd.concat([y, self.Yin[self.names]])
        self.Yact = pd.concat([y * np.nan, self.Yact[self.names]])
        self.idx = self.Yin.index
        assert (np.diff(self.idx.values) == np.timedelta64(1, "D")).all()
        self.n = len(self.idx)
        self.long = pd.date_range(self.idx[0], new_long[-1])
        self.ly = np.log(self.Yin)
        ow = core.shares(y.reindex(pd.date_range(START, END)).fillna(0.0))
        self.w = pd.concat([ow, self.w])
        t = festival_table(festivals)
        old_days = self.long[self.long <= END]
        self.typed_df = pd.concat([festivals.typed_columns(old_days, t)[self.typed_df.columns], self.typed_df])
        self.typed = self.typed_df.to_numpy(float)
        po = festivals.pooled_columns(old_days)
        op = core.aggregate({a: po[a].to_numpy(float)[:, None] for a in core.ALL34}, ow, old_days)
        self.pooled = {s: np.concatenate([op[s], v]) for s, v in self.pooled.items()}
        T = pd.read_csv(FILE_T, parse_dates=["date"]).pivot(index="date", columns="area", values="mean")[core.ALL34]
        obs = pd.concat([T.loc["2012-12-01":END], self.obs]).reindex(pd.date_range("2012-12-01", new_long[-1]))
        fc = {h: f.reindex(obs.index) for h, f in self.W.fc.items()}
        full = core.Weather(obs, fc, knots=self.W.knots)
        self.W, self._area, self._series = full, {}, {}
        self.obs = obs
        self._cut = obs.index.get_loc(self.long[0])

    def _path_cut(self, x):
        return x[self._cut:] if hasattr(self, "_cut") else x

    def hinges(self, mode, h=1):
        if not hasattr(self, "_cut"):
            return super().hinges(mode, h)
        key = (mode, 1 if mode == "perfect" else h)
        if key not in self._area:
            fa = {a: self._path_cut(v) for a, v in self.W.features(mode, key[1]).items()}
            self._area[key] = core.aggregate(fa, self.w, self.long)
        return self._area[key]

    def temps(self, mode, h=1):
        if not hasattr(self, "_cut"):
            return super().temps(mode, h)
        key = (mode, 1 if mode == "perfect" else h)
        if key not in self._series:
            T0, T1, T2, T3 = [x.iloc[self._cut:] for x in self.W.path(mode, key[1])]
            T23 = (T2 + T3) / 2
            out = core.aggregate({a: np.stack([T0[a], T1[a], T23[a]], 1) for a in core.ALL34}, self.w, self.long)
            if "last7" not in self._series:
                l7 = self.obs.rolling(7, min_periods=1).mean().iloc[self._cut:]
                g = core.aggregate({a: l7[a].to_numpy()[:, None] for a in core.ALL34}, self.w, self.long)
                self._series["last7"] = {s: v[:, 0] for s, v in g.items()}
            out["last7"] = self._series["last7"]
            self._series[key] = out
        return self._series[key]


def festival_table(festivals):
    """Dates of the same festivals for 2012 to 2019 from the same library."""
    keep = festivals.YEARS
    try:
        festivals.YEARS = range(2012, 2020)
        t = festivals.main_dates()
    finally:
        festivals.YEARS = keep
    n = t[(t.date >= START) & (t.date <= END)].groupby([t.family, t.date.dt.year]).size().unstack(fill_value=0)
    if (n[list(range(2013, 2019))] == 0).any().any():
        print("no date in some years:", n[(n == 0).any(axis=1)].to_string())
    return t


def effects(C, level):
    """Stage 1 on the measured demand only: days that were filled in are left out."""
    n = C.n
    we = {s: v[:n] for s, v in C.hinges("perfect").items()} if level.startswith("L2") else None
    ly = C.ly.where(C.known)
    return core.Effects(ly, C.typed[:n], {s: C.pooled[s][:n] for s in C.names}, we, **R.EFFECTS)


def check():
    """Without the old years the class must give the main system; with them the overlap of the inputs must be the same."""
    a, b = context.Context("energy"), LongContext()
    k = b.idx.get_loc(a.idx[0])
    assert np.allclose(a.ly.to_numpy(), b.ly.iloc[k:].to_numpy())
    assert (a.typed == b.typed[k:]).all() and all(np.allclose(a.pooled[s], b.pooled[s][k:]) for s in a.names)
    for m, h in (("perfect", 1), ("forecast", 2), ("forecast", 9)):
        x, y = a.hinges(m, h), b.hinges(m, h)
        q = [float(np.nanmax(np.abs(x[s][20:] - y[s][k + 20:]))) for s in a.names]
        x, y = a.temps(m, h), b.temps(m, h)
        q += [float(np.nanmax(np.abs(x[s][20:] - y[s][k + 20:]))) for s in a.names]
        print(m, h, "largest difference of the temperature inputs", max(q))
        assert max(q) < 1e-4                          # the main file stores single precision
    e0, t = R.make_effects(a, "L2"), a.idx.get_loc(pd.Timestamp("2024-01-10"))
    c = LongContext(old=False)
    e1 = effects(c, "L2")
    d = max(float(np.abs(e0.fit(t)[s] - e1.fit(t)[s]).max()) for s in a.names)
    print("stage 1 without the old years, largest difference of a coefficient:", d); assert d < 1e-9
    T = b.obs.loc["2018-12-01":"2018-12-30"]; z = pd.read_csv(FILE_T, parse_dates=["date"]).pivot(index="date", columns="area", values="mean")
    o = a.obs.loc["2019-01-01":"2019-03-31"]
    print("measured temperature, new download against main file, January to March 2019, mean absolute difference (degC):")
    print((z.loc[o.index, core.ALL34] - o).abs().mean().round(2).to_dict())


def ridge():
    import two_stage
    from threadpoolctl import threadpool_limits
    C = LongContext()
    org = R.origins(C)
    with threadpool_limits(1):
        for level, mode in (("L1", None), ("L2", "forecast")):
            w = {h: C.hinges(mode, h) for h in R.HS} if mode else None
            P = two_stage.run(C.ly, effects(C, level), None, w, C.typed, C.pooled, org, R.HS, every=R.EVERY, **R.RIDGE)
            R.save(f"energy_ridge-long_{level}", C, org, P)


def fm():
    """The foundation models keep their input; only the effects that are put back come from the longer stage 1."""
    from fm_effects import target_effects
    a, C = context.Context("energy"), LongContext()
    oa, oc = R.origins(a), R.origins(C)
    for level in ("L1", "L2"):
        m = "forecast" if level == "L2" else None
        e0 = target_effects(a, oa, level, modes=[m])[m]
        e1 = target_effects(C, oc, level, eff=effects(C, level), modes=[m])[m]
        R.save(f"energy_shift-long_{level}", C, oc, e1 - e0)


def gbm(keep=.35, rounds=500):
    import gbm as G
    C = LongContext()
    org = R.origins(C)
    known = C.known.to_numpy()
    free = R.lockdown_mask(C.idx)
    allo = np.array([i for i in range(40, C.n - 1) if free[i]])
    rng = np.random.default_rng(1)
    pos = np.full(C.n, -1); pos[org] = np.arange(len(org))
    P = np.full((len(org), len(C.names), core.H), np.nan)
    q = list(pd.date_range(R.FIRST, "2027-01-01", freq="QS"))
    for a, b in zip(q, q[1:]):
        u = C.idx.get_indexer([a])[0] - 1
        oo = org[(org > u) & (C.idx[org] < b)]
        part = Path(os.environ["KEEP_PARTS"]) / f"gbm_long_{a.date()}.npz" if "KEEP_PARTS" in os.environ else None
        if part and part.exists():
            z = np.load(part)
            P[pos[oo]] = z["P"]; rng.bit_generator.state = json.loads(str(z["state"])); continue
        t0, rows = time.time(), 0
        for g in R.GROUPS:
            kp = min(1.0, keep * 14 / (len(g) * 2.5))
            tr = pd.concat([G.table(C.ly, C.pooled, C.typed, lambda h: C.temps("perfect"), None, allo[allo + h <= u], [h], C.names, True, rng, kp, ("fest", "temp")) for h in g], ignore_index=True)
            tr = tr[known[(tr["_o"] + tr["h"]).to_numpy(), tr["_j"].to_numpy()] & np.isfinite(tr["_z"].to_numpy())]
            rows += len(tr)
            m, cols = G.fit(tr, rounds=rounds)
            te = G.table(C.ly, C.pooled, C.typed, lambda h: C.temps("forecast", h), None, oo, list(g), C.names, False, use=("fest", "temp"))
            p = m.predict(te[cols].to_numpy(np.float32), num_threads=G.PARAMS["num_threads"]) + te["_L"].to_numpy()
            P[pos[te["_o"].to_numpy()], te["_j"].to_numpy(), te["h"].to_numpy() - 1] = p
        if part:
            np.savez(part, P=P[pos[oo]], state=json.dumps(rng.bit_generator.state))
        print("longer history", a.date(), rows, "rows", round(time.time() - t0), "s", flush=True)
    R.save("energy_gbm-long_L2", C, org, P)


def analyse():
    import analysis as A
    import combine as K
    import secondary as S
    C, F = S.frame("energy")
    L = lambda m, l="L2": K.load("energy", m, l)
    main = {"ridge": L("ridge"), "LightGBM": L("gbm"), "FM": K.fm("energy", "L2")}
    new = {"ridge": L("ridge-long"), "LightGBM": L("gbm-long"), "FM": main["FM"] + L("shift-long")}
    mean = lambda d: np.mean([d[m] for m in ("ridge", "LightGBM", "FM")], axis=0)
    main["combination"], new["combination"] = mean(main), mean(new)
    year = pd.DatetimeIndex(F.date.ravel()).year.to_numpy().reshape(F.date.shape)
    rows = []
    for m in ("ridge", "LightGBM", "FM", "combination"):
        for h in (1, 2, 7, 14):
            for tag, on in (("all days", np.ones(F.date.shape, bool)), ("festival days", F.festival), ("other days", ~F.festival), *((f"festival days {y}", F.festival & (year == y)) for y in (2023, 2024, 2025, 2026))):
                for s, name in ((S.AREAS, "areas"), (S.INDIA, "India")):
                    r = dict(model=m, horizon=h, days=tag, series=name)
                    for k, P in (("from 2019", main[m]), ("from 2013", new[m])):
                        e = np.where(on[:, None], F.scaled(P), np.nan); p = np.where(on[:, None], F.pct(P), np.nan)
                        r[f"MASE {k}"], r[f"MAPE {k}"] = np.nanmean(e[:, s, h - 1]), np.nanmean(p[:, s, h - 1])
                    r["change"], r["low"], r["high"] = A.rel_ci(F, new[m], main[m], h, series=s, mask=on, draws=2000)
                    rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(core.RESULTS / "tables/x_long_history.csv", index=False)
    print(d[(d.horizon == 2)].round(3).to_string())
    T = np.minimum(F.org + 2, len(C.long) - 1)
    rows = []
    for f in dict.fromkeys(c[:-2] if c[-2] in "+-" else c for c in C.typed_df.columns):
        cols = [j for j, c in enumerate(C.typed_df.columns) if (c[:-2] if c[-2] in "+-" else c) == f]
        on = (C.typed[T][:, cols] > 0).any(1) & F.test[:, 1]
        e = {k: np.nanmean(F.scaled(P["combination"])[on][:, S.AREAS, 1]) for k, P in (("from 2019", main), ("from 2013", new))}
        i = {k: np.nanmean(F.pct(P["combination"])[on][:, 39, 1]) for k, P in (("from 2019", main), ("from 2013", new))}
        rows.append(dict(festival=f, days=int(on.sum()), **{f"MASE {k}": v for k, v in e.items()}, change=100 * (e["from 2013"] / e["from 2019"] - 1), **{f"India {k}": v for k, v in i.items()}))
    d = pd.DataFrame(rows).sort_values("MASE from 2019", ascending=False)
    d.to_csv(core.RESULTS / "tables/x_long_history_festivals.csv", index=False)
    print(d.round(3).to_string())


if __name__ == "__main__":
    globals()[sys.argv[1]]()

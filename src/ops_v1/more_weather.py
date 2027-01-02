"""Four more weather models (exploratory, rules in docs/ops_v1/PROTOCOL_CHANGES.md, 2 January 2027).

python more_weather.py pack FOLDER   the files of download_official.py -> source/weather_more_models.csv.gz
python more_weather.py weather       corrected forecasts and means of several models: weather_w-NAME.npz, table x_more_weather_temperature
python more_weather.py shifts        ridge and foundation models with these inputs
python more_weather.py gbm [NAMES]   LightGBM with these inputs
python more_weather.py analyse       table x_more_weather
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import context
import core
import explore as X
import run_local as R
import weather_build as WB

NEW = {"icon": "icon_global", "gem": "gem_global", "jma": "jma_gsm", "aifs": "ecmwf_aifs025_single"}
SETS = {"icon": ("icon",), "gem": ("gem",), "jma": ("jma",), "five": ("icon", "gem", "jma"), "fivew": ("icon", "gem", "jma"), "six": ("icon", "gem", "jma", "aifs"), "aifs": ("aifs",), "sixw": ("icon", "gem", "jma", "aifs")}
LATE = ("six", "aifs", "sixw")                                                # sets with AIFS, scored from August 2025; the last two were added after the first results
NAMES = {"both": "GFS and ECMWF", "icon": "with ICON", "gem": "with GEM", "jma": "with JMA", "five": "five models", "fivew": "five models, weighted", "six": "six models", "aifs": "with AIFS", "sixw": "six models, weighted"}
SIX_FROM = "2025-08-01"
TAB = core.RESULTS / "tables"
OUT = core.DATA / "source/weather_more_models.csv.gz"


def pack(folder):
    out = []
    for k, name in NEW.items():
        d = pd.concat([pd.read_csv(f) for f in sorted(Path(folder).glob(f"{name}_2*.csv.gz"))], ignore_index=True)
        for h in range(1, 8):                                                     # a daily mean needs at least 20 of 24 hours
            d.loc[d[f"n{h}"] < 20, f"lead{h}"] = np.nan
        d = d[["id", "date"] + [f"lead{h}" for h in range(1, 8)]].dropna(how="all", subset=[f"lead{h}" for h in range(1, 8)])
        assert not d.duplicated(["id", "date"]).any()
        print(k, len(d), d.date.min(), d.date.max(), "places", d.id.nunique(), "share of days with a value, by lead", d.groupby("id").count().mean().div((pd.Timestamp(d.date.max()) - pd.Timestamp(d.date.min())).days + 1).round(3).to_dict())
        out.append(d.assign(model=k))
    pd.concat(out)[["model", "id", "date"] + [f"lead{h}" for h in range(1, 8)]].to_csv(OUT, index=False)


def weather():
    pts, _, _, e, _ = WB.read_archive(WB.SRC / "weather_archive.zip")
    d = pd.read_csv(OUT, parse_dates=["date"])
    z, ec = np.load(core.DATA / "weather_mean.npz"), np.load(core.DATA / "weather_ecmwf.npz")["fc"].astype(float)
    idx = pd.DatetimeIndex(z["dates"].astype("datetime64[D]"))
    F = lambda a: pd.DataFrame(a.astype(float), index=idx, columns=list(z["areas"]))
    obs, normal, gfs = F(z["obs"]), F(z["normal"]), z["fc"].astype(float)
    last = obs.dropna(how="all").index[-1]
    f = {"gfs": gfs, "ecmwf": np.where(np.abs(ec - gfs) > 1e-6, ec, np.nan)}       # areas and days without ECMWF hold the GFS value in the file
    for k in NEW:
        raw = {h: WB.area_means(d[d.model == k].rename(columns={f"lead{h}": "v"})[["id", "date", "v"]], pts, "v", idx) for h in range(1, 8)}
        end = 6 if k == "icon" else 7
        out = []
        for h in range(1, core.H + 1):
            r = raw[h] if h <= end else (raw[end] - normal).shift(h - end) + normal
            out.append(WB.correct(r, obs, normal, h).to_numpy())
        f[k] = np.stack(out)
    big = [list(z["areas"]).index(a) for a in pts[pts.id.isin(e.id)].area.unique()]
    y = obs.to_numpy()
    ident = dict(dates=z["dates"], areas=z["areas"], obs=z["obs"], normal=z["normal"])
    M = {"both": np.nanmean(np.stack([f["gfs"], f["ecmwf"]]), 0)}
    for s, new in SETS.items():
        a = np.stack([f[m] for m in ("gfs", "ecmwf", *new)])
        w = np.ones_like(a)
        if s in ("fivew", "sixw"):                                                          # inverse mean squared error of the last 180 known days; less than 60 such days: average weight
            for m in range(len(a)):
                for h in range(1, core.H + 1):
                    q = pd.DataFrame((a[m, h - 1] - y) ** 2).shift(h).rolling(180, min_periods=60).mean().to_numpy()
                    w[m, h - 1] = 1 / q
            w = np.where(np.isfinite(w), w, np.nanmean(w, 0))
            w = np.where(np.isfinite(w), w, 1.0)
        w = np.where(np.isfinite(a), w, 0.0)
        M[s] = (w * np.nan_to_num(a)).sum(0) / w.sum(0)
        out = gfs.copy(); out[:, :, big] = M[s][:, :, big]
        np.savez_compressed(core.DATA / f"weather_w-{s}.npz", fc=out.astype(np.float32), **ident)
    ref = np.load(core.DATA / "weather_both.npz")["fc"]
    print("mean of GFS and ECMWF as in the file, largest difference", float(np.abs(M["both"][:, :, big] - ref[:, :, big])[:, np.asarray(idx >= X.FROM)].max()))
    rows = []
    for part, a in (("from July 2024", X.FROM), ("from August 2025", pd.Timestamp(SIX_FROM))):
        on = np.asarray((idx >= a) & (idx <= last))
        for h in range(1, core.H + 1):
            have = np.isfinite(y[on][:, big])
            for m in ("gfs", "ecmwf", "icon", "gem", "jma") + (("aifs",) if part != "from July 2024" else ()):
                have &= np.isfinite(f[m][h - 1][on][:, big])
            rows.append(dict(days=part, lead=h, n=int(have.sum()), **{m: float(np.sqrt(np.mean((v[h - 1][on][:, big] - y[on][:, big])[have] ** 2))) for m, v in {**f, **{"set " + k: x for k, x in M.items()}}.items() if not (part == "from July 2024" and m.replace("set ", "") in LATE)}))
    t = pd.DataFrame(rows); t.to_csv(TAB / "x_more_weather_temperature.csv", index=False)
    print(t[t.lead <= 8].round(3).to_string())


def contexts():
    return {"gfs": context.Context("energy", weather_file="weather_mean.npz"), "both": context.Context("energy", weather_file="weather_both.npz"),
            **{s: context.Context("energy", weather_file=f"weather_w-{s}.npz") for s in SETS}}


def shifts():
    from fm_effects import target_effects
    Cs = contexts(); C = Cs["gfs"]
    org = R.origins(C); eff = R.make_effects(C, "L2")
    E = {k: target_effects(c, org, "L2", eff=eff, modes=["forecast"])["forecast"] for k, c in Cs.items()}
    for k in ("both", *SETS):
        R.save(f"energy_shift-w-{k}_L2", C, org, E[k] - E["gfs"])


def gbm(names=""):
    """All sets, or only the named ones (separated by commas); the trees are the same in every run."""
    Cs = contexts(); C = Cs["gfs"]
    Cs = {k: c for k, c in Cs.items() if not names or k in names.split(",")}
    X._quarters(C, R.origins(C), X.FROM, lambda h: C.temps("perfect"), {f"gbm-w-{k}": (lambda h, c=c: c.temps("forecast", h)) for k, c in Cs.items()}, "more weather models" + (" " + names if names else ""))


def analyse():
    import analysis as A
    import combine as K
    import secondary as S
    C, _ = S.frame("energy")
    org = R.origins(C)
    base = {"ridge": K.load("energy", "ridge", "L2"), "FM": K.fm("energy", "L2")}
    f = {k: np.load(core.DATA / f"weather_{k}.npz")["fc"] for k in ("mean", "ecmwf")}
    big = [C.names.index(a) for a, on in zip(np.load(core.DATA / "weather_mean.npz")["areas"], (np.abs(f["mean"] - f["ecmwf"]) > 1e-6).any((0, 1))) if on]
    P = {}
    for k in ("both", *SETS):
        sh = K.load("energy", f"shift-w-{k}", "L2")
        P[k] = {"ridge": base["ridge"] + sh, "FM": base["FM"] + sh, "LightGBM": K.load("energy", f"gbm-w-{k}", "L2")}
        P[k]["combination"] = np.mean([P[k][m] for m in ("ridge", "LightGBM", "FM")], axis=0)
    rows = []
    for first, sets in (("2024-07-15", [s for s in SETS if s not in LATE]), (SIX_FROM, ["five", *LATE])):
        L = A.Frame(C, org, first=first)
        for m in ("ridge", "LightGBM", "FM", "combination"):
            for h in (1, 2, 3, 5, 7):
                for s, tag in ((big, "areas"), ([39], "India")):
                    b = P["both"][m]
                    for k in sets:
                        r = dict(first=first, model=m, horizon=h, series=tag, n_areas=len(s), input=NAMES[k], days=int(np.isfinite(L.scaled(b)[:, 39, h - 1]).sum()),
                                 MASE_both=np.nanmean(L.scaled(b)[:, s, h - 1]), MASE=np.nanmean(L.scaled(P[k][m])[:, s, h - 1]), MAPE_both=np.nanmean(L.pct(b)[:, s, h - 1]), MAPE=np.nanmean(L.pct(P[k][m])[:, s, h - 1]))
                        r["change"], r["low"], r["high"] = A.rel_ci(L, P[k][m], b, h, series=s, draws=2000)
                        rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(TAB / "x_more_weather.csv", index=False)
    old = pd.read_csv(TAB / "x_weather_models.csv").set_index(["model", "horizon", "series"])["MASE both"]            # the earlier test of GFS and ECMWF on the same days
    new = t[(t["first"] == "2024-07-15") & (t.input == NAMES["five"])].set_index(["model", "horizon", "series"]).MASE_both
    print("GFS and ECMWF, trained again: largest difference of the scaled error from the earlier test", float((new - old).abs().max()))
    print(t[t.model == "combination"].drop(columns=["model", "n_areas"]).round(3).to_string())


if __name__ == "__main__":
    {"pack": lambda: pack(sys.argv[2]), "weather": weather, "shifts": shifts, "gbm": lambda: gbm(*sys.argv[2:]), "analyse": analyse}[sys.argv[1]]()

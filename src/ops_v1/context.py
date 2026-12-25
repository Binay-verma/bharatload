"""Everything the models read, in one object: demand, festival flags and weather features for all 40 series."""
import numpy as np
import pandas as pd

import core

FUTURE = 16          # days after the last known demand day that the calendar and the weather must cover


class Context:
    def __init__(self, target="energy", last=None, weather_file="weather_mean.npz", names=None):
        self.target = target
        self.Yin, self.Yact = core.load_panel(target, last)
        self.idx = self.Yin.index
        self.n = len(self.idx)
        self.long = pd.date_range(self.idx[0], self.idx[-1] + pd.Timedelta(days=FUTURE))
        self.names = names or core.SERIES
        self.ly = np.log(self.Yin[self.names])
        energy = self.Yin if target == "energy" else core.load_panel("energy", last)[0]
        self.w = core.shares(energy.reindex(self.long))
        self.typed_df = pd.read_csv(core.DATA / "festival_typed.csv", index_col=0, parse_dates=True).reindex(self.long)
        self.typed = self.typed_df.to_numpy(float)
        po = pd.read_csv(core.DATA / "festival_pooled.csv", index_col=0, parse_dates=True).reindex(self.long)
        self.pooled = core.aggregate({a: po[a].to_numpy(float)[:, None] for a in core.ALL34}, self.w, self.long)
        self.weather_file = weather_file
        if weather_file:
            z = np.load(core.DATA / weather_file)
            d = pd.DatetimeIndex(z["dates"])
            f = lambda a: pd.DataFrame(a, index=d, columns=list(z["areas"])).reindex(self.long)
            obs = f(z["obs"]).copy()
            if last is not None:
                obs.loc[pd.Timestamp(last) + pd.Timedelta(days=1):] = np.nan
            self.obs = obs
            fc = {h: f(z["fc"][h - 1]) for h in range(1, core.H + 1)}
            self.W = core.Weather(obs, fc)
            self._area = {}
            self._series = {}

    # ---- weather features for the two-stage model
    def hinges(self, mode, h=1):
        """dict series -> date x p. mode 'perfect' does not depend on h."""
        key = (mode, 1 if mode == "perfect" else h)
        if key not in self._area:
            fa = self.W.features(mode, key[1])
            for a in fa:
                v = fa[a]
                bad = ~np.isfinite(v).all(1)
                if mode == "perfect":                      # first days without lags, and the unknown future
                    good = np.flatnonzero(~bad)
                    v[:good[0]] = v[good[0]]
                fa[a] = v
            self._area[key] = core.aggregate(fa, self.w, self.long)
        return self._area[key]

    # ---- plain temperatures for LightGBM and the neural network
    def temps(self, mode, h=1):
        key = (mode, 1 if mode == "perfect" else h)
        if key not in self._series:
            T0, T1, T2, T3 = self.W.path(mode, key[1])
            T23 = (T2 + T3) / 2
            fa = {a: np.stack([T0[a], T1[a], T23[a]], 1) for a in core.ALL34}
            out = core.aggregate(fa, self.w, self.long)
            if "last7" not in self._series:
                l7 = self.obs.rolling(7, min_periods=1).mean()
                g = core.aggregate({a: l7[a].to_numpy()[:, None] for a in core.ALL34}, self.w, self.long)
                self._series["last7"] = {s: v[:, 0] for s, v in g.items()}
            out["last7"] = self._series["last7"]
            self._series[key] = out
        return self._series[key]

    def pos(self, date):
        return int(self.idx.get_loc(pd.Timestamp(date)))

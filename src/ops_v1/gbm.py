"""One LightGBM model for all series and horizons, retrained every quarter on days before the origin.

Target: log demand of day T minus the mean log demand of the last seven known days. Weather in training is the observed
weather; at forecast time it is what the arm allows (archived forecast or, for the upper bound, observed).
"""
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

import core

PARAMS = dict(objective="regression_l1", learning_rate=0.05, num_leaves=63, min_data_in_leaf=60, feature_fraction=0.5,
              bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=int(os.environ.get("THREADS", 2)), seed=7, deterministic=True,
              force_row_wise=True, max_bin=127)
ROUNDS = 700


def series_block(a, pooled, dow, doy):
    """Origin-level features that do not depend on the horizon."""
    n = len(a)
    s = pd.Series(a)
    L = s.rolling(7).mean().to_numpy()
    f = {}
    for k in range(7):
        f[f"d{k}"] = s.shift(k).to_numpy() - L
    f["m2"] = s.rolling(7).mean().shift(7).to_numpy() - L
    f["m4"] = s.rolling(14).mean().shift(14).to_numpy() - L
    f["m8"] = s.rolling(28).mean().shift(28).to_numpy() - L
    f["vol"] = s.diff().rolling(28).std().to_numpy()
    cen = s.rolling(7, center=True).mean()
    f["y1"] = cen.shift(364).to_numpy() - L
    f["hol7"] = pd.Series(pooled).rolling(7).sum().to_numpy()
    return L, pd.DataFrame(f), cen.to_numpy()


def table(ly, pooled, typed, temp_path, wx_path, origins, horizons, names, target=True, rng=None, keep=1.0, use=("fest", "temp")):
    """Rows for all (origin, series, horizon). temp_path(h) -> dict area -> date x 3 (T0, T1, T23) seen h days ahead."""
    idx = ly.index
    dow, doy = idx.dayofweek.to_numpy(), idx.dayofyear.to_numpy()
    n = len(idx)
    parts = []
    base = {}
    for j, s in enumerate(names):
        base[s] = series_block(ly[s].to_numpy(), pooled[s][:n, 0], dow, doy)
    for h in horizons:
        wk = 7 * int(np.ceil(h / 7))
        tp = temp_path(h) if "temp" in use else None
        wx = wx_path(h) if "wx" in use else None
        for j, s in enumerate(names):
            o = origins if keep >= 1 else origins[rng.random(len(origins)) < keep]
            if len(o) == 0:
                continue
            a = ly[s].to_numpy()
            L, F, cen = base[s]
            T = o + h
            X = F.iloc[o].reset_index(drop=True)
            X["swd1"] = a[T - wk] - L[o]
            X["swd2"] = np.where(T - wk - 7 >= 0, a[np.maximum(T - wk - 7, 0)], np.nan) - L[o]
            X["drift1"] = np.where(T - 364 >= 3, cen[np.maximum(T - 364, 0)] - cen[np.maximum(o - 364, 0)], np.nan)
            X["drift2"] = np.where(T - 728 >= 3, cen[np.maximum(T - 728, 0)] - cen[np.maximum(o - 728, 0)], np.nan)
            X["h"], X["dow"], X["doy"], X["sid"] = h, (dow[o] + h) % 7, (doy[o] + h - 1) % 366, core.SERIES.index(s)
            if "fest" in use:
                ty = typed[T]
                X = pd.concat([X, pd.DataFrame(ty.astype(np.int8), columns=[f"f{i}" for i in range(ty.shape[1])])], axis=1)
                X["pooled"], X["pooled_wk"] = pooled[s][T, 0], pooled[s][T - wk, 0]
            else:
                X = X.drop(columns="hol7")
            if tp is not None:
                t7 = tp["last7"][s][o]
                for i, c in enumerate(["T0", "T1", "T23"]):
                    X[c] = tp[s][T, i]
                X["T7"], X["dT"] = t7, X["T0"] - t7
            if wx is not None:
                for i in range(wx[s].shape[1]):
                    X[f"w{i}"] = wx[s][T, i]
                    X[f"dw{i}"] = wx[s][T, i] - wx["last7"][s][o, i]
            X["_o"], X["_j"], X["_L"] = o, j, L[o]
            if target:
                X["_z"] = a[T] - L[o]
            parts.append(X)
    return pd.concat(parts, ignore_index=True)


def fit(train, seed=7, rounds=ROUNDS, params=None):
    cols = [c for c in train.columns if not c.startswith("_")]
    p = dict(PARAMS, **(params or {}), seed=seed)
    d = lgb.Dataset(train[cols].to_numpy(np.float32), train["_z"].to_numpy(np.float32), feature_name=cols,
                    categorical_feature=["sid", "dow"], free_raw_data=True)
    return lgb.train(p, d, num_boost_round=rounds), cols

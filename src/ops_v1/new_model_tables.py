"""Tables of the test of newer foundation models (more_models.py). The comparisons were fixed in PROTOCOL_CHANGES.md on 2 January 2027, before any result.

python new_model_tables.py     -> results/ops_v1/tables/n_single.csv, n_changes.csv, n_periods.csv, n_subset.csv, n_deciles.csv
Forecasts of the newer models come from results/ops_v1/pred or, where that folder is empty, from the small copies in results/ops_v1/forecasts.
"""
import numpy as np
import pandas as pd

import analysis as A
import context
import core
import run_local as R

AREAS, INDIA = slice(0, 34), slice(39, 40)
SERIES = ((AREAS, "34 areas"), (INDIA, "India"))
OLD = ("chronos2", "timesfm3", "chronos3s")
NEW = ("toto2_4m", "toto2_22m", "toto2_313m", "t0gamma", "tirex2", "timestral")
HS = (1, 2, 3, 5, 7, 10, 14)


def load(target, model, level="L2"):
    f = R.OUT / f"{target}_{model}_{level}.npz"
    if f.exists():
        with np.load(f) as z:
            return z["P"].astype(float)
    with np.load(core.RESULTS / f"forecasts/{target}_{model}_{level}.npz") as z:
        s = z["step"].astype(float)
        return np.where(s == -32768, np.nan, z["ref"][:, :, None].astype(float) + s * 1e-4)


def have(target, models):
    out = {}
    for m in models:
        try:
            out[m] = load(target, m)
        except FileNotFoundError:
            pass
    return out


def put(rows, name):
    d = pd.DataFrame(rows)
    d.to_csv(core.RESULTS / f"tables/n_{name}.csv", index=False)
    print(f"-- {name}"); print(d.round(3).to_string(max_rows=80))
    return d


def mean_change(F, a, b, s):
    """Change of the mean error over all 14 horizons in per cent."""
    x, y = F.scaled(a)[:, s], F.scaled(b)[:, s]
    on = np.isfinite(x) & np.isfinite(y)
    f = lambda e: np.mean([e[:, :, k][on[:, :, k]].mean() for k in range(core.H)])
    return 100 * (f(x) / f(y) - 1)


def main():
    single, changes, periods, subset, deciles = [], [], [], [], []
    for target in ("energy", "peak"):
        C = context.Context(target); F = A.Frame(C, R.origins(C))
        old, new = have(target, OLD), {k: v for k, v in have(target, NEW).items() if np.isfinite(v[:, 0, 0]).all()}
        ridge, gbm, system = load(target, "ridge"), load(target, "gbm"), load(target, "combination")
        fm = np.mean(list(old.values()), axis=0)
        # 1. every model alone
        alone = {"ridge": ridge, "gbm": gbm, **old, "fm": fm, **new, "system": system}
        if len(new) > 1:
            alone["fm_new"] = np.mean(list(new.values()), axis=0)
            alone["fm_all"] = np.mean([*old.values(), *new.values()], axis=0)
        for s, tag in SERIES:
            for k, p in alone.items():
                e, q = F.scaled(p)[:, s], F.pct(p)[:, s]
                m = [np.nanmean(e[:, :, h - 1]) for h in R.HS]
                single.append(dict(target=target, series=tag, model=k, **{f"MASE h{h}": m[h - 1] for h in HS}, **{"MASE mean": np.mean(m)}, **{f"MAPE h{h}": np.nanmean(q[:, :, h - 1]) for h in HS}))
        # 2. to 4. in the system: in place of the mean of the three members, as fourth member of it, all together
        variants = {}
        for k, p in new.items():
            variants[f"{k} in place of FM"] = (ridge + gbm + p) / 3
            variants[f"{k} as fourth member of FM"] = (ridge + gbm + (3 * fm + p) / 4) / 3
        if len(new) > 1:
            variants["all new models and the three members in FM"] = (ridge + gbm + alone["fm_all"]) / 3
        for s, tag in SERIES:
            for h in (1, 2, 7, 14):
                block = []
                for k, p in variants.items():
                    c, lo, hi = A.rel_ci(F, p, system, h, series=s, draws=2000)
                    t = A.test(F, p, system, h, series=s)
                    block.append(dict(target=target, series=tag, horizon=h, variant=k, MASE=np.nanmean(F.scaled(p)[:, s, h - 1]), MAPE=np.nanmean(F.pct(p)[:, s, h - 1]), change=c, low=lo, high=hi, p=t["p"], days=t["days"], change_mean_h=mean_change(F, p, system, s)))
                for r, q in zip(block, A.holm([r["p"] for r in block])):
                    r["p_holm"] = q
                changes += block
        # every new model against every member, one at a time
        for s, tag in SERIES:
            for h in (2, 7):
                for a, p in {**new, "fm": fm}.items():
                    for b, q in {**old, "gbm": gbm}.items():
                        c, lo, hi = A.rel_ci(F, p, q, h, series=s, draws=2000)
                        subset.append(dict(target=target, series=tag, horizon=h, model=a, against=b, change=c, low=lo, high=hi, p_two_sided=A.test(F, p, q, h, "two", series=s)["p"]))
        # 5. members against the one family that cannot have seen the data: does their lead shrink after their own last training day?
        if target == "energy" and "toto2_313m" in new:
            from secondary import CLEAN
            for m, p in {**old, "gbm": gbm, "ridge": ridge}.items():
                cut = np.datetime64(CLEAN.get(m, "2025-01-16"))
                late = F.date >= cut
                for h in (2, 7):
                    for tag, on in (("before", ~late), ("after", late)):
                        c, lo, hi = A.rel_ci(F, p, new["toto2_313m"], h, mask=on, draws=2000)
                        periods.append(dict(model=m, against="toto2_313m", horizon=h, period=tag, first_clean_day=str(cut), days=int((on[:, h - 1] & F.test[:, h - 1]).sum()), change=c, low=lo, high=hi))
                    for y in (2023, 2024, 2025, 2026):
                        on = pd.DatetimeIndex(F.date.ravel()).year.to_numpy().reshape(F.date.shape) == y
                        c, lo, hi = A.rel_ci(F, p, new["toto2_313m"], h, mask=on, draws=2000)
                        periods.append(dict(model=m, against="toto2_313m", horizon=h, period=str(y), first_clean_day=str(cut), days=int((on[:, h - 1] & F.test[:, h - 1]).sum()), change=c, low=lo, high=hi))
        # the size with one billion weights, on every fourth origin
        big = have(target, ("toto2_1b",))
        if big:
            p = big["toto2_1b"]
            on = np.repeat(np.isfinite(p[:, 0, 0])[:, None], core.H, 1)
            for s, tag in SERIES:
                for h in HS:
                    for k, q in {"toto2_1b": p, **new, **old, "fm": fm}.items():
                        deciles.append(dict(target=target, series=tag, horizon=h, model=k, days=int((on[:, h - 1] & F.test[:, h - 1]).sum()), MASE=np.nanmean(np.where(on[:, h - 1][:, None], F.scaled(q)[:, s, h - 1], np.nan)), MAPE=np.nanmean(np.where(on[:, h - 1][:, None], F.pct(q)[:, s, h - 1], np.nan))))
    put(single, "single"); put(changes, "changes"); put(subset, "pairs")
    if periods:
        put(periods, "periods")
    if deciles:
        put(deciles, "subset")


if __name__ == "__main__":
    main()

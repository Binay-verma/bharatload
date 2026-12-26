"""Daily demand panel for the forecasting study: 34 areas, 5 regions and India, energy (GWh) and peak (MW).

Base:        Grid-India daily Power Supply Position reports as parsed by Grid-Sentinel (CC BY-SA 4.0).
Fill/check:  Hunt & Bloomfield 2025 (Zenodo 14983362, CC BY 4.0, to Mar 2024) and, as a silent arbiter only,
             the independent compilation by Robbie Andrew (never written to any output).

Every rule uses only values of the same day and of earlier days, so it could run each morning in real use.
Values that a rule changes or doubts are used as model input after repair but are never scored.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/ops_v1/source"
OUT = ROOT / "data/ops_v1"

AREAS = {
    "NR": ["Punjab", "Haryana", "Rajasthan", "Delhi", "UP", "Uttarakhand", "HP", "J&K(UT) & Ladakh(UT)", "Chandigarh"],
    "WR": ["Chhattisgarh", "Gujarat", "MP", "Maharashtra", "Goa", "DNHDDPDCL"],
    "SR": ["Andhra Pradesh", "Telangana", "Karnataka", "Kerala", "Tamil Nadu", "Puducherry"],
    "ER": ["Bihar", "DVC", "Jharkhand", "Odisha", "West Bengal", "Sikkim"],
    "NER": ["Arunachal Pradesh", "Assam", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Tripura"],
}
ALL34 = [a for r in AREAS.values() for a in r]
REGION_OF = {a: r for r, l in AREAS.items() for a in l}
SERIES = ALL34 + list(AREAS) + ["India"]
ZEN_NAMES = {"Himachal Pradesh": "HP", "Madhya Pradesh": "MP", "Uttar Pradesh": "UP",
             "Jammu and Kashmir": "J&K(UT) & Ladakh(UT)", "Damodar Valley Corporation": "DVC"}
START = "2018-12-31"


def differ(x, y, rel, abs_):
    """True where both are present and differ by more than rel (share) and abs_ (units)."""
    d = (x - y).abs()
    return x.notna() & y.notna() & (d > rel * y.abs()) & (d > abs_)


def past_median(s, lags):
    return pd.concat([s.shift(k) for k in lags], axis=1).median(axis=1)


def load():
    s3 = pd.read_csv(SRC / "gs_study3_states.csv.gz", parse_dates=["date"])
    assert not s3.duplicated(["date", "state"]).any()
    tot = pd.read_csv(SRC / "gs_study1_totals.csv.gz", parse_dates=["date"]).set_index("date").sort_index()
    idx = pd.date_range(START, s3.date.max())
    e = s3.pivot(index="date", columns="state", values="energy_met_mu").reindex(idx)
    p = s3.pivot(index="date", columns="state", values="max_demand_met_mw").reindex(idx)
    z = pd.read_csv(SRC / "zenodo_state_energy_peak_2019_2024.csv.gz", parse_dates=["date"]).drop_duplicates(["date", "state"])
    ze = pd.read_csv(ROOT / "data/raw/corrected_daily_energy_met_MU.csv", parse_dates=["Date"])   # the original Zenodo table
    ze = ze.drop_duplicates("Date").set_index("Date").rename(columns=ZEN_NAMES).reindex(idx)
    zp = z.pivot(index="date", columns="state", values="peak_met_MW").rename(columns=ZEN_NAMES).reindex(idx)
    # Dadra & Nagar Haveli and Daman & Diu were separate until May 2022
    e["DNHDDPDCL"] = e["DNHDDPDCL"].fillna(e["DD"] + e["DNH"])
    p["DNHDDPDCL"] = p["DNHDDPDCL"].fillna(p["DD"] + p["DNH"])
    two = ["Dadra and Nagar Haveli", "Daman and Diu"]
    ze["DNHDDPDCL"] = ze[two].sum(axis=1, min_count=1)
    if set(two) <= set(zp):
        zp["DNHDDPDCL"] = zp[two].sum(axis=1, min_count=2)
    return s3, tot.reindex(idx), e, p, ze, zp


def arbiter(path, idx):
    r = pd.read_csv(path)
    r.index = pd.to_datetime(r.yyyymmdd.astype(str))
    out = pd.DataFrame({a: r[f"{a}: EnergyMet"] for a in ALL34})
    old = r["DD: EnergyMet"] + r["DNH: EnergyMet"]
    out["DNHDDPDCL"] = np.where(out["DNHDDPDCL"].fillna(0).eq(0) & old.notna(), old, out["DNHDDPDCL"])
    return out.reindex(idx)


def build(arbiter_csv):
    s3, tot, e, p, ze, zp = load()
    idx = e.index
    ra = arbiter(arbiter_csv, idx)
    log = []

    def note(t, a, what, old, new, scored):
        log.append(dict(date=str(t.date()), series=a, rule=what, reported=old, used=new, scored=scored))

    entities = {r: [x for x in s3[s3.region == r].state.unique() if x not in ("DD", "DNH")] for r in AREAS}
    E, P = e.copy(), p.copy()
    ok_e, ok_p = pd.DataFrame(True, idx, SERIES), pd.DataFrame(True, idx, SERIES)

    # 1. Missing days and misfiled reports: use the Zenodo value
    replaced = pd.DataFrame(False, idx, ALL34)
    for a in ALL34:
        if a not in ze:
            continue
        gap = E[a].isna() & ze[a].notna()
        wrong = differ(E[a], ze[a], .01, .15) & ~differ(ra[a], ze[a], .01, .15) & ra[a].notna()
        for t in idx[gap | wrong]:
            note(t, a, "energy missing, Zenodo value" if gap[t] else "energy disagrees with both other compilations, Zenodo value", E.loc[t, a], ze.loc[t, a], True)
        replaced[a] = gap | wrong
        E[a] = E[a].where(~(gap | wrong), ze[a])
    misfiled = replaced.sum(axis=1) >= 5
    for a in ALL34:
        if a not in zp:
            continue
        gap = (P[a].isna() | misfiled) & zp[a].notna()
        for t in idx[gap]:
            note(t, a, "peak missing or report misfiled, Zenodo value", P.loc[t, a], zp.loc[t, a], True)
        P[a] = P[a].where(~gap, zp[a])

    for a in ALL34:      # no second source for a misfiled day: treat as never published
        for t in idx[misfiled & ~replaced[a] & differ(E[a], ra[a], .01, .15)]:
            note(t, a, "report misfiled and no second source, left out", E.loc[t, a], np.nan, False); E.loc[t, a] = np.nan
        if a not in zp:
            P.loc[misfiled, a] = np.nan

    # 2. States must add up to the regional total printed in the same report
    for r, ents in entities.items():
        total = tot[f"energy_met_{r.lower()}_mu"].where(~misfiled)
        X = E[ents].copy()
        miss = X[AREAS[r]].isna()
        closure = total - X.sum(axis=1)
        for t in idx[(closure.abs() > 1.5) & total.notna() & (miss.sum(axis=1) <= 1)]:
            g = closure[t]
            if miss.loc[t].any():
                a = miss.columns[miss.loc[t]][0]
                note(t, a, "energy missing, regional total minus the other states", np.nan, round(g, 2), False)
                E.loc[t, a] = g; ok_e.loc[t, a] = False
                continue
            best = None
            for a in AREAS[r]:
                m = np.nanmedian([E[a].get(t - pd.Timedelta(days=k), np.nan) for k in (1, 2, 7, 14)])
                x = E.loc[t, a]
                before, after = abs(x - m), abs(x + g - m)
                if before > .10 * m and after < .5 * before and (best is None or before - after > best[1]):
                    best = (a, before - after, x)
            if best:
                a = best[0]
                note(t, a, "energy does not add up to the regional total, repaired by the gap", best[2], round(best[2] + g, 2), False)
                E.loc[t, a] = best[2] + g; ok_e.loc[t, a] = False

    # 3. Energy and peak of the same day must fit each other (load factor)
    for a in ALL34:
        lf = E[a] * 1000 / 24 / P[a].where(P[a] > 0)
        ratio = lf / lf.shift(1).rolling(28, min_periods=7).median()
        me, mp = past_median(E[a], (1, 2, 7, 14)), past_median(P[a], (1, 2, 7, 14))
        odd = (ratio < .5) | (ratio > 1.6) | (P[a] <= 0) | (E[a] <= 0)
        for t in idx[odd & E[a].notna() & P[a].notna()]:
            de = np.inf if E.loc[t, a] <= 0 else abs(np.log(E.loc[t, a] / me[t]))
            dp = np.inf if P.loc[t, a] <= 0 else abs(np.log(P.loc[t, a] / mp[t]))
            if de >= dp:
                note(t, a, "energy does not fit the same day's peak, replaced by the recent median", E.loc[t, a], round(me[t], 3), False)
                E.loc[t, a] = me[t]; ok_e.loc[t, a] = False
            else:
                note(t, a, "peak does not fit the same day's energy, replaced by the recent median", P.loc[t, a], round(mp[t], 1), False)
                P.loc[t, a] = mp[t]; ok_p.loc[t, a] = False

    # 4. Regions and India as printed; days on which the national total differs from the five regions are repaired
    for r in AREAS:
        E[r] = tot[f"energy_met_{r.lower()}_mu"]
        P[r] = tot[f"max_demand_met_{r.lower()}_mw"]
    E["India"], P["India"] = tot["energy_met_total_mu"], tot["max_demand_met_total_mw"]
    for r in AREAS:
        s = E[AREAS[r]].sum(axis=1, min_count=len(AREAS[r]))
        others = (E[r] - s).rolling(29, min_periods=5).median().shift(1).bfill()
        bad = E[r].isna() | misfiled
        for t in idx[bad & s.notna()]:
            note(t, r, "regional total missing or report misfiled, sum of states plus recent remainder", E.loc[t, r], round(s[t] + others[t], 2), True)
        E[r] = E[r].where(~(bad & s.notna()), s + others)
    s = E[list(AREAS)].sum(axis=1, min_count=5)
    for t in idx[(E["India"].isna() | misfiled) & s.notna()]:
        note(t, "India", "national total missing or report misfiled, sum of regions", E.loc[t, "India"], round(s[t], 2), True)
    E["India"] = E["India"].where(~((E["India"].isna() | misfiled) & s.notna()), s)
    for t in idx[(E["India"] - s).abs() > 10]:
        note(t, "India", "national total differs from the sum of regions, sum used", E.loc[t, "India"], round(s[t], 2), False)
        E.loc[t, "India"] = s[t]; ok_e.loc[t, "India"] = False
    for a in list(AREAS) + ["India"]:
        lf = E[a] * 1000 / 24 / P[a].where(P[a] > 0)
        ratio = lf / lf.shift(1).rolling(28, min_periods=7).median()
        for t in idx[((ratio < .7) | (ratio > 1.3)) & P[a].notna()]:
            m = past_median(P[a], (1, 2, 7, 14))[t]
            note(t, a, "peak does not fit the same day's energy, replaced by the recent median", P.loc[t, a], round(m, 1), False)
            P.loc[t, a] = m; ok_p.loc[t, a] = False

    E, P = E[SERIES], P[SERIES]
    ok_e &= E.notna(); ok_p &= P.notna()
    # 5. Days never published: carried forward by the same weekday for model input only
    Ein, Pin = E.copy(), P.copy()
    for X in (Ein, Pin):
        for a in SERIES:
            v = X[a].to_numpy(copy=True)
            for i in np.flatnonzero(np.isnan(v)):
                v[i] = v[i - 7] if i >= 7 else np.nan
            X[a] = v
        X.bfill(inplace=True)
    L = pd.DataFrame(log, columns=["date", "series", "rule", "reported", "used", "scored"]).sort_values(["date", "series"])
    return E, P, Ein, Pin, ok_e, ok_p, L


if __name__ == "__main__":
    E, P, Ein, Pin, ok_e, ok_p, L = build(sys.argv[1])
    for name, x, nd in [("energy_GWh", E, 3), ("peak_MW", P, 1), ("energy_input_GWh", Ein, 3), ("peak_input_MW", Pin, 1)]:
        x.round(nd).rename_axis("date").to_csv(OUT / f"{name}.csv")
    ok_e.astype(int).rename_axis("date").to_csv(OUT / "energy_scored.csv")
    ok_p.astype(int).rename_axis("date").to_csv(OUT / "peak_scored.csv")
    L.to_csv(OUT / "quality_log.csv", index=False)
    print(json.dumps(dict(days=len(E), first=str(E.index[0].date()), last=str(E.index[-1].date()),
                          rules=L.rule.value_counts().to_dict(),
                          not_scored_energy_2023=int((~ok_e.loc["2023":]).sum().sum()),
                          not_scored_peak_2023=int((~ok_p.loc["2023":]).sum().sum())), indent=1))

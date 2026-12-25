"""Festival and holiday calendar for the forecasting study.

Dates come from the open-source `holidays` library (India, all categories). Diwali, Dussehra, Holi, Ganesh
Chaturthi and Ugadi for 2019-2025 agree with the dates a person checked for the earlier study.
Two encodings are built from the same dates:
  typed   one 0/1 column for every festival and every day around it that is listed in EVENTS
  pooled  one 0/1 column: the day is a public holiday in that state (government or public list of the library)
The models use both together, or either alone in the comparison of encodings.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/ops_v1"
YEARS = range(2018, 2029)

# family: (library name or fixed month-day, state list of the library that carries it, days around the main date)
EVENTS = {
    "new_year": ("01-01", None, [0]),
    "sankranti": ("Makar Sankranti", None, [-1, 0, 1, 2]),
    "republic_day": ("01-26", None, [0]),
    "shivaratri": ("Maha Shivaratri", None, [0]),
    "holi": ("Holi", None, [-1, 0, 1, 2]),
    "ugadi": ("Chaitra Sukladi", None, [0]),
    "ram_navami": ("Ram Navami", None, [0]),
    "good_friday": ("Good Friday", None, [0]),
    "april_14": ("04-14", None, [0, 1]),
    "may_day": ("05-01", None, [0]),
    "eid_fitr": ("Id-ul-Fitr", None, [-1, 0, 1, 2]),
    "eid_adha": ("Id-ul-Zuha (Bakrid)", None, [0, 1]),
    "muharram": ("Muharram", None, [0]),
    "independence_day": ("08-15", None, [0]),
    "raksha_bandhan": ("Raksha Bandhan", None, [0]),
    "janmashtami": ("Janmashtami (Vaishnava)", None, [0]),
    "ganesh_chaturthi": ("Ganesh Chaturthi*", None, [0]),
    "ganesh_visarjan": ("Ganesh Chaturthi*", None, [10]),
    "onam": ("Onam", "KL", [-1, 0, 1, 2]),
    "gandhi_jayanti": ("10-02", None, [0]),
    "dussehra": ("Dussehra", None, [-3, -2, -1, 0, 1, 2]),
    "diwali": ("Diwali (Deepavali)", None, [-2, -1, 0, 1, 2, 3, 4, 5]),
    "chhath": ("Diwali (Deepavali)", None, [6, 7]),
    "guru_nanak": ("Guru Nanak's Jayanti", None, [0]),
    "christmas": ("12-25", None, [0]),
    "minor": (["Buddha Purnima", "Mahavir Jayanti", "Milad-un-Nabi"], None, [0]),
}
SUBDIV = {"Punjab": "PB", "Haryana": "HR", "Rajasthan": "RJ", "Delhi": "DL", "UP": "UP", "Uttarakhand": "UK", "HP": "HP",
          "J&K(UT) & Ladakh(UT)": "JK", "Chandigarh": "CH", "Chhattisgarh": "CG", "Gujarat": "GJ", "MP": "MP",
          "Maharashtra": "MH", "Goa": "GA", "DNHDDPDCL": "DH", "Andhra Pradesh": "AP", "Telangana": "TS", "Karnataka": "KA",
          "Kerala": "KL", "Tamil Nadu": "TN", "Puducherry": "PY", "Bihar": "BR", "DVC": "JH", "Jharkhand": "JH",
          "Odisha": "OD", "West Bengal": "WB", "Sikkim": "SK", "Arunachal Pradesh": "AR", "Assam": "AS", "Manipur": "MN",
          "Meghalaya": "ML", "Mizoram": "MZ", "Nagaland": "NL", "Tripura": "TR"}


def main_dates():
    import holidays
    out = []
    for fam, (key, sub, offs) in EVENTS.items():
        cal = holidays.India(subdiv=sub, years=YEARS, categories=holidays.India.supported_categories)
        if isinstance(key, str) and len(key) == 5 and key[2] == "-":
            dates = [pd.Timestamp(f"{y}-{key}") for y in YEARS]
        else:
            keys = [key] if isinstance(key, str) else key
            hit = {}
            for d, names in sorted(cal.items()):
                for n in names.split("; "):
                    for k in keys:  # a trailing * matches the start of the name (its spelling changes between years)
                        if n.replace(" (estimated)", "") == k or (k.endswith("*") and n.startswith(k[:-1])):
                            hit.setdefault((k, d.year), []).append(pd.Timestamp(d))
            dates = []
            for (n, y), l in hit.items():
                l = sorted(l)
                # an Islamic festival can fall twice in one calendar year; keep both when far apart
                dates += [l[0]] + [b for a, b in zip(l, l[1:]) if (b - a).days > 20]
        for d in sorted(set(dates)):
            out.append(dict(family=fam, date=d, source="fixed date" if isinstance(key, str) and len(key) == 5 and key[2] == "-" else "holidays library"))
    return pd.DataFrame(out)


def typed_columns(index, table):
    cols = {}
    for fam, (_, _, offs) in EVENTS.items():
        d = pd.DatetimeIndex(table[table.family == fam].date)
        for k in offs:
            cols[f"{fam}{k:+d}" if k else fam] = index.isin(d + pd.Timedelta(days=k)).astype(np.float32)
    return pd.DataFrame(cols, index=index)


def pooled_columns(index):
    """Public holiday in that state: weekday-independent 0/1 flag from the library's public and government lists."""
    import holidays
    out = {}
    for a, sub in SUBDIV.items():
        cal = holidays.India(subdiv=sub, years=YEARS, categories=("public", "government"))
        out[a] = index.isin(pd.DatetimeIndex([pd.Timestamp(d) for d in cal])).astype(np.float32)
    return pd.DataFrame(out, index=index)


if __name__ == "__main__":
    t = main_dates()
    idx = pd.date_range("2018-12-01", "2027-12-31")
    ty, po = typed_columns(idx, t), pooled_columns(idx)
    # typed main days that the pooled list misses in no state at all would be a mapping error
    t.assign(date=t.date.dt.date).to_csv(OUT / "festival_dates.csv", index=False)
    ty.astype(int).rename_axis("date").to_csv(OUT / "festival_typed.csv")
    po.astype(int).rename_axis("date").to_csv(OUT / "festival_pooled.csv")
    print(t.groupby("family").date.apply(lambda s: [str(x.date())[2:] for x in s if 2019 <= x.year <= 2027]).to_string())
    print(ty.loc["2019":"2026"].sum().astype(int).to_dict())
    print(po.loc["2019":"2026"].sum().astype(int).to_dict())

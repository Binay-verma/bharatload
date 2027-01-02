"""Figures of the paper. Each function draws one figure from the result tables and saves it as PNG and PDF.

The look comes from set_style(); widths are the full page width of the journal (7.2 inches) or one column (3.5 inches).
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle

import core

OUT = Path(os.environ.get("OPS_FIGURES", core.ROOT / "manuscript/ops_v1_src/figures"))
TAB = core.RESULTS / "tables"
INK, GREY, LIGHT = "#1F2933", "#6B6B6B", "#D9DEE4"
BLUE, ORANGE, GREEN, PURPLE, RED = "#1B6CA8", "#C8561B", "#3B7D4F", "#7A4E9E", "#B3261E"
MODEL = {"seasonal naive": "#9AA1A9", "ETS": "#6B6B6B", "ridge": GREEN, "LightGBM": ORANGE, "GRU": "#B08900", "FM": BLUE, "combination": INK}
LEVEL = {"L0": "#A9B4C0", "L1": "#7E8FA3", "L2": BLUE, "L2*": "#0B2C4A"}


def set_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 9,
        "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7, "xtick.major.width": .7, "ytick.major.width": .7,
        "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "axes.edgecolor": INK, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def letter(ax, s, dx=-0.1, dy=1.03):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="left")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    return OUT / f"{name}.png"


def fig1_timing():
    fig = plt.figure(figsize=(7.0, 3.7))
    ax = fig.add_axes([0.0, 0.42, 1.0, 0.58]); ax.set_xlim(-4.6, 14.6); ax.set_ylim(0.1, 4.1); ax.axis("off")
    days = list(range(-2, 15))
    for d in days:                                              # day boxes
        known = d <= 0
        ax.add_patch(Rectangle((d - .5, 2.55), 1, .62, fc="#DCE6EF" if known else ("#FFFFFF"), ec=INK, lw=.7))
        lab = "t" if d == 0 else (f"t−{-d}" if d < 0 else f"t+{d}")
        ax.text(d, 2.86, lab, ha="center", va="center", fontsize=7.5, zorder=4)
        if d >= 1:
            ax.text(d, 2.36, str(d), ha="center", va="center", fontsize=7.5, color=ORANGE if d == 2 else GREY, fontweight="bold" if d == 2 else "normal")
    ax.add_patch(Rectangle((1.5, 2.55), 1, .62, fc="#FCE9DC", ec=ORANGE, lw=1.4, zorder=3))
    ax.text(-4.55, 2.86, "Day", ha="left", va="center", fontsize=8)
    ax.text(-4.55, 2.36, "Horizon", ha="left", va="center", fontsize=8, color=GREY)
    ax.annotate("", xy=(.9, 3.18), xytext=(.9, 3.72), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, shrinkA=0, shrinkB=0))
    ax.text(.8, 3.74, "Morning of day t+1: the report for day t appears, the forecast is made", ha="left", va="bottom", fontsize=8)
    ax.annotate("day-ahead forecast", xy=(2.05, 3.17), xytext=(2.75, 3.43), fontsize=8, color=ORANGE, va="center", arrowprops=dict(arrowstyle="-", color=ORANGE, lw=.9))

    def bar(y, a, b, color, text, alpha=1.0, tc="white"):
        ax.add_patch(Rectangle((a - .5, y), b - a + 1, .40, fc=color, ec="none", alpha=alpha))
        ax.text((a + b) / 2, y + .19, text, ha="center", va="center", fontsize=7.5, color=tc)
    ax.text(-4.55, 1.65, "Demand", ha="left", va="center", fontsize=8)
    bar(1.46, -2, 0, "#5B6B7B", "known")
    bar(1.46, 1, 14, "#EEF1F4", "to be forecast", tc=INK)
    ax.text(-4.55, 1.02, "Temperature", ha="left", va="center", fontsize=8)
    bar(.83, -2, 0, "#5B6B7B", "measured")
    bar(.83, 1, 7, BLUE, "archived forecasts, 1 to 7 days old")
    bar(.83, 8, 14, "#8FB4D3", "7-day forecast, fading to normal", tc=INK)
    ax.text(-4.55, .39, "Festivals", ha="left", va="center", fontsize=8)
    bar(.20, -2, 14, "#CBB9DB", "calendar, known in advance", tc=INK)

    tx = fig.add_axes([0.0, 0.0, 1.0, 0.38]); tx.set_xlim(0, 10); tx.set_ylim(0, 5.2); tx.axis("off")
    cols = [("Level", .05, "left"), ("Past demand,\nweekday, season", 3.35, "center"), ("Festival\ncalendar", 4.95, "center"), ("Temperature\nup to day t", 6.4, "center"),
            ("Temperature\nafter day t", 8.55, "center")]
    for c, x, ha in cols:
        tx.text(x, 4.72, c, ha=ha, va="center", fontsize=8, color=GREY, linespacing=1.05)
    tx.plot([0, 10], [4.05, 4.05], color=INK, lw=.7)
    rows = [("L0   demand only", 1, 0, 0, "–"), ("L1   + festivals", 1, 1, 0, "–"), ("L2   + temperature forecasts", 1, 1, 1, "archived forecast"),
            ("L2*  perfect temperature forecasts", 1, 1, 1, "measured (upper bound)")]
    for i, (name, a, b, c, w) in enumerate(rows):
        y = 3.5 - i
        tx.text(.05, y, name, ha="left", va="center", fontsize=8, fontweight="bold" if name.startswith("L2 ") else "normal")
        for x, v in ((3.35, a), (4.95, b), (6.4, c)):
            tx.text(x, y, "yes" if v else "–", ha="center", va="center", fontsize=8, color=INK if v else GREY)
        tx.text(8.55, y, w, ha="center", va="center", fontsize=8, color=INK if w != "–" else GREY)
    tx.plot([0, 10], [0.03, 0.03], color=INK, lw=.7)
    return fig


# ------------------------------------------------------------------ system diagram
def box(ax, x, y, w, h, title, lines, fc, ec=INK, tc=INK):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=.9, zorder=2))
    ax.text(x + w / 2, y + h - .15, title, ha="center", va="top", fontsize=8, fontweight="bold", color=tc, zorder=3)
    ax.text(x + w / 2, y + (h - .42) / 2 + .02, "\n".join(lines), ha="center", va="center", fontsize=7.2, color=tc, linespacing=1.2, zorder=3)


def arrow(ax, a, b, **kw):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=INK, lw=.9, shrinkA=0, shrinkB=2, **kw), zorder=1)


def fig2_system():
    fig = plt.figure(figsize=(6.95, 3.3))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 14.2); ax.set_ylim(0, 6.7); ax.axis("off")
    inp, st, md, out = "#EEF1F4", "#E4DBEE", "#DCE8F2", "#FCE9DC"
    box(ax, .1, 4.75, 2.5, 1.75, "Demand", ["34 areas, 5 regions,", "India; energy and peak", "from 2018"], inp)
    box(ax, .1, 2.5, 2.5, 1.75, "Festivals", ["53 typed variables,", "1 public-holiday", "variable per state"], inp)
    box(ax, .1, .25, 2.5, 1.75, "Temperature", ["measured, and archived", "GFS forecasts corrected", "with past errors"], inp)
    box(ax, 3.5, 2.05, 2.55, 2.65, "Stage 1: effects", ["temperature and festival", "effects per area, learnt", "from differences to the", "same weekday 1 and 2", "weeks before and after"], st)
    box(ax, 7.0, 4.75, 2.75, 1.75, "Ridge (stage 2)", ["one regression per series", "and horizon on the", "adjusted series"], md)
    box(ax, 7.0, 2.5, 2.75, 1.75, "Foundation models", ["Chronos-2, TimesFM-3.0,", "Chronos-3-small read", "the adjusted series"], md)
    box(ax, 7.0, .25, 2.75, 1.75, "LightGBM", ["one model for all series", "in each of five", "horizon groups"], md)
    box(ax, 10.75, 3.4, 3.35, 2.1, "BharatLoad", ["mean of the three on the", "log scale; ranges from its", "own errors in the last year"], out, ORANGE)
    box(ax, 10.75, .6, 3.35, 1.9, "Forecast", ["1 to 14 days ahead for", "40 series, energy and peak,", "with 80 % ranges"], "#FFFFFF", ORANGE)
    for y in (5.62, 3.37, 1.12):                                  # the three inputs feed one line
        ax.plot([2.6, 3.0], [y, y], color=INK, lw=.9)
    ax.plot([3.0, 3.0], [.75, 5.62], color=INK, lw=.9)
    arrow(ax, (3.0, 3.37), (3.5, 3.37)); arrow(ax, (3.0, .75), (7.0, .75))
    ax.text(5.0, .86, "the same inputs, without stage 1", ha="center", va="bottom", fontsize=7.2, color=GREY)
    ax.plot([6.05, 6.5], [3.37, 3.37], color=INK, lw=.9); ax.plot([6.5, 6.5], [3.37, 5.62], color=INK, lw=.9)
    arrow(ax, (6.5, 3.37), (7.0, 3.37)); arrow(ax, (6.5, 5.62), (7.0, 5.62))
    ax.text(6.4, 5.62, "series without\nthe effects", ha="right", va="center", fontsize=7.2, color=GREY, linespacing=1.15)
    for y, t in ((5.62, 4.95), (3.37, 4.4), (1.12, 3.85)):
        arrow(ax, (9.75, y), (10.75, t))
    ax.text(10.75, 6.42, "For ridge and the foundation models the\neffects of the target days are put back", ha="left", va="top", fontsize=7.2, color=GREY, linespacing=1.15)
    arrow(ax, (12.42, 3.4), (12.42, 2.5))
    return fig


# ------------------------------------------------------------------ what stage 1 learns
def fig3_effects():
    fig = plt.figure(figsize=(7.0, 4.6), layout="constrained"); gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.75])
    t, f = table("s_effects_temperature"), table("s_effects_festivals")
    ax = fig.add_subplot(gs[0])
    for a, c, ls in (("UP", ORANGE, "-"), ("Delhi", INK, "--"), ("West Bengal", GREEN, "-."), ("Gujarat", PURPLE, "-"), ("Tamil Nadu", BLUE, (0, (5, 1.2))), ("J&K(UT) & Ladakh(UT)", GREY, ":")):
        g = t[t.area == a]
        ax.plot(g.temperature, g.effect, color=c, ls=ls, lw=1.6, label={"J&K(UT) & Ladakh(UT)": "Jammu & Kashmir"}.get(a, SHORT.get(a, a)))
    ax.legend(loc="upper left", bbox_to_anchor=(0, .97), fontsize=7.5, handlelength=2.3, borderaxespad=0)
    ax.set_xlim(5, 40); ax.set_ylim(-2, 102); ax.set_xticks([10, 20, 30, 40]); ax.set_xlabel("Daily mean temperature (°C)"); ax.set_ylabel("Energy above the lowest point (%)")
    ax.set_title("Temperature"); ax.grid(axis="y", color=LIGHT, lw=.5); ax.set_axisbelow(True); letter(ax, "a", -.24)
    bx = fig.add_subplot(gs[1])
    cols = [("republic_day", "Republic Day"), ("holi", "Holi"), ("holi+1", "Holi + 1"), ("may_day", "May Day"), ("independence_day", "Independence Day"), ("raksha_bandhan", "Raksha Bandhan"), ("gandhi_jayanti", "Gandhi Jayanti"),
            ("dussehra", "Dussehra"), ("diwali", "Diwali"), ("diwali+1", "Diwali + 1"), ("diwali+2", "Diwali + 2"), ("sankranti+1", "Pongal + 1"), ("onam", "Onam"), ("eid_fitr", "Eid al-Fitr")]
    rows = ["Punjab", "Haryana", "Delhi", "Rajasthan", "UP", "MP", "Gujarat", "Maharashtra", "Telangana", "Andhra Pradesh", "Karnataka", "Kerala", "Tamil Nadu", "Bihar", "West Bengal", "Odisha", "Assam", "India"]
    m = f.pivot(index="area", columns="variable", values="effect").loc[rows, [c for c, _ in cols]].to_numpy()
    im = bx.imshow(m, cmap="PuOr", vmin=-30, vmax=30, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = round(m[i, j]); bx.text(j, i, "0" if v == 0 else f"{v:+d}".replace("-", "\u2212"), ha="center", va="center", fontsize=6.8, color="white" if abs(m[i, j]) > 19 else INK)
    bx.set_xticks(range(len(cols)), [n for _, n in cols], rotation=55, ha="right", rotation_mode="anchor"); bx.set_yticks(range(len(rows)), [SHORT.get(r, r) for r in rows]); bx.tick_params(length=0)
    bx.axhline(16.5, color=INK, lw=.8)
    for k in ("left", "bottom"):
        bx.spines[k].set_visible(False)
    bx.set_title("Festivals and national days: change of energy (%)"); letter(bx, "b", -.29)
    cb = fig.colorbar(im, ax=bx, fraction=.035, pad=.02, ticks=[-30, -15, 0, 15, 30]); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7.5)
    return fig


# ------------------------------------------------------------------ results
def table(name):
    return pd.read_csv(TAB / f"{name}.csv")


HS = np.arange(1, 15)
SHOWN = [("naive L0", "seasonal naive", ":", "o"), ("ets L0", "ETS", "--", "s"), ("gru L2", "GRU", "-", "^"), ("ridge L2", "ridge", "-", "v"), ("gbm L2", "LightGBM", "-", "D"),
         ("FM L2", "FM", "-", "P"), ("combination L2", "combination", "-", "o")]


def fig4_accuracy():
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 4.9), sharex=True, layout="constrained", height_ratios=[1.15, 1])
    for k, (t, title, yl) in enumerate((("energy_mase_areas", "Mean of 34 areas", "Scaled error (MASE)"), ("energy_mape_india", "India", "Absolute error (%)"))):
        d = pd.read_csv(TAB / f"{t}.csv", index_col=0)
        ax, bx = axs[0, k], axs[1, k]
        for key, name, ls, mk in SHOWN:
            main = name == "combination"
            st = dict(ls=ls, marker=mk, ms=3.6 if main else 2.8, lw=2.0 if main else 1.1, color=MODEL[name], label=name, zorder=5 if main else 3)
            ax.plot(HS, d.loc[key].to_numpy(), **st)
            if key.endswith("L2") and not main:                       # the single models lie close together: their distance to the combination
                bx.plot(HS, 100 * (d.loc[key] / d.loc["combination L2"] - 1).to_numpy(), **st)
        bx.axhline(0, color=INK, lw=2.0)
        for x in (ax, bx):
            x.axvline(2, color=ORANGE, lw=.8, ls=(0, (2, 2)), zorder=0); x.grid(axis="y", color=LIGHT, lw=.5); x.set_axisbelow(True)
        ax.set_title(title); ax.set_ylabel(yl); ax.set_ylim(0, None); ax.set_xlim(.5, 14.5); ax.set_xticks([1, 2, 4, 6, 8, 10, 12, 14])
        bx.set_title(f"{title}: single models"); bx.set_ylabel("Error above the\ncombination (%)"); bx.set_xlabel("Horizon (days)"); bx.set_ylim(-1 if k == 0 else -2, None)
        letter(ax, "ab"[k], -.13); letter(bx, "cd"[k], -.13)
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncols=7, columnspacing=1.2, handlelength=2.2)
    return fig


def fig5_weather():
    fig = plt.figure(figsize=(7.0, 6.2), layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15])
    d = table("s_weather_energy")
    for k, (s, title) in enumerate((("areas", "Mean of 34 areas"), ("India", "India"))):
        ax = fig.add_subplot(gs[k, 0]); g = d[d.series == s].set_index("horizon")
        pre = "mase" if s == "areas" else "mape"
        ax.fill_between(HS, g[f"{pre}_L2star"], g[f"{pre}_L2"], color="#D9A441", alpha=.35, lw=0, label="still possible with\nperfect temperature")
        ax.fill_between(HS, g[f"{pre}_L2"], g[f"{pre}_L1"], color="#9CC3E0", alpha=.55, lw=0, label="gained with real\ntemperature forecasts")
        for l, c, n, ls in (("L0", "#8A949E", "demand only (L0)", ":"), ("L1", INK, "+ festivals (L1)", "--"), ("L2", BLUE, "+ forecasts (L2)", "-"), ("L2star", "#9A6B00", "perfect temperature (L2*)", "-.")):
            ax.plot(HS, g[f"{pre}_{l}"], color=c, ls=ls, lw=1.4, label=n)
        ax.set_title(title); ax.set_ylabel("Scaled error (MASE)" if s == "areas" else "Absolute error (%)"); ax.set_xticks([1, 2, 4, 6, 8, 10, 12, 14]); ax.set_ylim(0, None); ax.set_xlim(1, 14)
        ax.grid(axis="y", color=LIGHT, lw=.5); ax.set_axisbelow(True); letter(ax, "ab"[k], -.16)
        if k:
            ax.set_xlabel("Horizon (days)"); ax.legend(loc="lower right", fontsize=7, handlelength=2.0, labelspacing=.25, borderaxespad=.1)
    ax = fig.add_subplot(gs[:, 1])
    a, b = pd.read_csv(TAB / "s_states_energy_h2.csv", index_col=0), pd.read_csv(TAB / "s_states_energy_h7.csv", index_col=0)
    a, b = a.iloc[:34], b.iloc[:34]
    g2, g7 = 100 * (a["combination L2"] / a["combination L1"] - 1), 100 * (b["combination L2"] / b["combination L1"] - 1)
    o = g7.sort_values(ascending=False).index; y = np.arange(34)
    ax.axvline(0, color=INK, lw=.7)
    ax.hlines(y, g2[o], g7[o], color=LIGHT, lw=1.6, zorder=1)
    sig2, sig7 = a.p_weather_bh[o] < .05, b.p_weather_bh[o] < .05
    for g, sig, c, mk, n in ((g2[o], sig2, ORANGE, "o", "day-ahead (horizon 2)"), (g7[o], sig7, BLUE, "D", "horizon 7")):
        ax.scatter(g[sig.to_numpy()], y[sig.to_numpy()], s=17, color=c, marker=mk, zorder=3, label=n)
        ax.scatter(g[~sig.to_numpy()], y[~sig.to_numpy()], s=17, facecolor="white", edgecolor=c, marker=mk, zorder=3, lw=.9)
    ax.scatter([], [], s=17, facecolor="white", edgecolor=GREY, marker="o", lw=.9, label="open: not significant")
    ax.set_yticks(y, [SHORT.get(n, n) for n in o]); ax.set_ylim(-.8, 33.8); ax.set_xlabel("Change of the error with temperature forecasts (%)"); ax.set_title("Gain by area")
    ax.grid(axis="x", color=LIGHT, lw=.5); ax.set_axisbelow(True); ax.legend(loc="lower left", fontsize=7.5, handletextpad=.3); letter(ax, "c", -.38)
    return fig


SHORT = {"J&K(UT) & Ladakh(UT)": "Jammu, Kashmir, Ladakh", "UP": "Uttar Pradesh", "MP": "Madhya Pradesh", "HP": "Himachal Pradesh", "DNHDDPDCL": "Dadra, Daman and Diu", "DVC": "Damodar Valley (DVC)"}
FEST = {"new_year": "New Year", "sankranti": "Sankranti, Pongal", "republic_day": "Republic Day", "shivaratri": "Shivaratri", "holi": "Holi", "ugadi": "Ugadi", "ram_navami": "Ram Navami",
        "good_friday": "Good Friday", "april_14": "14 April (Ambedkar)", "may_day": "May Day", "eid_fitr": "Eid al-Fitr", "eid_adha": "Eid al-Adha", "muharram": "Muharram", "independence_day": "Independence Day",
        "raksha_bandhan": "Raksha Bandhan", "janmashtami": "Janmashtami", "ganesh_chaturthi": "Ganesh Chaturthi", "ganesh_visarjan": "Ganesh Visarjan", "onam": "Onam", "gandhi_jayanti": "Gandhi Jayanti",
        "dussehra": "Dussehra", "diwali": "Diwali", "chhath": "Chhath", "guru_nanak": "Guru Nanak", "christmas": "Christmas", "minor": "Three minor festivals"}


def fig6_festivals():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 4.4), width_ratios=[1.35, 1], layout="constrained")
    d = table("s_festival_families_energy").sort_values("MASE L0 areas"); y = np.arange(len(d))
    ax.hlines(y, d["MASE L1 areas"], d["MASE L0 areas"], color=LIGHT, lw=2.2, zorder=1)
    ax.scatter(d["MASE L0 areas"], y, s=20, facecolor="white", edgecolor=GREY, lw=1.1, zorder=3, label="without the calendar (L0)")
    ax.scatter(d["MASE L1 areas"], y, s=20, color=PURPLE, zorder=3, label="with the calendar (L1)")
    ax.set_yticks(y, [f"{FEST[f]} ({n})" for f, n in zip(d.festival, d.days)]); ax.set_xlabel("Day-ahead error, mean of 34 areas (MASE)"); ax.set_xlim(0, None)
    ax.set_title("By festival (number of days)"); ax.grid(axis="x", color=LIGHT, lw=.5); ax.set_axisbelow(True); ax.legend(loc="lower right", fontsize=7.5, handletextpad=.3); letter(ax, "a", -.52)
    e = table("s_encodings"); e = e[(e.horizon == 2) & (e.coding != "none")]
    rows, names = [], []
    for m in [m for m in ("ridge", "FM") if m in set(e.model)]:
        for dn in ("festival days", "other days"):
            for c in ("public holidays", "typed", "both"):
                r = e[(e.model == m) & (e.days == dn) & (e.coding == c)].iloc[0]; rows.append((m, dn, c, r["change %"], r.low, r.high))
    yy, k, ticks = [], 0, []
    col = {"public holidays": "#8A949E", "typed": PURPLE, "both": INK}; mk = {"public holidays": "s", "typed": "o", "both": "D"}
    for i, (m, dn, c, v, lo, hi) in enumerate(rows):
        if i and i % 3 == 0:
            k += .9
        bx.plot([lo, hi], [-k, -k], color=col[c], lw=1.3); bx.scatter(v, -k, s=20, color=col[c], marker=mk[c], zorder=3, label=c if i < 3 else None)
        if i % 3 == 1:
            ticks.append((-k, f"{m},\n{dn}"))
        k += 1
    bx.axvline(0, color=INK, lw=.7); bx.set_yticks([t[0] for t in ticks], [t[1] for t in ticks]); bx.set_xlabel("Change against no calendar (%)"); bx.set_title("By coding, day-ahead")
    bx.grid(axis="x", color=LIGHT, lw=.5); bx.set_axisbelow(True); bx.legend(loc="upper left", bbox_to_anchor=(0, -.13), ncols=3, fontsize=7.5, handletextpad=.2, columnspacing=.9); letter(bx, "b", -.36)
    return fig


MODELNAME = {"chronos2": "Chronos-2", "timesfm3": "TimesFM-3.0", "chronos3s": "Chronos-3-small", "chronos3b": "Chronos-3-base", "chronos3l": "Chronos-3-large"}


def fig7_foundation():
    fig = plt.figure(figsize=(7.0, 4.3), layout="constrained"); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05])
    d = pd.read_csv(TAB / "s_foundation_mase.csv", index_col=[0, 1])
    order = [("raw", "demand only"), ("adjusted, festivals", "adjusted: festivals"), ("own covariates", "own covariate input"), ("adjusted, festivals and temperature", "adjusted: festivals\nand temperature"),
             ("fine-tuned, own covariates", "fine-tuned, own\ncovariate input"), ("fine-tuned, adjusted", "fine-tuned, adjusted")]
    col = {"chronos2": BLUE, "timesfm3": GREEN, "chronos3s": ORANGE}; mk = {"chronos2": "o", "timesfm3": "s", "chronos3s": "D"}
    y = {n: -i for i, (n, _) in enumerate(order)}
    lg = {k[0]: v for k, v in d.iterrows() if not isinstance(k[1], str)}
    for k, h in enumerate((2, 7)):
        ax = fig.add_subplot(gs[k])
        for (m, n), r in d.iterrows():
            if m in col and n in y:
                ax.scatter(r[f"h{h}"], y[n] + {"chronos2": .2, "timesfm3": 0, "chronos3s": -.2}[m], s=24, color=col[m], marker=mk[m], zorder=3)
        ax.axvline(lg["LightGBM"][f"h{h}"], color=INK, lw=1.1, ls="--", zorder=1); ax.axvline(lg["ridge"][f"h{h}"], color=GREY, lw=1.1, ls=":", zorder=1)
        ax.set_title("Day-ahead (horizon 2)" if h == 2 else "Horizon 7"); ax.set_xlabel("MASE, 34 areas"); ax.set_ylim(-5.6, .6)
        ax.set_yticks([-i for i in range(6)], [n for _, n in order] if k == 0 else [""] * 6); ax.grid(color=LIGHT, lw=.5); ax.set_axisbelow(True); letter(ax, "ab"[k], -.75 if k == 0 else -.08)
    e = table("s_foundation_clean_days"); e = e[(e.arm == "adjusted, festivals and temperature") & (e.horizon == 2)]
    ax = fig.add_subplot(gs[2]); k = 0; tk = []
    for m in ("chronos2", "timesfm3", "chronos3s"):
        for p, fc in (("before", "white"), ("after", col[m])):
            r = e[(e.model == m) & (e.period == p)].iloc[0]
            ax.plot([r["LightGBM low"], r["LightGBM high"]], [-k, -k], color=col[m], lw=1.3); ax.scatter(r["vs LightGBM %"], -k, s=26, facecolor=fc, edgecolor=col[m], marker=mk[m], zorder=3, lw=1.1)
            tk.append((-k, f"{p} ({r.days} days)")); k += 1
        ax.text(.02, -(k - 1.5), MODELNAME[m], transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5, color=GREY)
        k += .6
    ax.axvline(0, color=INK, lw=1.1, ls="--"); ax.set_yticks([t[0] for t in tk], [t[1] for t in tk]); ax.set_title("Before and after the last\npossible training day"); ax.set_xlabel("Error against LightGBM (%)")
    ax.grid(axis="x", color=LIGHT, lw=.5); ax.set_axisbelow(True); letter(ax, "c", -.5)
    from matplotlib.lines import Line2D
    H = [Line2D([], [], ls="", marker=mk[m], color=col[m], ms=5, label=MODELNAME[m]) for m in col] + [Line2D([], [], color=INK, ls="--", lw=1.1, label="LightGBM"), Line2D([], [], color=GREY, ls=":", lw=1.1, label="ridge")]
    fig.legend(handles=H, loc="outside lower center", ncols=5, columnspacing=1.4)
    return fig


def fig8_ranges():
    fig = plt.figure(figsize=(7.0, 4.6), layout="constrained"); gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05])
    r = table("s_ranges_energy")
    ax = fig.add_subplot(gs[0, 0])
    S = [("combination L2", INK, "-", 2.0, "combination"), ("chronos2 L2, own deciles", BLUE, "--", 1.1, "Chronos-2, own"), ("timesfm3 L2, own deciles", GREEN, "--", 1.1, "TimesFM-3.0, own"),
         ("chronos3s L2, own deciles", ORANGE, "--", 1.1, "Chronos-3-small, own"), ("GRU L2, own deciles", "#B08900", ":", 1.3, "GRU, own")]
    for a, c, ls, lw, n in S:
        g = r[r.arm == a]
        if len(g):
            ax.plot(g.horizon, 100 * g.coverage, color=c, ls=ls, lw=lw, label=n)
    ax.axhline(80, color=GREY, lw=.8); ax.set_ylim(50, 100); ax.set_xlim(1, 14); ax.set_xticks([1, 2, 4, 6, 8, 10, 12, 14]); ax.set_xlabel("Horizon (days)"); ax.set_ylabel("Days inside the 80 % range (%)")
    ax.set_title("Coverage, 34 areas"); ax.grid(axis="y", color=LIGHT, lw=.5); ax.set_axisbelow(True); letter(ax, "a", -.27)
    ax = fig.add_subplot(gs[0, 1]); q = table("s_reliability_energy")
    ax.plot([0, 100], [0, 100], color=GREY, lw=.8)
    for h, c, mk in ((2, ORANGE, "o"), (7, BLUE, "D"), (14, "#0B2C4A", "s")):
        g = q[q.horizon == h]; ax.plot(10 * g.decile, 100 * g.share_below, color=c, marker=mk, ms=3.4, lw=1.1, label=f"horizon {h}")
    ax.set_xlabel("Stated probability (%)"); ax.set_ylabel("Observed share (%)"); ax.set_title("Reliability of the combination"); ax.legend(loc="upper left", fontsize=7.5); ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100]); ax.grid(color=LIGHT, lw=.5); ax.set_axisbelow(True); letter(ax, "b", -.27)
    ax = fig.add_subplot(gs[0, 2])
    for a, c, ls, lw, n in S:
        g = r[r.arm == a]
        if len(g):
            ax.plot(g.horizon, g.crps, color=c, ls=ls, lw=lw, label=n)
    ax.set_xlabel("Horizon (days)"); ax.set_ylabel("Quantile score (scaled)"); ax.set_title("Quality of the ranges"); ax.set_xlim(1, 14); ax.set_xticks([1, 2, 4, 6, 8, 10, 12, 14]); ax.set_ylim(0, None)
    ax.grid(axis="y", color=LIGHT, lw=.5); ax.set_axisbelow(True); ax.legend(loc="lower right", fontsize=7, handlelength=1.8, labelspacing=.3); letter(ax, "c", -.27)
    ax = fig.add_subplot(gs[1, :]); e = pd.read_csv(TAB / "s_example_energy.csv", parse_dates=["date"]); e = e[(e.area == "India") & (e.horizon == 2) & (e.date >= "2026-03-01") & (e.date <= "2026-10-31")]
    ax.fill_between(e.date, e.low, e.high, color="#9CC3E0", alpha=.8, lw=0, label="80 % range"); ax.plot(e.date, e.forecast, color=BLUE, lw=1.0, label="day-ahead forecast"); ax.plot(e.date, e.actual, color=INK, lw=.9, marker="o", ms=1.7, label="energy met")
    ax.set_ylabel("India (GWh per day)"); ax.set_title("Day-ahead forecast for India, March to October 2026"); ax.legend(loc="lower right", ncols=3, fontsize=7.5); ax.set_xlim(e.date.min(), e.date.max())
    import matplotlib.dates as md
    ax.xaxis.set_major_locator(md.MonthLocator()); ax.xaxis.set_major_formatter(md.DateFormatter("%b")); ax.grid(axis="y", color=LIGHT, lw=.5); ax.set_axisbelow(True); letter(ax, "d", -.075)
    return fig


TILES = {"JK": (0, 3), "PB": (1, 2), "CH": (1, 3), "HP": (1, 4), "HR": (2, 2), "DL": (2, 3), "UK": (2, 4), "AR": (2, 9), "RJ": (3, 2), "UP": (3, 3), "BR": (3, 4), "SK": (3, 6), "ML": (3, 7), "AS": (3, 8), "NL": (3, 9),
         "GJ": (4, 1), "MP": (4, 2), "CG": (4, 3), "JH": (4, 4), "DV": (4, 5), "WB": (4, 6), "TR": (4, 7), "MZ": (4, 8), "MN": (4, 9), "DN": (5, 1), "MH": (5, 2), "TS": (5, 3), "OD": (5, 4),
         "GA": (6, 1), "KA": (6, 2), "AP": (6, 3), "KL": (7, 2), "TN": (7, 3), "PY": (7, 4)}                                        # row, column; a schematic arrangement, not a map
CODE = {"Punjab": "PB", "Haryana": "HR", "Rajasthan": "RJ", "Delhi": "DL", "UP": "UP", "Uttarakhand": "UK", "HP": "HP", "J&K(UT) & Ladakh(UT)": "JK", "Chandigarh": "CH", "Chhattisgarh": "CG", "Gujarat": "GJ",
        "MP": "MP", "Maharashtra": "MH", "Goa": "GA", "DNHDDPDCL": "DN", "Andhra Pradesh": "AP", "Telangana": "TS", "Karnataka": "KA", "Kerala": "KL", "Tamil Nadu": "TN", "Puducherry": "PY", "Bihar": "BR", "DVC": "DV",
        "Jharkhand": "JH", "Odisha": "OD", "West Bengal": "WB", "Sikkim": "SK", "Arunachal Pradesh": "AR", "Assam": "AS", "Manipur": "MN", "Meghalaya": "ML", "Mizoram": "MZ", "Nagaland": "NL", "Tripura": "TR"}


def tiles(ax, value, cmap, lo, hi, fmt="{:.1f}"):
    """One square per area at its approximate place in the country, coloured by its value."""
    from matplotlib.colors import Normalize
    n = Normalize(lo, hi)
    for c, (r, k) in TILES.items():
        rgb = cmap(n(value[c]))
        ax.add_patch(Rectangle((k - .48, -r - .48), .96, .96, fc=rgb, ec="none"))
        lum = lambda q: np.dot([.2126, .7152, .0722], [x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in q[:3]])
        ink = "white" if 1.05 / (lum(rgb) + .05) > (lum(rgb) + .05) / .05 else "black"                                          # the one with the higher contrast
        ax.text(k, -r + .19, c, ha="center", va="center", fontsize=7.5, color=ink)
        ax.text(k, -r - .19, fmt.format(value[c]).replace("-", "\u2212"), ha="center", va="center", fontsize=7.5, color=ink)
    ax.set_xlim(.4, 9.6); ax.set_ylim(-7.6, .6); ax.set_aspect("equal"); ax.axis("off")
    return plt.cm.ScalarMappable(n, cmap)


def fig9_areas():
    """Day-ahead results of every area at its approximate place in the country."""
    d = pd.read_csv(TAB / "s_states_energy_h2.csv", index_col=0).loc[list(CODE)]
    d.index = [CODE[i] for i in d.index]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.35), layout="constrained")
    for a, v, cm, lo, hi, fmt, title, lab in (
            (ax, d["MAPE combination L2"], "Blues", 0, 9, "{:.1f}", "Mean absolute error", "Error of the day-ahead forecast (%)"),
            (bx, 100 * (d["combination L2"] / d["seasonal naive"] - 1), "Greens_r", -100, 0, "{:.0f}", "Change against the seasonal naive forecast", "Change of the error (%)")):
        m = tiles(a, v, matplotlib.colormaps[cm], lo, hi, fmt)
        a.set_title(title)
        c = fig.colorbar(m, ax=a, orientation="horizontal", shrink=.62, aspect=32, pad=.01); c.set_label(lab, fontsize=8); c.outline.set_visible(False)
    letter(ax, "a", -.07, 1.015); letter(bx, "b", -.07, 1.015)
    return fig


def fig10_operator():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.8), width_ratios=[1.9, 1], layout="constrained")
    d = pd.read_csv(TAB / "s_operator_daily.csv", parse_dates=["date"]).set_index("date")
    m = d[["operator", "combination L2"]].resample("MS").mean(); n = d.operator.resample("MS").count(); m = m[n >= 10]
    x = m.index
    ax.plot(x, m.operator, color=ORANGE, marker="s", ms=3, lw=1.1, label="Grid-India, as published"); ax.plot(x, m["combination L2"], color=INK, marker="o", ms=3, lw=1.6, label="BharatLoad")
    ax.set_ylabel("Mean absolute error (%)"); ax.set_title("Day-ahead, all-India energy, monthly mean"); ax.set_ylim(0, None); ax.legend(loc="lower left", fontsize=7.5, ncols=2); ax.grid(axis="y", color=LIGHT, lw=.5); ax.set_axisbelow(True); letter(ax, "a", -.1)
    import matplotlib.dates as md
    ax.xaxis.set_major_locator(md.MonthLocator(bymonth=(1, 7))); ax.xaxis.set_major_formatter(md.DateFormatter("%b %Y"))
    for k, c, lw, n_ in (("operator", ORANGE, 1.2, "Grid-India"), ("combination L2", INK, 1.8, "BharatLoad")):
        v = np.sort(d[k].to_numpy()); bx.plot(v, 100 * np.arange(1, len(v) + 1) / len(v), color=c, lw=lw, label=n_)
    bx.set_xlim(0, 8); bx.set_ylim(0, 100); bx.set_xlabel("Absolute error of a day (%)"); bx.set_ylabel("Share of days (%)"); bx.set_title("Distribution over days"); bx.legend(loc="lower right", fontsize=7.5)
    bx.grid(color=LIGHT, lw=.5); bx.set_axisbelow(True); letter(bx, "b", -.24)
    return fig


def fig12_live():
    f = sorted((core.DATA / "live").glob("live_forecast_*.csv"))[-1]
    d = pd.read_csv(f, parse_dates=["origin", "target_date"]); E = pd.read_csv(core.DATA / "energy_GWh.csv", index_col=0, parse_dates=True); P = pd.read_csv(core.DATA / "peak_MW.csv", index_col=0, parse_dates=True)
    later = {q: pd.read_csv(core.ROOT / f"data/ops_v1_daily/new_{q}_input.csv", index_col=0, parse_dates=True).loc[:"2026-12-31"] for q in ("energy", "peak")}       # the days before the registered test
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 4.0), layout="constrained"); t0 = d.origin.iloc[0]
    import matplotlib.dates as md
    for ax, (a, q), l in zip(axs.flat, [("India", "energy"), ("India", "peak"), ("Maharashtra", "energy"), ("UP", "energy"), ("Tamil Nadu", "energy"), ("Delhi", "energy")], "abcdef"):
        s = (E if q == "energy" else P)[a].loc[t0 - pd.Timedelta(days=27):t0]; k = 1000 if q == "peak" else 1
        g = d[(d.area == a) & (d.quantity == q)]
        ax.fill_between(g.target_date, g.low10 / k, g.high90 / k, color="#9CC3E0", alpha=.8, lw=0); ax.plot(g.target_date, g.forecast / k, color=BLUE, lw=1.4, marker="o", ms=2.2); ax.plot(s.index, s / k, color=INK, lw=1.0, marker="o", ms=1.8)
        n = later[q][a] / k; ax.plot(n.index, n, color=INK, lw=.8, ls=":", marker="o", ms=3.4, mfc="white", mew=.9, zorder=5)
        ax.set_title(f"{SHORT.get(a, a)}, {'peak demand (GW)' if q == 'peak' else 'energy (GWh)'}"); ax.xaxis.set_major_locator(md.DayLocator(bymonthday=(1, 15))); ax.xaxis.set_major_formatter(md.DateFormatter("%d %b"))
        ax.grid(axis="y", color=LIGHT, lw=.5); ax.set_axisbelow(True); letter(ax, l, -.2)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=INK, marker="o", ms=3, lw=1, label="published before the forecast"), Line2D([], [], color=INK, marker="o", ms=3.6, lw=.8, ls=":", mfc="white", mew=.9, label="published later"), Line2D([], [], color=BLUE, marker="o", ms=3, lw=1.4, label="forecast"), Rectangle((0, 0), 1, 1, fc="#9CC3E0", label="80 % range")],
               loc="outside lower center", ncols=4)
    return fig


def fig11_quarter():
    """The day in quarter hours: the week of the highest demand, the error by time of day, and the comparison with the operator."""
    import quarter as Q
    q = Q.blocks("quarter")
    z, r = np.load(Q.OUT / "forecasts_h2.npz"), np.load(Q.OUT / "ranges_h2.npz")
    T = pd.DatetimeIndex(z["day"]); names = list(z["names"])
    f = pd.DataFrame(z["P"][names.index("system")], index=T)
    top = q.reindex(T).max(axis=1).idxmax()
    w = pd.date_range(top - pd.Timedelta(days=top.dayofweek), periods=7)                        # Monday to Sunday of the week with the highest demand
    x = pd.date_range(w[0], periods=7 * 96, freq="15min")
    fig = plt.figure(figsize=(7.0, 4.9), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1], width_ratios=[1.35, 1])
    ax, bx, cx = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    lo, hi = [pd.DataFrame(r[k], index=T).loc[w].to_numpy().ravel() / 1000 for k in ("low", "high")]
    ax.fill_between(x, lo, hi, color="#9CC3E0", alpha=.8, lw=0, label="80 % range"); ax.plot(x, f.loc[w].to_numpy().ravel() / 1000, color=BLUE, lw=1.2, label="day-ahead forecast")
    ax.plot(x, q.loc[w].to_numpy().ravel() / 1000, color=INK, lw=.9, label="demand met")
    import matplotlib.dates as md
    ax.xaxis.set_major_locator(md.DayLocator()); ax.xaxis.set_major_formatter(md.DateFormatter("%a %d %b")); ax.set_xlim(x[0], x[-1])
    ax.set_ylabel("Demand of India (GW)"); ax.set_title(f"Week with the highest demand, {w[0].day} to {w[-1].day} {w[-1]:%B %Y}"); ax.grid(axis="y", color=LIGHT, lw=.5); ax.set_axisbelow(True)
    ax.legend(loc="lower right", bbox_to_anchor=(1, .985), ncols=3, fontsize=7.5, borderaxespad=0); letter(ax, "a", -.055)
    b = pd.read_csv(TAB / "s_quarter_by_block.csv", index_col=0)
    h = b.index.to_numpy() / 4
    for k, c, ls, lw, n in (("last week", "#9AA1A9", ":", 1.3, "same weekday of last week"), ("last week's shape", GREEN, "--", 1.2, "last week's shape, our energy"), ("system", INK, "-", 1.8, "BharatLoad"), ("system, energy known", PURPLE, "-.", 1.2, "BharatLoad, energy known")):
        bx.plot(h, b[k], color=c, ls=ls, lw=lw, label=n)
    bx.set_xlim(0, 24); bx.set_xticks(range(0, 25, 4)); bx.set_ylim(0, None); bx.set_xlabel("Hour of the day"); bx.set_ylabel("Mean absolute error (%)"); bx.set_title("Error by time of day"); bx.grid(axis="y", color=LIGHT, lw=.5); bx.set_axisbelow(True)
    bx.legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncols=2, fontsize=7.5); letter(bx, "b", -.12)
    d = pd.read_csv(TAB / "s_quarter_daily.csv", index_col=0, parse_dates=True)
    d = d[["operator, published", "system"]].dropna()
    for k, c, lw, n in (("operator, published", ORANGE, 1.2, "Grid-India, as published"), ("system", INK, 1.8, "BharatLoad")):
        v = np.sort(d[k].to_numpy()); cx.plot(v, 100 * np.arange(1, len(v) + 1) / len(v), color=c, lw=lw, label=n)
    cx.set_xlim(0, 11); cx.set_xticks(range(0, 11, 2)); cx.set_ylim(0, 100); cx.set_xlabel("Mean error of a day over 96 values (%)"); cx.set_ylabel("Share of days (%)"); cx.set_title(f"{len(d)} days in 2026"); cx.grid(color=LIGHT, lw=.5); cx.set_axisbelow(True)
    cx.legend(loc="lower right", fontsize=7.5); letter(cx, "c", -.2)
    return fig


ALL = ["fig1_timing", "fig2_system", "fig3_effects", "fig4_accuracy", "fig5_weather", "fig6_festivals", "fig7_foundation", "fig8_ranges", "fig9_areas", "fig10_operator", "fig11_quarter", "fig12_live"]


if __name__ == "__main__":                 # python figures.py [NAME ...]   draws and saves the figures as PNG and PDF
    import sys
    set_style()
    for n in sys.argv[1:] or ALL:
        save(globals()[n](), n)
        print(n)

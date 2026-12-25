"""Figures of the paper. Each function draws one figure from the result tables and saves it as PNG and PDF.

The look comes from set_style(); widths are the full page width of the journal (7.2 inches) or one column (3.5 inches).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, Rectangle

import core

OUT = core.ROOT / "manuscript/ops_v1_src/figures"
TAB = core.ROOT / "results/ops_v1/tables"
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
            ax.text(d, 2.36, str(d), ha="center", va="center", fontsize=7.5, color=BLUE if d == 2 else GREY, fontweight="bold" if d == 2 else "normal")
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
    bar(.83, 1, 7, BLUE, "archived forecasts, lead 1 to 7 days")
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

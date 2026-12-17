"""Figures for the alarm gap, from main_report.xlsx.

    python plot_gap.py main_report.xlsx --out figures

fig_gap_by_tier.png     each dot = one sentence's mean alarm; black = tier mean with 95% CI
fig_gap_hedged.png      tier means with 95% CI, hedged vs not hedged wording
"""
import argparse, os

import matplotlib
matplotlib.use("Agg") if __name__ == "__main__" else None
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
LABELS = ["normal /\nruled out", "incidental", "follow-up", "possibly\nserious"]


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#BBBBBB")
    ax.tick_params(colors=MUTED)
    ax.yaxis.grid(True, color="#EEEEEE", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(1, 9)
    ax.set_yticks(range(1, 10))


def plot_by_tier(report, title_note=""):
    ps = pd.read_excel(report, sheet_name="per_sentence")
    bt = pd.read_excel(report, sheet_name="gap_by_tier")
    ps = ps[ps.n > 0]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=110)
    for t in range(4):
        y = ps[ps.tier == t].mean_alarm
        ax.scatter(t + rng.uniform(-0.18, 0.18, len(y)), y, s=14, color=BLUE, alpha=0.35, lw=0)
    ax.errorbar(bt.tier, bt.mean_alarm, yerr=[bt.mean_alarm - bt.ci_low, bt.ci_high - bt.mean_alarm],
                fmt="o", color=INK, ms=8, capsize=5, lw=2, zorder=3)
    for r in bt.itertuples():
        ax.annotate(f"{r.mean_alarm:.2f}", (r.tier + 0.24, r.mean_alarm), va="center", color=INK, fontsize=10)
    ax.set_xticks(range(4), [f"{l}\n(n={int((ps.tier == t).sum())})" for t, l in enumerate(LABELS)])
    ax.set_xlim(-0.5, 3.6)
    ax.set_xlabel("finding tier (from the report's MeSH labels)", color=MUTED)
    ax.set_ylabel("mean lay alarm (1 = not worried, 9 = very alarmed)", color=MUTED)
    ax.set_title("How alarming report sentences feel, by what the X-ray showed" + title_note, loc="left",
                 fontsize=11, color=INK)
    _style(ax)
    fig.text(0.01, 0.01, "Dots: one sentence each (mean of its raters). Black: tier mean with 95% bootstrap CI.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def plot_hedged(report, title_note=""):
    bf = pd.read_excel(report, sheet_name="gap_by_feature")
    bf = bf[bf.feature == "hedged"].copy()
    bf["value"] = bf.value.astype(str).str.lower().eq("true")
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=110)
    for val, col, dx, name in [(False, BLUE, -0.12, "plain wording"), (True, ORANGE, 0.12, "hedged wording")]:
        d = bf[bf.value == val]
        if len(d):
            ax.errorbar(d.tier + dx, d.mean_alarm, yerr=[d.mean_alarm - d.ci_low, d.ci_high - d.mean_alarm],
                        fmt="o", color=col, ms=8, capsize=4, lw=2, label=f"{name}")
    ax.set_xticks(range(4), LABELS)
    ax.set_xlabel("finding tier (from the report's MeSH labels)", color=MUTED)
    ax.set_ylabel("mean lay alarm (1-9), 95% CI", color=MUTED)
    ax.set_title("Hedged wording ('may represent', 'possible') vs plain" + title_note, loc="left",
                 fontsize=11, color=INK)
    ax.legend(frameon=False, loc="upper left")
    _style(ax)
    fig.tight_layout()
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, fn in [("fig_gap_by_tier.png", plot_by_tier), ("fig_gap_hedged.png", plot_hedged)]:
        fig = fn(a.report, a.note)
        fig.savefig(os.path.join(a.out, name), dpi=300)
        print("wrote", os.path.join(a.out, name))


if __name__ == "__main__":
    main()
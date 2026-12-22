"""Figure 2 of the report: distortion vs. detection, and the column sweep.

Two panels at the NeurIPS text width (5.5 in):
  left:  textGrain budget sweep (m = 16) with KGW, MCMark and Gumbel-max;
  right: zoom on beta = 0.2 with m = 16 / 32 / 64 / 128 columns.

Every coordinate comes from output/qwen35_comparison/plot_data.csv; bars are
95% Wilson intervals from the detection counts (n = 100 per point).

    .venv/bin/python -I report/scripts/make_fig_tradeoff.py
"""
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "output/qwen35_comparison/plot_data.csv"
OUT = ROOT / "report/figures/fig_tradeoff.pdf"

# Two series colours; checked with the dataviz palette validator on white.
INK, MUTED, GRID = "#000000", "#000000", "#D5D9DD"
TEAL, ORANGE = "#008F97", "#EB6834"


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (mid - half), 100 * (mid + half)


def load():
    rows = {}
    with open(DATA, newline="") as f:
        for r in csv.DictReader(f):
            n = int(r["n"])
            rate = float(r["detection_rate"])
            lo, hi = wilson(round(rate * n), n)
            rows[r["condition"]] = dict(
                series=r["series"], beta=float(r["beta"]) if r["beta"] else None,
                kl=float(r["mean_token_kl"]), rate=100 * rate, lo=lo, hi=hi,
                main=r["shown_main"] == "True")
    return rows


def main():
    d = load()
    sweep = ["control"] + sorted(
        (c for c, r in d.items() if r["series"] == "Certified beta sweep" and r["main"]),
        key=lambda c: d[c]["beta"])
    kgw = ["kgw_0.05", "kgw_0.1", "kgw_0.2"]
    cols = {16: "budget_ot_0.2", 32: "columns_32_beta_0.2",
            64: "columns_64_beta_0.2", 128: "columns_128_beta_0.2"}

    plt.rcParams.update({
        "font.family": ["Arial", "Helvetica", "Nimbus Sans", "Liberation Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans", "mathtext.it": "Nimbus Sans:italic",
        "mathtext.bf": "Nimbus Sans:bold",
        "axes.unicode_minus": False,
        "font.size": 8.5,
        "pdf.fonttype": 42,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    })
    fig, (ax, zx) = plt.subplots(
        1, 2, figsize=(5.5, 1.72), gridspec_kw=dict(width_ratios=[2.05, 1], wspace=0.24))

    ring = dict(markeredgecolor="white", markeredgewidth=0.6)
    dot = dict(color=TEAL, marker="o", markersize=3.4, **ring)
    square = dict(marker="s", markersize=3.8, markerfacecolor="white",
                  markeredgecolor=ORANGE, markeredgewidth=0.9, color=ORANGE)
    diamond = dict(marker="D", markersize=3.6, markerfacecolor="white",
                   markeredgecolor=TEAL, markeredgewidth=0.9, ls="none")

    def bars(axis, names, color):
        for c in names:
            axis.plot([d[c]["kl"]] * 2, [d[c]["lo"], d[c]["hi"]], color=color,
                      alpha=0.32, lw=0.8, solid_capstyle="butt", zorder=2)

    def lab(axis, c, text, dx, dy, ha="left", va="center", color=INK, size=8):
        axis.annotate(text, (d[c]["kl"], d[c]["rate"]), xytext=(dx, dy),
                      textcoords="offset points", ha=ha, va=va, color=color, fontsize=size)

    def style(axis):
        for s in ("top", "right", "left"):
            axis.spines[s].set_visible(False)
        axis.spines["bottom"].set_linewidth(0.6)
        axis.tick_params(axis="y", length=0, pad=3)
        axis.tick_params(axis="x", length=2.5, width=0.6, pad=2)

    # ---- (a) trade-off -------------------------------------------------------
    for y in (25, 50, 75, 100):
        ax.axhline(y, color=GRID, lw=0.6, ls=(0, (3, 2)), zorder=0)
    bars(ax, sweep, TEAL)
    bars(ax, kgw + ["mcmark", "gumbel"], ORANGE)
    ax.plot([d[c]["kl"] for c in kgw], [d[c]["rate"] for c in kgw], lw=0.9, zorder=3, **square)
    for c in ("mcmark", "gumbel"):
        ax.plot(d[c]["kl"], d[c]["rate"], ls="none", zorder=3, **square)
    ax.plot([d[c]["kl"] for c in sweep], [d[c]["rate"] for c in sweep], lw=1.1, zorder=5,
            solid_joinstyle="round", **dot)

    lab(ax, "budget_ot_0.05", r"$\beta=0.05$", 5, -3)
    lab(ax, "budget_ot_0.1", "0.1", 5, -4)
    lab(ax, "budget_ot_0.2", "0.2", 3, -7, va="top")
    lab(ax, "budget_ot_0.4", "0.4", 2, -7, ha="center", va="top")
    lab(ax, "budget_ot_1", r"$\beta=1$", 0, -7, ha="center", va="top")
    lab(ax, "kgw_0.1", "KGW", -6, 4, ha="right", va="bottom", color=MUTED)
    lab(ax, "mcmark", "MCMark", -1, 7, ha="center", va="bottom", color=MUTED)
    lab(ax, "gumbel", "Gumbel-max", 0, -8, ha="center", va="top", color=MUTED)

    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(0, 112)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8", "1.0"])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Distortion: mean token KL (nats/token)", labelpad=2)
    ax.set_ylabel("Detection rate (%)", labelpad=2)
    style(ax)
    handles = [Line2D([], [], lw=1.1, **dot), Line2D([], [], ls="none", **square)]
    ax.legend(handles, [r"textGrain, budget $\beta$ ($m=16$)", "other watermarks"],
              loc="lower right", bbox_to_anchor=(1.0, 0.03), frameon=False, fontsize=8,
              handlelength=1.7, handletextpad=0.6, labelspacing=0.35, borderaxespad=0.2)

    # ---- (b) column sweep at beta = 0.2 --------------------------------------
    for y in (80, 90, 100):
        zx.axhline(y, color=GRID, lw=0.6, ls=(0, (3, 2)), zorder=0)
    bars(zx, list(cols.values()), TEAL)
    bars(zx, ["kgw_0.2"], ORANGE)
    zx.plot(d["kgw_0.2"]["kl"], d["kgw_0.2"]["rate"], ls="none", zorder=3, **square)
    zx.plot(d[cols[16]]["kl"], d[cols[16]]["rate"], ls="none", zorder=5, **dot)
    for m in (32, 64, 128):
        zx.plot(d[cols[m]]["kl"], d[cols[m]]["rate"], zorder=5, **diamond)
    lab(zx, cols[16], r"$m=16$", 5, -5)
    lab(zx, cols[32], "32", 5, -3)
    lab(zx, cols[64], "64", -5, 4, ha="right")
    lab(zx, cols[128], "128", 5, 3)
    lab(zx, "kgw_0.2", "KGW", -5, 3, ha="right", color=MUTED)
    zx.set_xlim(0.180, 0.215)
    zx.set_ylim(75, 101.5)
    zx.set_xticks([0.18, 0.19, 0.20, 0.21])
    zx.set_xticklabels(["0.18", "0.19", "0.20", "0.21"])
    zx.set_yticks([80, 90, 100])
    zx.set_xlabel("Mean token KL (nats/token)", labelpad=2)
    style(zx)
    zx.set_title(r"Column sweep at $\beta=0.2$", fontsize=8.5, color=INK,
                 loc="center", pad=3)

    fig.subplots_adjust(left=0.075, right=0.995, top=0.915, bottom=0.215)
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=300)

    print(f"{'condition':22s} {'KL':>7s} {'rate%':>6s}  95% Wilson")
    for c in sweep + list(cols.values())[1:] + kgw + ["mcmark", "gumbel"]:
        r = d[c]
        print(f"{c:22s} {r['kl']:7.4f} {r['rate']:6.1f}  [{r['lo']:.1f}, {r['hi']:.1f}]")


if __name__ == "__main__":
    main()

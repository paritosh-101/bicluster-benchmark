"""Generate the five vector PDF figures of the paper into figures/ (repository root).

Usage (from the repository root): python tools/make_figures.py

Produces:
  fig1_design.pdf            (Fig. 1: overview of the benchmark)
  fig2_rho_regret.pdf        (Fig. 2: rank agreement and model-selection regret)
  fig3_rho_scenarios_d2.pdf  (Fig. 3: per-scenario rank-agreement heatmap)
  fig4_s10_ladder_d2.pdf     (Fig. 4: similarity ladder of the planted truth)
  fig5_yeast_go.pdf          (Fig. 5: yeast GO enrichment agreement and selection)
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures")
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd

from experiments.d1x.aggregate import INDICES

MM = 1 / 25.4
W = 170 * MM
OKABE = {
    "black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
    "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
}
FILL = {
    "data": "#E6F1FA", "cand": "#FDF0D5", "idx": "#E0F2EC",
    "ref": "#F5E3EC", "eval": "#EFEFEF", "card": "#FFFFFF",
}
D2_ORDER_SCEN = [
    "S1", "S2", "S3", "S3b", "S4", "S5", "S6", "S7", "S8", "S9",
    "S10_c0.00", "S10_c0.50", "S10_c0.80", "S10_c0.95", "S10_c1.00", "S11",
]
SCEN_LABELS = {
    "S1": "Additive", "S2": "Scaling", "S3": "Shift+scale", "S3b": "Mixed-sign",
    "S4": "Size/noise mix", "S5": "Overlap", "S6": "Thin columns", "S7": "Clones",
    "S8": "Graded noise", "S9": "Tiling + small",
    "S10_c0.00": "Ladder $c=0$", "S10_c0.50": "Ladder $c=0.5$",
    "S10_c0.80": "Ladder $c=0.8$", "S10_c0.95": "Ladder $c=0.95$",
    "S10_c1.00": "Ladder $c=1$", "S11": "Nested",
}
DISPLAY_OVERRIDES = {
    "AvgVE^T": r"$\mathrm{AvgVE}^{\mathrm{T}}$",
    "NVE_cov": r"$\mathrm{NVE}_{\mathrm{cov}}$",
    "R2adj": r"$R^2_{\mathrm{adj}}$",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.0, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def display_label(key):
    raw = INDICES[key][0]
    return DISPLAY_OVERRIDES.get(raw, raw)


def _rho(res, cond):
    s = pd.read_csv(os.path.join(res, cond, "rho_summary.csv"))
    return s[s.external == "ce"]


def index_order(res):
    s = _rho(res, "D2")
    s = s[(s.subset == "algorithm") & (s.scenario == "ALL")]
    return list(s.sort_values("mean_rho", ascending=False)["index"])


def _box(ax, x, y, w, h, fc, ec="#555555", lw=0.65, r=1.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw))


def _arrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7.2, lw=0.85, color="#333333"))


def _draw_matrix_icon(ax, x, y, w, h):
    ax.add_patch(Rectangle((x, y), w, h, fc="#FFFFFF", ec="#666666", lw=0.55))
    for frac in (0.25, 0.5, 0.75):
        ax.plot([x + w * frac, x + w * frac], [y, y + h], color="#E2E2E2", lw=0.35)
        ax.plot([x, x + w], [y + h * frac, y + h * frac], color="#E2E2E2", lw=0.35)
    ax.add_patch(Rectangle((x + w * 0.08, y + h * 0.56), w * 0.34, h * 0.34,
                           fc=OKABE["blue"], alpha=0.55, ec=OKABE["blue"], lw=0.5))
    ax.add_patch(Rectangle((x + w * 0.44, y + h * 0.24), w * 0.32, h * 0.38,
                           fc=OKABE["orange"], alpha=0.55, ec=OKABE["orange"], lw=0.5))
    ax.add_patch(Rectangle((x + w * 0.62, y + h * 0.08), w * 0.30, h * 0.28,
                           fc=OKABE["green"], alpha=0.55, ec=OKABE["green"], lw=0.5))


def _draw_rank_icon(ax, x, y, w, h):
    bars_l = [0.85, 0.62, 0.40, 0.22]
    bars_r = [0.80, 0.45, 0.65, 0.20]
    row_h = h / 4.8
    gap = h / 4.0
    half = w * 0.41
    for k, (bl, br) in enumerate(zip(bars_l, bars_r)):
        yy = y + h - (k + 1) * gap + 0.25
        ax.add_patch(Rectangle((x, yy), half * bl, row_h, fc=OKABE["blue"], alpha=0.75, ec="none"))
        ax.add_patch(Rectangle((x + w - half * br, yy), half * br, row_h,
                               fc=OKABE["vermillion"], alpha=0.75, ec="none"))
    ax.plot([x + w * 0.5, x + w * 0.5], [y + 0.3, y + h - 0.15], color="#888888", lw=0.45, ls="--")


def make_fig1():
    fig = plt.figure(figsize=(W, 67 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 170)
    ax.set_ylim(0, 67)
    ax.axis("off")

    # Stage 1: Input data
    _box(ax, 1, 2.5, 35.5, 62, FILL["data"])
    ax.text(18.75, 61.1, "1. Input data", ha="center", va="center", fontweight="bold", fontsize=7.0)
    _draw_matrix_icon(ax, 10.5, 46.5, 16.5, 10.2)
    ax.text(18.75, 42.8, "Synthetic matrices", ha="center", va="center", fontweight="bold", fontsize=6.0)
    ax.text(18.75, 34.4, "16 structural scenarios,\nPreli\u0107-style series, and\nscaled-up matrices\n(planted truth known)",
            ha="center", va="center", fontsize=5.55, linespacing=1.32)
    ax.plot([4.5, 33.0], [23.6, 23.6], color="#9BB6CE", lw=0.55)
    ax.text(18.75, 19.6, "Real gene expression", ha="center", va="center", fontweight="bold", fontsize=6.0)
    ax.text(18.75, 11.4, "17 yeast expression\ndata sets\n(truth unknown)",
            ha="center", va="center", fontsize=5.55, linespacing=1.32)

    # Stage 2: Candidate solutions
    _box(ax, 40.5, 2.5, 35.5, 62, FILL["cand"])
    ax.text(58.25, 61.1, "2. Candidate solutions", ha="center", va="center", fontweight="bold", fontsize=7.0)

    _box(ax, 42.8, 40.5, 30.9, 16.5, FILL["card"], ec="#B59B6B", lw=0.5, r=1.1)
    ax.text(58.25, 53.8, "Algorithm outputs", ha="center", va="center", fontweight="bold", fontsize=6.0)
    ax.text(58.25, 46.3, "12 algorithms in 15 settings\nacross a grid of $K$ values\n(solutions a user compares)",
            ha="center", va="center", fontsize=5.45, linespacing=1.28)

    _box(ax, 42.8, 20.8, 30.9, 17.0, FILL["card"], ec="#B59B6B", lw=0.5, r=1.1)
    ax.text(58.25, 34.6, "Corrupted truth", ha="center", va="center", fontweight="bold", fontsize=6.0)
    ax.text(58.25, 26.8, "24 controlled perturbations\n(noise, shrink, expand, split,\nmerge, duplicate, drop, random)",
            ha="center", va="center", fontsize=5.35, linespacing=1.28)

    _box(ax, 42.8, 5.2, 30.9, 12.8, FILL["card"], ec="#B59B6B", lw=0.5, r=1.1)
    ax.text(58.25, 14.8, "Planted truth itself", ha="center", va="center", fontweight="bold", fontsize=6.0)
    ax.text(58.25, 9.3, "Tests index response as data\nproperties vary (synthetic only)",
            ha="center", va="center", fontsize=5.45, linespacing=1.28)

    # Stage 3: Parallel scoring
    _box(ax, 81.5, 35.2, 43.5, 29.3, FILL["idx"])
    ax.text(103.25, 61.3, "3a. Internal quality indices", ha="center", va="center", fontweight="bold", fontsize=6.9)
    ax.text(103.25, 56.8, "scored from the data alone", ha="center", va="center", style="italic", fontsize=5.6,
            color="#2E5A4F")
    ax.text(84.0, 44.8,
            "\u2022 7 single-bicluster coherence indices\n"
            "\u2022 5 solution-level indices\n"
            "   (separability, coverage, explained\n"
            "   variance)\n"
            "\u2022 2 baselines (random score, mean size)",
            ha="left", va="center", fontsize=5.55, linespacing=1.34)

    _box(ax, 81.5, 2.5, 43.5, 29.3, FILL["ref"])
    ax.text(103.25, 28.6, "3b. True-quality reference", ha="center", va="center", fontweight="bold", fontsize=6.9)
    ax.text(103.25, 24.1, "scored against truth or biology", ha="center", va="center", style="italic", fontsize=5.6,
            color="#6B3A52")
    ax.text(84.0, 12.8,
            "\u2022 Synthetic data: agreement with the\n"
            "   planted truth (3 external scores)\n"
            "\u2022 Yeast data: Gene Ontology (GO)\n"
            "   enrichment vs. size-matched random\n"
            "   gene sets",
            ha="left", va="center", fontsize=5.55, linespacing=1.34)

    # Stage 4: Evaluation
    _box(ax, 130.5, 2.5, 38.5, 62, FILL["eval"])
    ax.text(149.75, 61.1, "4. Benchmark evaluation", ha="center", va="center", fontweight="bold", fontsize=6.9)

    _box(ax, 132.8, 37.6, 33.9, 19.4, FILL["card"], ec="#999999", lw=0.5, r=1.1)
    ax.text(149.75, 54.0, "Ranking agreement", ha="center", va="center", fontweight="bold", fontsize=6.0)
    _draw_rank_icon(ax, 141.5, 46.2, 16.5, 5.6)
    ax.text(149.75, 41.5, "Do internal scores order\ncandidates like true quality?\n(Spearman correlation)",
            ha="center", va="center", fontsize=5.4, linespacing=1.24)

    _box(ax, 132.8, 19.8, 33.9, 15.2, FILL["card"], ec="#999999", lw=0.5, r=1.1)
    ax.text(149.75, 32.0, "Selection loss (regret)", ha="center", va="center", fontweight="bold", fontsize=6.0)
    ax.text(149.75, 25.0, "How much quality is lost\nwhen picking the top-ranked\nsolution? (regret & top-1 rate)",
            ha="center", va="center", fontsize=5.4, linespacing=1.24)

    _box(ax, 132.8, 5.2, 33.9, 12.0, FILL["card"], ec="#999999", lw=0.5, r=1.1)
    ax.text(149.75, 14.2, "Failure modes & run time", ha="center", va="center", fontweight="bold", fontsize=6.0)
    ax.text(149.75, 8.8, "Sensitivity to data structure,\nsimilar patterns, and cost",
            ha="center", va="center", fontsize=5.4, linespacing=1.24)

    # Connectors
    _arrow(ax, (36.5, 33.5), (40.5, 33.5))
    ax.plot([76.0, 78.7], [33.5, 33.5], color="#333333", lw=0.85)
    ax.plot([78.7, 78.7], [17.15, 49.85], color="#333333", lw=0.85)
    _arrow(ax, (78.7, 49.85), (81.5, 49.85))
    _arrow(ax, (78.7, 17.15), (81.5, 17.15))
    ax.plot([125.0, 127.7], [49.85, 49.85], color="#333333", lw=0.85)
    ax.plot([125.0, 127.7], [17.15, 17.15], color="#333333", lw=0.85)
    ax.plot([127.7, 127.7], [17.15, 49.85], color="#333333", lw=0.85)
    _arrow(ax, (127.7, 33.5), (130.5, 33.5))

    fig.savefig(os.path.join(OUT, "fig1_design.pdf"))
    plt.close(fig)


def make_fig2(res, order):
    """Merged 2-panel figure: (a) Rank agreement on confirmatory suite; (b) Selection regret."""
    s = _rho(res, "D2")
    s = s[s.scenario == "ALL"].set_index(["subset", "index"])
    y = np.arange(len(order))

    fig, (a1, ac, a2) = plt.subplots(
        1, 3, figsize=(W, 78 * MM), sharey=True,
        gridspec_kw={"width_ratios": [1.0, 0.27, 1.0], "wspace": 0.0},
    )

    # Alternating light-grey row bands across both panels and the center label gutter
    for yi in y:
        if yi % 2 == 0:
            for ax in (a1, ac, a2):
                ax.axhspan(yi - 0.5, yi + 0.5, facecolor="#F0F1F4", edgecolor="none", zorder=0)

    # Panel (a): Rank agreement
    for k, (sub, lab, mk, col, dy) in enumerate([
        ("algorithm", "Algorithm outputs", "o", OKABE["blue"], -0.17),
        ("corruption", "Truth and corruptions", "s", OKABE["orange"], 0.17),
    ]):
        m = np.array([s.loc[(sub, i), "mean_rho"] for i in order])
        lo = np.array([s.loc[(sub, i), "ci_lo"] for i in order])
        hi = np.array([s.loc[(sub, i), "ci_hi"] for i in order])
        a1.errorbar(m, y + dy, xerr=[m - lo, hi - m], fmt=mk, ms=3.3, color=col,
                    mfc=col if k == 0 else "white", elinewidth=0.8, capsize=1.4, label=lab, zorder=3)
    a1.axvline(0, color="#767676", lw=0.6, ls="--", zorder=1)
    a1.set_xlim(-1.0, 1.0)
    a1.set_xlabel(r"Mean Spearman $\rho$ with CE (95% CI)")
    a1.set_title("(a) Rank agreement (higher is better)", loc="left", fontsize=7)
    a1.spines["left"].set_visible(False)
    a1.spines["right"].set_visible(True)
    a1.yaxis.tick_right()
    a1.tick_params(axis="y", which="both", left=False, right=True, labelright=False, length=2.4)
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=6.2)

    # Center gutter: shared metric labels
    for sp in ac.spines.values():
        sp.set_visible(False)
    ac.set_xlim(0.0, 1.0)
    ac.set_xticks([])
    ac.tick_params(axis="y", which="both", left=False, right=False, labelleft=False, labelright=False)
    for yi, idx in zip(y, order):
        ac.text(0.5, yi, display_label(idx), ha="center", va="center", fontsize=6.8, zorder=3)

    # Panel (b): Model-selection regret
    suites = [
        ("D2", "Confirmatory", "o", OKABE["blue"], -0.22),
        ("D3", "Preli\u0107-style", "^", OKABE["vermillion"], 0.0),
        ("D4", "Scaled-up", "s", OKABE["green"], 0.22),
    ]
    for (cond, lab, mk, col, dy) in suites:
        r = pd.read_csv(os.path.join(res, cond, "regret_summary.csv")).set_index("index").loc[order]
        a2.errorbar(r.mean_regret, y + dy, xerr=[r.mean_regret - r.ci_lo, r.ci_hi - r.mean_regret],
                    fmt=mk, ms=3.3, color=col, elinewidth=0.8, capsize=1.4, label=lab, zorder=3)
    a2.set_xlim(0.0, 0.76)
    a2.set_xlabel("Mean regret in CE (95% CI)")
    a2.set_title("(b) Model-selection regret (lower is better)", loc="left", fontsize=7)
    a2.tick_params(axis="y", which="both", left=True, right=False, labelleft=False, length=2.4)
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=6.2, columnspacing=1.0, handletextpad=0.35)

    a1.set_yticks(y)
    a1.set_ylim(len(order) - 0.5, -0.5)
    fig.subplots_adjust(left=0.03, right=0.985, top=0.92, bottom=0.22, wspace=0.0)
    fig.savefig(os.path.join(OUT, "fig2_rho_regret.pdf"))
    plt.close(fig)


def make_fig3(res, order):
    s = _rho(res, "D2")
    s = s[(s.subset == "algorithm") & (s.scenario != "ALL")]
    mat = s.pivot(index="index", columns="scenario", values="mean_rho").loc[order, D2_ORDER_SCEN]
    fig, ax = plt.subplots(figsize=(W, 78 * MM))
    im = ax.imshow(mat.to_numpy(), cmap="PuOr_r", vmin=-1, vmax=1, aspect="auto")
    for (r, c), v in np.ndenumerate(mat.to_numpy()):
        v_disp = 0.0 if abs(v) < 0.005 else v
        ax.text(c, r, f"{v_disp:.2f}", ha="center", va="center", fontsize=5.4,
                color="white" if abs(v) > 0.6 else "black")
    ax.set_xticks(range(len(D2_ORDER_SCEN)), [SCEN_LABELS[c] for c in D2_ORDER_SCEN],
                  rotation=40, ha="right", fontsize=6.3)
    ax.set_yticks(range(len(order)), [display_label(i) for i in order])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.015)
    cb.set_label(r"Mean Spearman $\rho$ with CE (higher is better)")
    cb.outline.set_linewidth(0.4)
    fig.tight_layout(pad=0.35)
    fig.savefig(os.path.join(OUT, "fig3_rho_scenarios_d2.pdf"))
    plt.close(fig)


def make_fig4(res):
    t = pd.read_csv(os.path.join(res, "D2", "truth_values.csv"))
    cs = [0.0, 0.5, 0.8, 0.95, 1.0]
    idx = ["avg_ve", "nve_ratio_of_sums", "nsr_ratio_of_sums", "coverage", "r2_adj"]
    fig, axes = plt.subplots(1, 5, figsize=(W, 46 * MM))
    for ax, i in zip(axes, idx):
        g = t[t["index"] == i].set_index("scenario").loc[[f"S10_c{c:.2f}" for c in cs]]
        x = np.arange(len(cs))
        ax.errorbar(x, g["mean"], yerr=[g["mean"] - g.ci_lo, g.ci_hi - g["mean"]], fmt="o-", ms=2.8,
                    color=OKABE["black"], elinewidth=0.8, capsize=1.4)
        ax.set_title(f"{display_label(i)}\n({'lower' if INDICES[i][1] < 0 else 'higher'} is better)", fontsize=6.6)
        ax.set_xticks(x, ["0", "0.5", "0.8", "0.95", "1"], fontsize=5.7)
        ax.set_xlim(-0.35, 4.35)
        ax.set_xlabel(r"Pattern correlation $c$", fontsize=6.3)
        if i == "coverage":
            ax.set_ylim(0.058, 0.075)
            ax.set_yticks([0.060, 0.065, 0.070, 0.075])
            ax.set_yticklabels(["0.060", "0.065", "0.070", "0.075"], fontsize=5.9)
        else:
            lo, hi = g.ci_lo.min(), g.ci_hi.max()
            pad = max(0.1 * (hi - lo), 0.1 * abs(hi))
            ax.set_ylim(lo - pad, hi + pad)
            ax.tick_params(axis="y", labelsize=5.9)
    axes[0].set_ylabel("Index value of the planted truth", fontsize=6.5)
    fig.tight_layout(pad=0.38, w_pad=0.95)
    fig.savefig(os.path.join(OUT, "fig4_s10_ladder_d2.pdf"))
    plt.close(fig)


def make_fig5(res_yeast, order):
    s = pd.read_csv(os.path.join(res_yeast, "summary.csv")).set_index("index").loc[order]
    y = np.arange(len(order))
    fig, (a1, ac, a2) = plt.subplots(
        1, 3, figsize=(W, 78 * MM), sharey=True,
        gridspec_kw={"width_ratios": [1.0, 0.27, 1.0], "wspace": 0.0},
    )

    # Alternating light-grey row bands across both panels and the center label gutter
    for yi in y:
        if yi % 2 == 0:
            for ax in (a1, ac, a2):
                ax.axhspan(yi - 0.5, yi + 0.5, facecolor="#F0F1F4", edgecolor="none", zorder=0)

    for col, lab, mk, c, filled, dy in [
        ("rho", "GO score", "o", OKABE["blue"], True, -0.17),
        ("rho_excess", "GO score minus random baseline", "s", OKABE["orange"], False, 0.17),
    ]:
        m = s[f"mean_{col}"]
        a1.errorbar(m, y + dy, xerr=[m - s[f"{col}_lo"], s[f"{col}_hi"] - m], fmt=mk, ms=3.3, color=c,
                    mfc=c if filled else "white", elinewidth=0.8, capsize=1.4, label=lab, zorder=3)
    a1.axvline(0, color="#767676", lw=0.6, ls="--", zorder=1)
    a1.set_xlim(-1, 1)
    a1.set_xlabel(r"Mean Spearman $\rho$ per data set (95% CI)")
    a1.set_title("(a) Agreement with GO enrichment", loc="left", fontsize=7)
    a1.spines["left"].set_visible(False)
    a1.spines["right"].set_visible(True)
    a1.yaxis.tick_right()
    a1.tick_params(axis="y", which="both", left=False, right=True, labelright=False, length=2.4)
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=6.0)

    # Center gutter: shared metric labels
    for sp in ac.spines.values():
        sp.set_visible(False)
    ac.set_xlim(0.0, 1.0)
    ac.set_xticks([])
    ac.tick_params(axis="y", which="both", left=False, right=False, labelleft=False, labelright=False)
    for yi, idx in zip(y, order):
        ac.text(0.5, yi, display_label(idx), ha="center", va="center", fontsize=6.8, zorder=3)

    for col, lab, mk, c, filled, dy in [
        ("sel_score", "Selected solution", "o", OKABE["blue"], True, -0.17),
        ("sel_base", "Its random baseline", "s", OKABE["vermillion"], False, 0.17),
    ]:
        m = s[f"mean_{col}"]
        a2.errorbar(m, y + dy, xerr=[m - s[f"{col}_lo"], s[f"{col}_hi"] - m], fmt=mk, ms=3.3, color=c,
                    mfc=c if filled else "white", elinewidth=0.8, capsize=1.4, label=lab, zorder=3)
    a2.axvline(s.mean_median_score.iat[0], color="#767676", lw=0.6, ls="--", label="Median candidate", zorder=1)
    a2.axvline(s.mean_best_score.iat[0], color="#767676", lw=0.75, ls=":", label="Best candidate", zorder=1)
    a2.set_xlim(-0.03, 1.05)
    a2.set_xlabel("Mean GO score (fraction enriched)")
    a2.set_title("(b) GO score of the selected solution", loc="left", fontsize=7)
    a2.tick_params(axis="y", which="both", left=True, right=False, labelleft=False, length=2.4)
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=6.0)

    a1.set_yticks(y)
    a1.set_ylim(len(order) - 0.5, -0.5)
    fig.subplots_adjust(left=0.03, right=0.985, top=0.92, bottom=0.26, wspace=0.0)
    fig.savefig(os.path.join(OUT, "fig5_yeast_go.pdf"))
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    res_syn = os.path.join(ROOT, "results", "xsyn")
    res_yeast = os.path.join(ROOT, "results", "xyeast")
    order = index_order(res_syn)
    make_fig1()
    make_fig2(res_syn, order)
    make_fig3(res_syn, order)
    make_fig4(res_syn)
    make_fig5(res_yeast, order)
    print("Generated figures:", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()

"""Figures 2 to 5 (Session 4) from results/xsyn. Vector PDF, 170 mm wide, fonts embedded (DECISIONS N6);
marker shapes and printed values keep them readable in greyscale; Okabe-Ito colours (colour-blind safe).

Usage: $PY -m experiments.xsyn.figures [--res results/xsyn] [--out paper/figures]
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.d1x.aggregate import INDICES  # noqa: E402
from experiments.e1.aggregate import ROOT  # noqa: E402

MM = 1 / 25.4
W = 170 * MM
OKABE = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
         "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 1.0, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
D2_ORDER_SCEN = ["S1", "S2", "S3", "S3b", "S4", "S5", "S6", "S7", "S8", "S9",
                 "S10_c0.00", "S10_c0.50", "S10_c0.80", "S10_c0.95", "S10_c1.00", "S11"]
SCEN_LABELS = {
    "S1": "Additive",
    "S2": "Scaling",
    "S3": "Shift+scale",
    "S3b": "Mixed-sign",
    "S4": "Size/noise mix",
    "S5": "Overlap",
    "S6": "Thin columns",
    "S7": "Clones",
    "S8": "Graded noise",
    "S9": "Tiling + small",
    "S10_c0.00": "Ladder $c=0$",
    "S10_c0.50": "Ladder $c=0.5$",
    "S10_c0.80": "Ladder $c=0.8$",
    "S10_c0.95": "Ladder $c=0.95$",
    "S10_c1.00": "Ladder $c=1$",
    "S11": "Nested",
}
DISPLAY_OVERRIDES = {
    "AvgVE^T": r"$\mathrm{AvgVE}^{\mathrm{T}}$",
    "NVE_cov": r"$\mathrm{NVE}_{\mathrm{cov}}$",
    "R2adj": r"$R^2_{\mathrm{adj}}$",
}


def display_label(key):
    raw = INDICES[key][0]
    return DISPLAY_OVERRIDES.get(raw, raw)


def _rho(res, cond):
    s = pd.read_csv(os.path.join(res, cond, "rho_summary.csv"))
    return s[s.external == "ce"]


def index_order(res):
    """Indices sorted by mean rho with CE on D2 algorithm outputs (best first)."""
    s = _rho(res, "D2")
    s = s[(s.subset == "algorithm") & (s.scenario == "ALL")]
    return list(s.sort_values("mean_rho", ascending=False)["index"])


def _save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".pdf"))
    fig.savefig(os.path.join(out, name + ".png"), dpi=200)
    plt.close(fig)


def fig2(res, out, order):
    s = _rho(res, "D2")
    s = s[s.scenario == "ALL"].set_index(["subset", "index"])
    fig, ax = plt.subplots(figsize=(W, 74 * MM))
    y = np.arange(len(order))
    for k, (sub, lab, mk, col, dy) in enumerate([("algorithm", "Algorithm outputs", "o", OKABE["blue"], -0.17),
                                                 ("corruption", "Truth and corruptions", "s", OKABE["orange"], 0.17)]):
        m = np.array([s.loc[(sub, i), "mean_rho"] for i in order])
        lo = np.array([s.loc[(sub, i), "ci_lo"] for i in order])
        hi = np.array([s.loc[(sub, i), "ci_hi"] for i in order])
        ax.errorbar(m, y + dy, xerr=[m - lo, hi - m], fmt=mk, ms=3.5, color=col, mfc=col if k == 0 else "white",
                    elinewidth=0.8, capsize=1.5, label=lab)
    ax.axvline(0, color="#767676", lw=0.6, ls="--")
    ax.set_yticks(y, [display_label(i) for i in order])
    ax.invert_yaxis()
    ax.set_xlim(-1, 1)
    ax.set_xlabel(r"Mean Spearman $\rho$ with CE per data set (95% seed-bootstrap CI)")
    ax.legend(loc="upper left")
    fig.tight_layout(pad=0.4)
    _save(fig, out, "fig2_rho_d2")


def fig3(res, out, order):
    s = _rho(res, "D2")
    s = s[(s.subset == "algorithm") & (s.scenario != "ALL")]
    mat = s.pivot(index="index", columns="scenario", values="mean_rho").loc[order, D2_ORDER_SCEN]
    fig, ax = plt.subplots(figsize=(W, 88 * MM))
    im = ax.imshow(mat.to_numpy(), cmap="PuOr_r", vmin=-1, vmax=1, aspect="auto")
    for (r, c), v in np.ndenumerate(mat.to_numpy()):
        v_disp = 0.0 if abs(v) < 0.005 else v
        ax.text(c, r, f"{v_disp:.2f}", ha="center", va="center", fontsize=5.5,
                color="white" if abs(v) > 0.6 else "black")
    ax.set_xticks(range(len(D2_ORDER_SCEN)), [SCEN_LABELS[c] for c in D2_ORDER_SCEN],
                  rotation=40, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(order)), [display_label(i) for i in order])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.015)
    cb.set_label(r"Mean Spearman $\rho$ with CE (higher is better)")
    cb.outline.set_linewidth(0.4)
    fig.tight_layout(pad=0.4)
    _save(fig, out, "fig3_rho_scenarios_d2")


def fig4(res, out):
    t = pd.read_csv(os.path.join(res, "D2", "truth_values.csv"))
    cs = [0.0, 0.5, 0.8, 0.95, 1.0]
    idx = ["avg_ve", "nve_ratio_of_sums", "nsr_ratio_of_sums", "coverage", "r2_adj"]
    fig, axes = plt.subplots(1, 5, figsize=(W, 52 * MM))
    for ax, i in zip(axes, idx):
        g = t[t["index"] == i].set_index("scenario").loc[[f"S10_c{c:.2f}" for c in cs]]
        x = np.arange(len(cs))  # levels shown as equally spaced categories
        ax.errorbar(x, g["mean"], yerr=[g["mean"] - g.ci_lo, g.ci_hi - g["mean"]], fmt="o-", ms=3,
                    color=OKABE["black"], elinewidth=0.8, capsize=1.5)
        ax.set_title(f"{display_label(i)}\n({'lower' if INDICES[i][1] < 0 else 'higher'} is better)", fontsize=6.8)
        ax.set_xticks(x, ["0", "0.5", "0.8", "0.95", "1"], fontsize=5.8)
        ax.set_xlim(-0.35, 4.35)
        ax.set_xlabel(r"Pattern correlation $c$", fontsize=6.5)
        if i == "coverage":
            ax.set_ylim(0.058, 0.075)
            ax.set_yticks([0.060, 0.065, 0.070, 0.075])
            ax.set_yticklabels(["0.060", "0.065", "0.070", "0.075"], fontsize=6.0)
        else:
            lo, hi = g.ci_lo.min(), g.ci_hi.max()
            pad = max(0.1 * (hi - lo), 0.1 * abs(hi))
            ax.set_ylim(lo - pad, hi + pad)
            ax.tick_params(axis="y", labelsize=6.0)
    axes[0].set_ylabel("Index value of the planted truth", fontsize=6.8)
    fig.tight_layout(pad=0.45, w_pad=1.0)
    _save(fig, out, "fig4_s10_ladder_d2")


def fig5(res, out, order):
    fig, ax = plt.subplots(figsize=(W, 74 * MM))
    y = np.arange(len(order))
    suites = [
        ("D2", "Confirmatory (300 \u00d7 40)", "o", OKABE["blue"], -0.22),
        ("D3", "Preli\u0107-style (100 \u00d7 100)", "^", OKABE["vermillion"], 0.0),
        ("D4", "Scaled-up (1000 \u00d7 100)", "s", OKABE["green"], 0.22),
    ]
    for (cond, lab, mk, col, dy) in suites:
        r = pd.read_csv(os.path.join(res, cond, "regret_summary.csv")).set_index("index").loc[order]
        ax.errorbar(r.mean_regret, y + dy, xerr=[r.mean_regret - r.ci_lo, r.ci_hi - r.mean_regret], fmt=mk,
                    ms=3.5, color=col, elinewidth=0.8, capsize=1.5, label=lab)
    ax.set_yticks(y, [display_label(i) for i in order])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("Mean regret in CE among algorithm outputs (95% seed-bootstrap CI)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6.5)
    fig.tight_layout(pad=0.4)
    _save(fig, out, "fig5_regret")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--res", default=os.path.join(ROOT, "results", "xsyn"))
    p.add_argument("--out", default=os.path.join(ROOT, "paper", "figures"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    order = index_order(a.res)
    fig2(a.res, a.out, order)
    fig3(a.res, a.out, order)
    fig4(a.res, a.out)
    fig5(a.res, a.out, order)
    print("wrote", sorted(f for f in os.listdir(a.out) if f.startswith("fig")))


if __name__ == "__main__":
    main()

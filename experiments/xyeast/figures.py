"""Figure 6 (Session 5) from results/xyeast, in the style of Figs 2 to 5 (experiments/xsyn/figures.py):
170 mm vector PDF, fonts embedded, Okabe-Ito colours plus marker shapes, readable in greyscale.
Index order as in Figs 2, 3 and 5 (mean rho with CE on D2 algorithm outputs).

Usage: $PY -m experiments.xyeast.figures [--res results/xyeast] [--out paper/figures]
"""
import argparse
import os

import numpy as np
import pandas as pd

from experiments.d1x.aggregate import INDICES
from experiments.e1.aggregate import ROOT
from experiments.xsyn.figures import MM, OKABE, W, _save, display_label, index_order, plt


def fig6(res, out, order):
    s = pd.read_csv(os.path.join(res, "summary.csv")).set_index("index").loc[order]
    y = np.arange(len(order))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 84 * MM), sharey=True)
    for col, lab, mk, c, filled, dy in [("rho", "GO score", "o", OKABE["blue"], True, -0.17),
                                        ("rho_excess", "GO score minus random baseline", "s", OKABE["orange"],
                                         False, 0.17)]:
        m = s[f"mean_{col}"]
        a1.errorbar(m, y + dy, xerr=[m - s[f"{col}_lo"], s[f"{col}_hi"] - m], fmt=mk, ms=3.5, color=c,
                    mfc=c if filled else "white", elinewidth=0.8, capsize=1.5, label=lab)
    a1.axvline(0, color="#767676", lw=0.6, ls="--")
    a1.set_xlim(-1, 1)
    a1.set_xlabel(r"Mean Spearman $\rho$ per data set (95% bootstrap CI)")
    a1.set_title("(a) Agreement with GO enrichment", loc="left", fontsize=7)
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=6)
    for col, lab, mk, c, filled, dy in [("sel_score", "Selected solution", "o", OKABE["blue"], True, -0.17),
                                        ("sel_base", "Its random baseline", "s", OKABE["vermillion"], False, 0.17)]:
        m = s[f"mean_{col}"]
        a2.errorbar(m, y + dy, xerr=[m - s[f"{col}_lo"], s[f"{col}_hi"] - m], fmt=mk, ms=3.5, color=c,
                    mfc=c if filled else "white", elinewidth=0.8, capsize=1.5, label=lab)
    a2.axvline(s.mean_median_score.iat[0], color="#767676", lw=0.6, ls="--", label="Median candidate")
    a2.axvline(s.mean_best_score.iat[0], color="#767676", lw=0.75, ls=":", label="Best candidate")
    a2.set_xlim(-0.03, 1.05)
    a2.set_xlabel("Mean GO score (fraction of biclusters enriched)")
    a2.set_title("(b) GO score of the selected solution", loc="left", fontsize=7)
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=6)
    a1.set_yticks(y, [display_label(i) for i in order])
    a1.invert_yaxis()
    fig.tight_layout(pad=0.4, w_pad=1.0)
    _save(fig, out, "fig6_yeast_go")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--res", default=os.path.join(ROOT, "results", "xyeast"))
    p.add_argument("--out", default=os.path.join(ROOT, "paper", "figures"))
    a = p.parse_args()
    fig6(a.res, a.out, index_order(os.path.join(ROOT, "results", "xsyn")))
    print("wrote fig6_yeast_go.pdf/.png")


if __name__ == "__main__":
    main()

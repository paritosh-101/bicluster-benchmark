"""A5 aggregation (PREREG 8 A5, reported, not tested; DECISIONS N19). Cheap, rerunnable.

Usage: PYTHONPATH=src $PY -m experiments.xyeast.aggregate --runs METRIC_RUN [...] [--out results/xyeast]
A5 candidates of a data set = its algorithm outputs with a defined GO score (at least one valid
bicluster). Per data set and index: Spearman rho between the oriented index (NaN ranked worst) and the
GO score; the GO score of the candidate the index ranks first (ties: mean). Summaries over the 17 data
sets with a 95% bootstrap CI that resamples data sets. Not pre-registered, labelled sensitivities: rho with
the excess score (GO score minus its random baseline), and rho within tertiles of mean area (N22).
"""
import argparse
import os

import numpy as np
import pandas as pd

from experiments.d1x.aggregate import DESCRIPTORS, INDICES, nan_counts, oriented
from experiments.e1.aggregate import ROOT, boot_ci, load, spearman
from experiments.xyeast.common import DATASETS


def records(runs):
    df = pd.concat([load(r) for r in runs], ignore_index=True)
    if df.duplicated(["set", "cand"]).any() or set(df.set) != set(DATASETS):
        raise ValueError("records must cover the 17 D5 data sets once")
    df["go_excess"] = df.go_score - df.go_base
    return df


def per_dataset(df):
    rows = []
    for ds, g in df[df.go_score.notna()].groupby("set"):
        score = g.go_score.to_numpy()
        for idx in INDICES:
            v = oriented(g, idx)
            x = np.where(np.isnan(v), np.inf, v)
            best = x == x.min()
            rows.append({"set": ds, "index": idx, "name": INDICES[idx][0], "n_cands": len(g),
                         "rho": spearman(v, score), "rho_excess": spearman(v, g.go_excess.to_numpy()),
                         "sel_score": score[best].mean(), "sel_base": g.go_base.to_numpy()[best].mean(),
                         "sel_n_tied": int(best.sum()), "best_score": score.max(),
                         "median_score": float(np.median(score)), "all_nan": bool(np.all(np.isinf(x)))})
    return pd.DataFrame(rows)


def size_binned(df, n_bins=3, min_n=5):
    """NOT PRE-REGISTERED (N22): per data set, mean of the within-bin rho over equal-count mean-area bins."""
    rows = []
    for ds, g in df[df.go_score.notna()].groupby("set"):
        b = pd.qcut(g.mean_area.rank(method="first"), n_bins, labels=False)
        bins = [h for _, h in g.groupby(b) if len(h) >= min_n]
        for idx in INDICES:
            r = [spearman(oriented(h, idx), h.go_score.to_numpy()) for h in bins]
            r = [v for v in r if not np.isnan(v)]
            rows.append({"set": ds, "index": idx, "name": INDICES[idx][0], "n_bins": len(r),
                         "rho_size": float(np.mean(r)) if r else float("nan")})
    return pd.DataFrame(rows)


def summary_size(b):
    rng, out = np.random.default_rng(0), []
    for idx, h in b.groupby("index", sort=False):
        m, lo, hi = boot_ci(h.rho_size, h.set, rng)
        out.append({"index": idx, "name": INDICES[idx][0], "mean_rho_size": m, "ci_lo": lo, "ci_hi": hi,
                    "n_sets": int(h.rho_size.notna().sum()), "n_rho_pos": int((h.rho_size > 0).sum())})
    return pd.DataFrame(out).sort_values("mean_rho_size", ascending=False)


def summary(pd_rows):
    rng, out = np.random.default_rng(0), []
    for idx, h in pd_rows.groupby("index", sort=False):
        r = {"index": idx, "name": INDICES[idx][0], "n_sets": len(h)}
        for col in ("rho", "rho_excess", "sel_score", "sel_base"):
            r[f"mean_{col}"], r[f"{col}_lo"], r[f"{col}_hi"] = boot_ci(h[col], h.set, rng)
        r["n_rho_pos"], r["n_rho_nan"] = int((h.rho > 0).sum()), int(h.rho.isna().sum())
        r["mean_best_score"], r["mean_median_score"] = h.best_score.mean(), h.median_score.mean()
        out.append(r)
    return pd.DataFrame(out).sort_values("mean_rho", ascending=False)


def overview(df):
    """Per data set: candidates, failed calls, candidates with a GO score, mean score vs baseline."""
    rows = []
    for ds, g in df.groupby("set"):
        ok = g[g.go_score.notna()]
        rows.append({"set": ds, "n_cands": len(g), "n_failed": int(g.error.notna().sum()),
                     "n_scored": len(ok), "mean_go_score": ok.go_score.mean(), "mean_go_base": ok.go_base.mean(),
                     "frac_score_gt_base": float((ok.go_score > ok.go_base).mean())})
    return pd.DataFrame(rows)


def failures(df):
    g = df.groupby("name")
    return pd.DataFrame({"calls": g.size(), "failed": g.error.apply(lambda e: int(e.notna().sum())),
                         "timeouts": g.error.apply(lambda e: int(e.fillna("").str.contains("imeout").sum())),
                         "no_valid": g.n_valid.apply(lambda n: int((n == 0).sum())),
                         "max_seconds": g.seconds.max()}).reset_index()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", default=os.path.join(ROOT, "results", "xyeast"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = records(a.runs)
    keep = ["set", "cand", "name", "seed", "K_requested", "error", "seconds", "K_returned", "n_valid",
            "go_score", "go_base", "go_n_sets", "go_excess"] + list(INDICES) + DESCRIPTORS
    df[keep].to_csv(os.path.join(a.out, "candidates.csv"), index=False)
    pdr = per_dataset(df)
    pdr.to_csv(os.path.join(a.out, "per_dataset.csv"), index=False)
    s = summary(pdr)
    s.to_csv(os.path.join(a.out, "summary.csv"), index=False)
    overview(df).to_csv(os.path.join(a.out, "overview.csv"), index=False)
    failures(df).to_csv(os.path.join(a.out, "failures.csv"), index=False)
    nan_counts(df).to_csv(os.path.join(a.out, "nan_counts.csv"), index=False)
    b = size_binned(df)
    b.to_csv(os.path.join(a.out, "per_dataset_size.csv"), index=False)
    sz = summary_size(b)
    sz.to_csv(os.path.join(a.out, "summary_size.csv"), index=False)
    print(sz.round(3).to_string(index=False))
    print(s[["name", "mean_rho", "rho_lo", "rho_hi", "n_rho_pos", "mean_sel_score", "mean_sel_base",
             "mean_rho_excess"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""S2.3 aggregation (exploratory, D1): E1 records + the S2.1 indices. Cheap, rerunnable.

Usage: $PY -m experiments.d1x.aggregate [--new RUN] [--out results/d1x]
Joins runs/e1a + runs/e1b_metrics records with runs/RUN (one to one on set, source, cand; fails
otherwise), orients every index so that better ranks first (NaN ranked worst, as in E1), and writes
per-set rho, summaries with seed-bootstrap CIs, model-selection regret and NaN counts.
"""
import argparse
import os

import numpy as np
import pandas as pd

from experiments.e1.aggregate import EXTERNAL, ROOT, SUBSETS, boot_ci, load, spearman, top1

# index -> (paper name, +1 if higher is better, -1 if lower is better); HANDOFF 6.2
INDICES = {
    "asr": ("AvgMSR", -1), "avg_smsr": ("AvgSMSR", -1), "avg_var": ("AvgVAR", -1),
    "avg_acv": ("AvgACV", 1), "avg_aspr": ("AvgASpR", 1), "avg_ve": ("AvgVE", -1),
    "avg_ve_t": ("AvgVE^T", -1), "nsr_ratio_of_sums": ("NSR", -1), "nve_ratio_of_sums": ("NVE", -1),
    "nve_cov_g0.5": ("NVE_cov", -1), "coverage": ("CR", 1), "r2_adj": ("R2adj", 1),
    "mean_area": ("mean area", 1), "random": ("random", 1),
}
DESCRIPTORS = ["ovl", "n_valid"]
KEY = ["set", "source", "cand"]


def joined(new_run):
    old = pd.concat([load("e1a"), load("e1b_metrics")], ignore_index=True)
    new = load(new_run)
    if old.duplicated(KEY).any() or new.duplicated(KEY).any():
        raise ValueError("duplicate (set, source, cand) keys")
    df = old.merge(new, on=KEY, how="outer", indicator=True, validate="one_to_one")
    if not (df["_merge"] == "both").all():
        raise ValueError(f"unmatched candidates: {df['_merge'].value_counts().to_dict()}")
    return df.drop(columns="_merge")


def oriented(g, idx):
    """Lower-is-better values for E1's spearman/top1 (which rank -x and treat NaN as worst)."""
    return -INDICES[idx][1] * g[idx].to_numpy(dtype=float)


def per_set(df):
    rows = []
    for sub, f in SUBSETS.items():
        for sid, g in f(df).groupby("set"):
            if len(g) < 2:
                continue
            ce = g.ce.to_numpy()
            for idx in INDICES:
                v = oriented(g, idx)
                r = {"subset": sub, "set": sid, "scenario": g.scenario.iat[0], "seed": g.seed.iat[0],
                     "index": idx, "top1": top1(v, ce)}
                r.update({f"rho_{e}": spearman(v, g[e].to_numpy()) for e in EXTERNAL})
                rows.append(r)
    return pd.DataFrame(rows)


def summary(ps, by_scenario):
    rng, rows = np.random.default_rng(0), []
    for (sub, idx), g in ps.groupby(["subset", "index"]):
        groups = [("ALL", g)] + (list(g.groupby("scenario")) if by_scenario else [])
        for scen, h in groups:
            for e in EXTERNAL:
                m, lo, hi = boot_ci(h[f"rho_{e}"], h.seed, rng)
                rows.append({"subset": sub, "index": idx, "name": INDICES[idx][0], "scenario": scen,
                             "external": e, "mean_rho": m, "ci_lo": lo, "ci_hi": hi, "n_sets": len(h),
                             "n_rho_nan": int(h[f"rho_{e}"].isna().sum())})
    return pd.DataFrame(rows)


def regret(df):
    """Per set, among algorithm outputs: best CE minus CE of the index's choice (ties: mean CE)."""
    rows = []
    for sid, g in df[df.source == "algorithm"].groupby("set"):
        ce = g.ce.to_numpy()
        for idx in INDICES:
            x = np.where(np.isnan(oriented(g, idx)), np.inf, oriented(g, idx))
            chosen = ce[x == x.min()].mean()
            rows.append({"set": sid, "scenario": g.scenario.iat[0], "seed": g.seed.iat[0], "index": idx,
                         "regret": ce.max() - chosen, "all_nan": bool(np.all(np.isinf(x)))})
    r = pd.DataFrame(rows)
    rng, out = np.random.default_rng(0), []
    for idx, h in r.groupby("index", sort=False):
        m, lo, hi = boot_ci(h.regret, h.seed, rng)
        out.append({"index": idx, "name": INDICES[idx][0], "mean_regret": m, "ci_lo": lo, "ci_hi": hi,
                    "frac_regret_le_0.05": float((h.regret <= 0.05).mean()), "n_sets": len(h),
                    "n_sets_all_nan": int(h.all_nan.sum())})
    return r, pd.DataFrame(out)


def nan_counts(df):
    rows = []
    for src, g in df.groupby("source"):
        for idx in list(INDICES) + DESCRIPTORS:
            rows.append({"source": src, "index": idx, "n": len(g), "n_nan": int(g[idx].isna().sum())})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--new", default="d1x_metrics")
    p.add_argument("--out", default=os.path.join(ROOT, "results", "d1x"))
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = joined(a.new)
    ps = per_set(df)
    ps.to_csv(os.path.join(a.out, "per_set_rho.csv"), index=False)
    s = summary(ps, by_scenario=True)
    s.to_csv(os.path.join(a.out, "rho_summary.csv"), index=False)
    ps.groupby(["subset", "index"]).top1.mean().unstack(0).to_csv(os.path.join(a.out, "top1.csv"))
    r, rs = regret(df)
    r.to_csv(os.path.join(a.out, "regret_per_set.csv"), index=False)
    rs.to_csv(os.path.join(a.out, "regret_summary.csv"), index=False)
    nan_counts(df).to_csv(os.path.join(a.out, "nan_counts.csv"), index=False)
    df.groupby("source")[DESCRIPTORS].describe().T.to_csv(os.path.join(a.out, "descriptors.csv"))
    head = s[(s.scenario == "ALL") & (s.external == "ce")].pivot(index="name", columns="subset", values="mean_rho")
    print(f"{len(df)} candidates, {df.set.nunique()} sets. Mean rho with CE:")
    print(head[["full", "algorithm", "corruption"]].sort_values("algorithm", ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()

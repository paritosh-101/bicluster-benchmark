"""E1 aggregation (PLAN.md Session 4). Cheap; reads finished unit files, rerunnable.

Usage: $PY -m experiments.e1.aggregate [--e1a RUN] [--e1b RUN] [--out results/e1]
Without a finished E1b run only the E1a-based outputs (early stop, corruption subset) are made.
Interpretation choices are logged in DECISIONS.md (I17).
"""
import argparse
import glob
import json
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INDICES = ["asr", "avg_ve", "avg_ve_t"] + \
    [f"{p}_{a}" for p in ("nve", "nve_t", "nsr") for a in ("ratio_of_sums", "mean_of_ratios", "size_weighted_mean")] + \
    ["nve_cov_g0.25", "nve_cov_g0.5", "nve_cov_g1.0", "nve_r2"]
EXTERNAL = ["ce", "prelic_f", "csi"]
NVE, AVG = "nve_ratio_of_sums", "avg_ve"
SUBSETS = {"full": lambda d: d, "corruption": lambda d: d[d.source != "algorithm"],
           "algorithm": lambda d: d[d.source == "algorithm"]}
N_BOOT, ALPHA = 2000, 0.01


def load(run):
    files = sorted(glob.glob(os.path.join(ROOT, "runs", run, "units", "*.json")))
    return pd.DataFrame([r for f in files for r in json.load(open(f))])


def spearman(index, ext):
    """rho between -index and ext; NaN index ranked worst. NaN if either side is constant."""
    x = np.where(np.isnan(index), -np.inf, -index)
    a, b = rankdata(x), rankdata(ext)
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def top1(index, ce):
    """1 if the index's best candidate has CE within 0.01 of the best CE; ties at the best are averaged."""
    x = np.where(np.isnan(index), np.inf, index)
    best = x == x.min()
    return float(np.mean(ce[best] >= ce.max() - 0.01))


def per_set(df):
    rows = []
    for sub, f in SUBSETS.items():
        for sid, g in f(df).groupby("set"):
            if len(g) < 2:
                continue
            ce = g.ce.to_numpy()
            for idx in INDICES:
                v = g[idx].to_numpy(dtype=float)
                r = {"subset": sub, "set": sid, "scenario": g.scenario.iat[0], "seed": g.seed.iat[0],
                     "index": idx, "top1": top1(v, ce)}
                r.update({f"rho_{e}": spearman(v, g[e].to_numpy()) for e in EXTERNAL})
                rows.append(r)
    return pd.DataFrame(rows)


def boot_ci(values, seeds, rng):
    """Mean and 95% CI, resampling seeds (each seed carries all its sets)."""
    v, s = np.asarray(values, float), np.asarray(seeds)
    ok = ~np.isnan(v)
    v, s = v[ok], s[ok]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    u, inv = np.unique(s, return_inverse=True)
    sums, counts = np.bincount(inv, weights=v), np.bincount(inv)
    idx = rng.integers(0, len(u), (N_BOOT, len(u)))
    means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return v.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def rho_table(ps):
    rng, rows = np.random.default_rng(0), []
    for (sub, idx), g in ps.groupby(["subset", "index"]):
        for scen, h in [("ALL", g)] + list(g.groupby("scenario")):
            for e in EXTERNAL:
                m, lo, hi = boot_ci(h[f"rho_{e}"], h.seed, rng)
                rows.append({"subset": sub, "index": idx, "scenario": scen, "external": e, "mean_rho": m,
                             "ci_lo": lo, "ci_hi": hi, "n_sets": len(h), "n_rho_nan": int(h[f"rho_{e}"].isna().sum())})
    return pd.DataFrame(rows)


def delta(ps, sub, a=NVE, b=AVG, col="rho_ce"):
    s = ps[ps.subset == sub]
    w = s.pivot(index="set", columns="index", values=col)
    meta = s.drop_duplicates("set").set_index("set")[["scenario", "seed"]]
    return meta.join((w[a] - w[b]).rename("delta")).reset_index()


def wil(d, alternative):
    d = d.dropna()
    return wilcoxon(d, alternative=alternative).pvalue if len(d) and np.any(d != 0) else np.nan


def gate(ps):
    full, alg = delta(ps, "full"), delta(ps, "algorithm")
    p1 = wil(full.delta, "greater")
    sc = full.groupby("scenario").delta.mean()
    p3 = wil(alg.delta, "two-sided")
    t = ps[ps.subset == "full"].groupby("index").top1.mean()
    rows = [
        ("G1", f"one-sided Wilcoxon p = {p1:.3g}, n = {full.delta.notna().sum()}, n_nan = {full.delta.isna().sum()}",
         bool(p1 < ALPHA)),
        ("G2", f"mean delta > 0 in {int((sc > 0).sum())} of {len(sc)} scenarios", bool((sc > 0).sum() >= len(sc) / 2)),
        ("G3", f"algorithm subset: two-sided p = {p3:.3g}, median delta = {alg.delta.median():.3g}",
         bool(not p3 < 0.05 or alg.delta.median() >= 0)),
        ("G4", f"top-1 hit NVE = {t[NVE]:.3f}, AvgVE = {t[AVG]:.3f}", bool(t[NVE] >= t[AVG])),
    ]
    g = pd.DataFrame(rows, columns=["criterion", "statistic", "pass"])
    return pd.concat([g, pd.DataFrame([("GATE", "all of G1-G4", bool(g["pass"].all()))], columns=g.columns)])


def early_stop(ps):
    d = delta(ps, "corruption").delta
    p = wil(d, "less")
    return pd.DataFrame([{"mean_delta": d.mean(), "median_delta": d.median(), "n": int(d.notna().sum()),
                          "p_less": p, "early_stop": bool(p < ALPHA)}])


def cov_decision(df, ps):
    rows, s9 = [], df[(df.scenario == "S9")]
    for c in ("nve_cov_g0.5", "nve_r2"):
        d = delta(ps, "full", a=c, b=NVE)
        p = wil(d.delta, "greater")
        wins = []
        for _, g in s9.groupby("set"):
            t = g[g.source == "truth"][c].iat[0]
            rivals = g[(g.cand == "expand_0.5") | (g.name == "cherry_pick")][c].to_numpy(float)
            wins.append(bool(not np.isnan(t) and np.all(np.where(np.isnan(rivals), np.inf, rivals) > t)))
        frac = float(np.mean(wins)) if wins else np.nan
        rows.append({"candidate": c, "mean_rho_ce": ps[(ps.subset == "full") & (ps["index"] == c)].rho_ce.mean(),
                     "p_vs_nve": p, "s9_truth_wins_frac": frac, "keep": bool(p < ALPHA and frac >= 0.8)})
    out = pd.DataFrame(rows)
    kept = out[out.keep]
    out["decision"] = "drop NVE_cov; report coverage separately" if kept.empty else \
        f"keep {kept.sort_values('mean_rho_ce').candidate.iat[-1]}"
    return out


def nan_counts(df):
    g = df.assign(algo=np.where(df.source == "algorithm", df.name, df.source)).groupby("algo")
    out = g[INDICES].agg(lambda s: int(s.isna().sum()))
    out.insert(0, "n_candidates", g.size())
    out.insert(1, "n_invalid_biclusters", g.n_invalid.sum())
    if "error" in df:
        out.insert(2, "n_errors", g.error.agg(lambda s: int(s.notna().sum())))
    return out.reset_index()


def old_vs_new(df):
    old = pd.read_csv(os.path.join(ROOT, "..", "output", "synthetic_benchmarks", "results_table.csv"))
    old["scenario"] = old.Dataset.str.split("_").str[0]
    kstar = df[df.source == "truth"].groupby("scenario").K_returned.first()
    alg = df[(df.source == "algorithm") & (df.K_requested == df.scenario.map(kstar))]
    rows = []
    for scen, g in alg.groupby("scenario"):
        m = g.groupby("name")[INDICES + ["ce"]].mean()
        o = old[old.scenario == scen]
        for idx, oc in (("asr", "ASR"), ("avg_ve", "Avg_VE"), ("nve_ratio_of_sums", "NVE"), ("nve_cov_g0.5", "NVE_cov")):
            rows.append({"scenario": scen, "index": idx,
                         "old_winner": o.loc[o[oc].idxmin(), "Algorithm"] if len(o) else "",
                         "new_winner": m[idx].idxmin() if m[idx].notna().any() else "all NaN",
                         "new_ce_best": m.ce.idxmax()})
    return pd.DataFrame(rows)


def figures(df, ps, out):
    subs = [s for s in ("full", "corruption", "algorithm") if s in set(ps.subset)]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, sub in enumerate(subs):
        d = delta(ps, sub)
        scen = sorted(d.scenario.unique())
        st = [boot_ci(d[d.scenario == s].delta, d[d.scenario == s].seed, rng) for s in scen]
        x = np.arange(len(scen)) + (i - 1) * 0.25
        m = np.array([s[0] for s in st])
        ax.errorbar(x, m, yerr=[m - [s[1] for s in st], [s[2] for s in st] - m], fmt="o", label=sub, capsize=2)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(range(len(scen)), scen, rotation=60)
    ax.set_ylabel("mean delta rho (NVE - AvgVE) with CE")
    ax.legend()
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"delta_rho_by_scenario.{ext}"))
    plt.close(fig)
    t = df[(df.source == "truth") & df.scenario.str.startswith("S10_c")].copy()
    t["c"] = t.scenario.str[5:].astype(float)
    s = t.groupby("c")[[NVE, AVG]].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for col, lab in ((NVE, "NVE"), (AVG, "AvgVE")):
        ax.errorbar(s.index, s[(col, "mean")], yerr=s[(col, "std")], marker="o", capsize=3, label=lab)
    ax.set_xlabel("pattern similarity c")
    ax.set_ylabel("index of the planted truth")
    ax.legend()
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"s10_ladder.{ext}"))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--e1a", default="e1a")
    p.add_argument("--e1b", default="e1b_metrics")
    p.add_argument("--out", default=os.path.join("results", "e1"))
    a = p.parse_args()
    out = os.path.join(ROOT, a.out)
    os.makedirs(out, exist_ok=True)
    df = load(a.e1a)
    has_b = bool(glob.glob(os.path.join(ROOT, "runs", a.e1b, "units", "*.json")))
    if has_b:
        df = pd.concat([df, load(a.e1b)], ignore_index=True)
    ps = per_set(df)
    if not has_b:
        ps = ps[ps.subset == "corruption"]
    ps.to_csv(os.path.join(out, "per_set_rho.csv"), index=False)
    rho_table(ps).to_csv(os.path.join(out, "rho_summary.csv"), index=False)
    ps.groupby(["subset", "index"]).top1.mean().unstack(0).to_csv(os.path.join(out, "top1.csv"))
    es = early_stop(ps)
    es.to_csv(os.path.join(out, "early_stop.csv"), index=False)
    nan_counts(df).to_csv(os.path.join(out, "nan_counts.csv"), index=False)
    print(f"{len(df)} candidates in {df.set.nunique()} sets; E1b present: {has_b}")
    print("early stop (E1a):", es.to_dict("records")[0])
    if has_b:
        g = gate(ps)
        g.to_csv(os.path.join(out, "gate.csv"), index=False)
        cd = cov_decision(df, ps)
        cd.to_csv(os.path.join(out, "nve_cov_decision.csv"), index=False)
        old_vs_new(df).to_csv(os.path.join(out, "old_vs_new.csv"), index=False)
        figures(df, ps, out)
        print(g.to_string(index=False))
        print(cd.to_string(index=False))


if __name__ == "__main__":
    main()

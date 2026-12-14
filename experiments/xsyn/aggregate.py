"""Confirmatory aggregation (Session 4): A1 to A4 on D2, D3, D4 and the PREREG 7 tests on D2. Cheap, rerunnable.

Usage: $PY -m experiments.xsyn.aggregate [--out results/xsyn]
Reads runs/xs_<cond>_metrics, reuses the d1x functions (orientation, NaN worst, per-set rho, seed
bootstrap, regret, NaN counts) unchanged, and writes results/xsyn/<cond>/*.csv plus
results/xsyn/hypotheses.csv (H1 to H5, family F with Holm, A4; for CE, Prelic F and CSI).
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.d1x.aggregate import DESCRIPTORS, INDICES, KEY, nan_counts, per_set, regret, summary
from experiments.e1.aggregate import EXTERNAL, ROOT, boot_ci, load
from experiments.e1.common import set_id
from experiments.xsyn import common as X

ALPHA = 0.01
# PREREG 7: (test, family, a, b or None for one-sample, alternative of rho(a) - rho(b))
TESTS = [("H1", "H", "avg_ve", "nve_ratio_of_sums", "greater"),
         ("H2", "H", "avg_ve", "nsr_ratio_of_sums", "greater"),
         ("H3", "H", "asr", None, "less"),
         ("H4", "H", "nve_cov_g0.5", "nve_ratio_of_sums", "less"),
         ("H5", "H", "r2_adj", "avg_ve", "two-sided")] + \
    [(f"F_{i}", "F", i, "avg_ve", "two-sided") for i in
     ("avg_smsr", "avg_var", "avg_acv", "avg_aspr", "avg_ve_t", "coverage", "mean_area", "random")] + \
    [(f"A4_{i}", "A4", i, "avg_acv", "two-sided") for i in  # PREREG 8 A4: no decision rule
     ("nsr_ratio_of_sums", "nve_ratio_of_sums", "nve_cov_g0.5", "coverage", "r2_adj")]


def load_cond(cond):
    df = load(f"xs_{cond.lower()}_metrics")
    want = {set_id(sc, s) for sc, s in X.sets(cond)}
    if set(df.set) != want or df.duplicated(KEY).any():
        raise ValueError(f"{cond}: records do not cover the PREREG sets one to one")
    return df


def holm(p):
    """Holm-adjusted p-values (step-down, monotone, capped at 1)."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1.0)
    return out


def paired(ps, a, b, alternative, ext="ce", sub="algorithm"):
    """Wilcoxon on per-set rho(a) - rho(b) (or rho(a) if b is None); sets with a NaN rho dropped."""
    s = ps[ps.subset == sub]
    w = s.pivot(index="set", columns="index", values=f"rho_{ext}")
    seed = s.drop_duplicates("set").set_index("set").seed.reindex(w.index)
    d = w[a] - (w[b] if b else 0.0)
    ok = d.notna()
    d, seed = d[ok].to_numpy(), seed[ok].to_numpy()
    p = wilcoxon(d, alternative=alternative).pvalue if np.any(d != 0) else np.nan
    m, lo, hi = boot_ci(d, seed, np.random.default_rng(0))
    return {"n_sets": int(ok.sum()), "n_dropped": int((~ok).sum()), "mean_diff": m, "ci_lo": lo, "ci_hi": hi,
            "median_diff": float(np.median(d)), "p": float(p)}


def hypotheses(ps):
    rows = []
    for ext in EXTERNAL:
        for test, fam, a, b, alt in TESTS:
            rows.append({"external": ext, "test": test, "family": fam, "a": INDICES[a][0],
                         "b": INDICES[b][0] if b else "0", "alternative": alt, **paired(ps, a, b, alt, ext)})
    h = pd.DataFrame(rows)
    h["p_holm"] = np.nan
    for ext in EXTERNAL:
        f = (h.external == ext) & (h.family == "F")
        h.loc[f, "p_holm"] = holm(h.loc[f, "p"])
    p_dec = h.p_holm.where(h.family == "F", h.p)
    h["reject"] = np.where(h.family == "A4", None, p_dec < ALPHA)  # decisions only for CE (PREREG 7)
    h.loc[h.external != "ce", "reject"] = None
    return h


def failures(df):
    a = df[df.source == "algorithm"]
    err = a.error.fillna("")
    return pd.DataFrame({"n_calls": a.groupby("name").size(),
                         "n_error": (err != "").groupby(a.name).sum(),
                         "n_timeout": err.str.startswith("timeout").groupby(a.name).sum(),
                         "seconds_sum": a.groupby("name").seconds.sum(),
                         "seconds_max": a.groupby("name").seconds.max()}).reset_index()


def truth_values(df):
    """A3: index values of the planted truth per scenario (mean over seeds, seed-bootstrap CI)."""
    rng, rows = np.random.default_rng(0), []
    for scen, g in df[df.source == "truth"].groupby("scenario"):
        for idx in list(INDICES) + DESCRIPTORS:
            m, lo, hi = boot_ci(g[idx], g.seed, rng)
            rows.append({"scenario": scen, "index": idx, "mean": m, "ci_lo": lo, "ci_hi": hi,
                         "n": len(g), "n_nan": int(g[idx].isna().sum())})
    return pd.DataFrame(rows)


def failed_split(ps, df):
    """Unplanned sensitivity (DECISIONS N16): mean rho with CE on algorithm outputs, sets with and
    without failed algorithm calls (failed calls are NaN, ranked worst, and have CE 0)."""
    failed = set(df[df.source == "algorithm"].dropna(subset=["error"]).set)
    a = ps[ps.subset == "algorithm"].assign(has_failed=lambda d: d.set.isin(failed))
    return a.groupby(["index", "has_failed"]).agg(mean_rho_ce=("rho_ce", "mean"), n_sets=("set", "nunique")) \
        .reset_index()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(ROOT, "results", "xsyn"))
    a = p.parse_args()
    for cond in X.CONDITIONS:
        out = os.path.join(a.out, cond)
        os.makedirs(out, exist_ok=True)
        df = load_cond(cond)
        ps = per_set(df)
        ps.to_csv(os.path.join(out, "per_set_rho.csv"), index=False)
        s = summary(ps, by_scenario=True)
        s.to_csv(os.path.join(out, "rho_summary.csv"), index=False)
        ps.groupby(["subset", "index"]).top1.mean().unstack(0).to_csv(os.path.join(out, "top1.csv"))
        r, rs = regret(df)
        r.to_csv(os.path.join(out, "regret_per_set.csv"), index=False)
        rs.to_csv(os.path.join(out, "regret_summary.csv"), index=False)
        nan_counts(df).to_csv(os.path.join(out, "nan_counts.csv"), index=False)
        failures(df).to_csv(os.path.join(out, "failures.csv"), index=False)
        failed_split(ps, df).to_csv(os.path.join(out, "rho_failed_split.csv"), index=False)
        truth_values(df).to_csv(os.path.join(out, "truth_values.csv"), index=False)
        df.groupby("source")[DESCRIPTORS].describe().T.to_csv(os.path.join(out, "descriptors.csv"))
        head = s[(s.scenario == "ALL") & (s.external == "ce")].pivot(index="name", columns="subset",
                                                                     values="mean_rho")
        print(f"{cond}: {len(df)} candidates, {df.set.nunique()} sets. Mean rho with CE (algorithm / corruption):")
        print(head[["algorithm", "corruption"]].sort_values("algorithm", ascending=False).round(3)
              .T.to_string())
        if cond == "D2":
            h = hypotheses(ps)
            h.to_csv(os.path.join(a.out, "hypotheses.csv"), index=False)
            print(h[h.external == "ce"][["test", "a", "b", "n_sets", "mean_diff", "ci_lo", "ci_hi", "p", "p_holm",
                                         "reject"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

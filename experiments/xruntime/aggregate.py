"""A6 aggregation: runs/<run>/units/*.json -> results/xruntime/runtime.csv (one row per unit and
index) and summary.csv (median, min, max seconds over repeats per shape, K and index).

Usage: PYTHONPATH=src $PY -m experiments.xruntime.aggregate --run RUN_ID
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from experiments.e1.common import ROOT
from experiments.xruntime.runtime import units
from bench.io import read_json


def long_table(recs):
    return pd.DataFrame([{"unit": r["unit"], "n_rows": r["n_rows"], "n_cols": r["n_cols"], "K": r["K"],
                          "rep": r["rep"], "index": i, "seconds": s}
                         for r in recs for i, s in r["seconds"].items()])


def summary(df):
    rows = []
    for (n, m, k, i), g in df.groupby(["n_rows", "n_cols", "K", "index"], sort=False):
        s = g["seconds"].to_numpy()
        rows.append({"n_rows": n, "n_cols": m, "K": k, "index": i, "n": len(s),
                     "median_s": float(np.median(s)), "min_s": float(s.min()), "max_s": float(s.max())})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    a = p.parse_args()
    recs = [read_json(f) for f in sorted(glob.glob(os.path.join(ROOT, "runs", a.run, "units", "*.json")))]
    assert sorted(r["unit"] for r in recs) == sorted(u[0] for u in units()), "run does not cover all 50 units"
    out = os.path.join(ROOT, "results", "xruntime")
    os.makedirs(out, exist_ok=True)
    df = long_table(recs)
    df.to_csv(os.path.join(out, "runtime.csv"), index=False)
    s = pd.DataFrame(summary(df))
    s.to_csv(os.path.join(out, "summary.csv"), index=False)
    wide = s.pivot_table(index="index", columns=["n_rows", "K"], values="median_s", sort=False)
    print(wide.round(4).to_string())


if __name__ == "__main__":
    main()

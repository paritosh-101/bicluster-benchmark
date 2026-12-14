"""S1.4 check: the E1 reproduction in ROOT matches revision_v2.

Usage: $PY -m experiments.e1.check_repro
1. Regenerated truth + corruption solutions (runs/e1a/solutions) equal the stored ones.
2. results/e1/rho_summary.csv equals revision_v2's (largest absolute difference printed).
3. Headline mean rho with CE (HANDOFF S1.4) matches to 3 decimals. Exit code 1 if any check fails.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OLD = os.path.join(ROOT, "..", "revision_v2")
HEADLINE = {("full", "avg_ve"): 0.627, ("algorithm", "avg_ve"): 0.704,
            ("full", "nve_ratio_of_sums"): 0.498, ("algorithm", "nve_ratio_of_sums"): 0.205}


def check_solutions():
    new = sorted(glob.glob(os.path.join(ROOT, "runs", "e1a", "solutions", "*.json")))
    differ = [os.path.basename(p) for p in new
              if json.load(open(p)) != json.load(open(os.path.join(OLD, "runs", "e1a", "solutions",
                                                                     os.path.basename(p))))]
    print(f"e1a solutions: {len(new)} sets, {len(differ)} differ {differ[:3]}")
    return len(new) == 320 and not differ


def check_summary():
    key = ["subset", "index", "scenario", "external"]
    new = pd.read_csv(os.path.join(ROOT, "results", "e1", "rho_summary.csv")).set_index(key).sort_index()
    old = pd.read_csv(os.path.join(OLD, "results", "e1", "rho_summary.csv")).set_index(key).sort_index()
    same_rows = new.index.equals(old.index)
    diff = np.nanmax(np.abs(new.to_numpy(float) - old.to_numpy(float))) if same_rows else float("nan")
    nan_same = same_rows and (new.isna().to_numpy() == old.isna().to_numpy()).all()
    print(f"rho_summary: {len(new)} rows (old {len(old)}), same rows {same_rows}, same NaNs {nan_same}, "
          f"max |diff| {diff:.2e}")
    ok = same_rows and nan_same and diff < 1e-9
    for (subset, index), want in HEADLINE.items():
        got = new.loc[(subset, index, "ALL", "ce"), "mean_rho"]
        print(f"  {subset:9s} {index:18s} {got:.6f} (want {want:.3f}) {'OK' if round(got, 3) == want else 'FAIL'}")
        ok &= round(got, 3) == want
    return ok


if __name__ == "__main__":
    ok = check_solutions() & check_summary()
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)

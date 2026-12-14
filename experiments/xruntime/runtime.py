"""A6 runtime (PREREG 8 A6, DECISIONS N24): wall-clock seconds per index on random matrices with
random 50 x 10 biclusters, K in {5, 10, 20, 50, 100}, shapes 1000 x 100 and 5000 x 200, 5 repeats.

Usage: tools/launch.py RUN_ID -m experiments.xruntime.runtime [--units UID ...]
One unit per (shape, K, repeat): runs/RUN_ID/units/<uid>.json. Runs serially (one worker), so
units do not compete for cores; the launcher sets the thread env vars to 1.
"""
import argparse
import os
import time
import zlib

import numpy as np

from experiments.e1.common import ROOT
from bench import metrics as M
from bench.io import atomic_write_json, update_status

SHAPES = [(1000, 100), (5000, 200)]
KS = [5, 10, 20, 50, 100]
REPEATS = 5
B_ROWS, B_COLS = 50, 10

# paper name -> function(data, solution, key)
INDICES = {
    "AvgMSR": lambda d, s, k: M.asr(d, s),
    "AvgSMSR": lambda d, s, k: M.avg_smsr(d, s),
    "AvgVAR": lambda d, s, k: M.avg_var(d, s),
    "AvgACV": lambda d, s, k: M.avg_acv(d, s),
    "AvgASpR": lambda d, s, k: M.avg_aspr(d, s),
    "AvgVE": lambda d, s, k: M.avg_ve(d, s),
    "AvgVE^T": lambda d, s, k: M.avg_ve_t(d, s),
    "NSR": lambda d, s, k: M.nsr(d, s),
    "NVE": lambda d, s, k: M.nve(d, s),
    "NVE_cov": lambda d, s, k: M.nve_cov(d, s),
    "CR": lambda d, s, k: M.coverage(d, s),
    "R2adj": lambda d, s, k: M.r2_adj(d, s),
    "OVL": lambda d, s, k: M.ovl(d, s),
    "mean area": lambda d, s, k: M.mean_area(d, s),
    "random": lambda d, s, k: M.random_index(k),
}


def units():
    return [(f"{n}x{m}__K{k}__r{r}", (n, m), k, r) for n, m in SHAPES for k in KS for r in range(REPEATS)]


def instance(uid, shape, k):
    rng = np.random.default_rng(zlib.crc32(uid.encode()))
    data = rng.standard_normal(shape)
    sol = [(sorted(rng.choice(shape[0], B_ROWS, replace=False).tolist()),
            sorted(rng.choice(shape[1], B_COLS, replace=False).tolist())) for _ in range(k)]
    return data, sol


def _warm_up():
    data, sol = instance("warmup", (60, 20), 3)
    for f in INDICES.values():
        f(data, [(r[:5], c[:5]) for r, c in sol], "warmup")


def time_unit(uid, shape, k, rep):
    data, sol = instance(uid, shape, k)
    secs, vals = {}, {}
    for name, f in INDICES.items():
        t0 = time.perf_counter()
        vals[name] = f(data, sol, uid)
        secs[name] = time.perf_counter() - t0
    n_super = M.nve(data, sol, return_info=True)[1]["n_super_evals"]
    return {"unit": uid, "n_rows": shape[0], "n_cols": shape[1], "K": k, "rep": rep,
            "seconds": secs, "value": vals, "n_super_evals": n_super}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--units", nargs="*")
    a = p.parse_args()
    run_dir = os.path.join(ROOT, "runs", os.environ["NVE2_RUN_ID"])
    todo = [u for u in units() if not a.units or u[0] in a.units]
    assert todo, "no unit selected"
    atomic_write_json(os.path.join(run_dir, "manifest.json"), [u[0] for u in todo])
    path = lambda uid: os.path.join(run_dir, "units", uid + ".json")  # noqa: E731
    n_done = sum(os.path.exists(path(u[0])) for u in todo)
    update_status(run_dir, units_total=len(todo), units_done=n_done)
    _warm_up()
    for uid, shape, k, rep in todo:
        if os.path.exists(path(uid)):
            continue
        rec = time_unit(uid, shape, k, rep)
        atomic_write_json(path(uid), rec)
        n_done += 1
        update_status(run_dir, units_done=n_done)
        print(f"{uid} total {sum(rec['seconds'].values()):.2f} s", flush=True)


if __name__ == "__main__":
    main()

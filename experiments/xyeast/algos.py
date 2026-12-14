"""D5 algorithm runs, solutions only. One unit per (data set, algorithm config, seed).

Usage: tools/launch.py RUN_ID -m experiments.xyeast.algos [--datasets ...] [--algos NAME ...] [--workers N]
Unit files: runs/RUN_ID/units/<dataset>__<algo>__<i>__s<seed>.json (run() result + config + seed + data_sum).
"""
import argparse
import multiprocessing as mp
import os

from experiments.xyeast import common as Y
from experiments.e1.common import ROOT
from bench.io import atomic_write_json, update_status


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="*")
    p.add_argument("--algos", nargs="*")  # algos only: restrict to these methods
    p.add_argument("--algo-runs", nargs="*")  # metrics only
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args(argv)
    for d in a.datasets or []:
        assert d in Y.DATASETS, f"{d} is not a D5 data set"
    return a


def main():
    a = parse()
    run_dir = os.path.join(ROOT, "runs", os.environ["NVE2_RUN_ID"])
    units = [u for ds in (a.datasets or Y.DATASETS) for u in Y.algo_units(ds) if not a.algos or u[1] in a.algos]
    atomic_write_json(os.path.join(run_dir, "manifest.json"), [u[0] for u in units])
    tasks = [(*u, os.path.join(run_dir, "units", u[0] + ".json")) for u in units]
    n_done = sum(os.path.exists(t[4]) for t in tasks)
    update_status(run_dir, units_total=len(tasks), units_done=n_done)
    todo = [t for t in tasks if not os.path.exists(t[4])]
    with mp.Pool(a.workers) as pool:
        for uid, k_ret, sec, err in pool.imap_unordered(Y.run_unit, todo, chunksize=1):
            n_done += 1
            update_status(run_dir, units_done=n_done)
            print(f"{uid} K_ret={k_ret} {sec:.1f}s err={err}", flush=True)


if __name__ == "__main__":
    main()

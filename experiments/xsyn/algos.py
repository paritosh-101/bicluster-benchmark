"""Confirmatory algorithm runs, solutions only. One unit per (set, algorithm config).

Usage: tools/launch.py RUN_ID -m experiments.xsyn.algos --cond {D2|D3|D4} [--scenarios ...] [--seeds ...]
           [--algos NAME ...] [--workers N]
Unit files: runs/RUN_ID/units/<set>__<algo>__<i>.json (run() result + config + data_sum).
"""
import argparse
import multiprocessing as mp
import os

from experiments.xsyn import common as X
from experiments.e1.common import ROOT, set_id
from bench.io import atomic_write_json, update_status


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--cond", required=True, choices=sorted(X.CONDITIONS))
    p.add_argument("--scenarios", nargs="*")
    p.add_argument("--seeds", nargs="*", type=int)
    p.add_argument("--algos", nargs="*")  # algos only: restrict to these methods
    p.add_argument("--algo-runs", nargs="*")  # metrics only
    p.add_argument("--workers", type=int, default=1)
    return p.parse_args(argv)


def main():
    a = parse()
    run_dir = os.path.join(ROOT, "runs", os.environ["NVE2_RUN_ID"])
    units = []
    for sc, s in X.sets(a.cond, a.scenarios, a.seeds):
        sid = set_id(sc, s)
        units += [u for u in X.algo_units(sid, X.k_star(sid)) if not a.algos or u[1] in a.algos]
    atomic_write_json(os.path.join(run_dir, "manifest.json"), [u for u, _, _ in units])
    tasks = [(u, n, c, os.path.join(run_dir, "units", u + ".json")) for u, n, c in units]
    n_done = sum(os.path.exists(t[3]) for t in tasks)
    update_status(run_dir, units_total=len(tasks), units_done=n_done)
    todo = [t for t in tasks if not os.path.exists(t[3])]
    with mp.Pool(a.workers) as pool:
        for uid, k_ret, sec, err in pool.imap_unordered(X.run_unit, todo, chunksize=1):
            n_done += 1
            update_status(run_dir, units_done=n_done)
            print(f"{uid} K_ret={k_ret} {sec:.1f}s err={err}", flush=True)


if __name__ == "__main__":
    main()

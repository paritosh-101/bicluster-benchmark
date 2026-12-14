"""E1b-A: algorithm runs, solutions only. One unit per (set, algorithm config).

Usage: tools/launch.py RUN_ID [--wsl] -m experiments.e1.e1b_algos {python|wsl}
           [--scenarios ...] [--seeds ...] [--workers N]
Unit files: runs/RUN_ID/units/<set>__<algo>__<i>.json (run() result + config + data_sum).
"""
import multiprocessing as mp
import os
import sys

from experiments.e1 import common as C
from experiments.e1.e1a import parse
from bench.io import atomic_write_json, update_status
from bench.synthetic import SCENARIOS


def main():
    side, a = sys.argv[1], parse(sys.argv[2:])
    run_dir = os.path.join(C.ROOT, "runs", os.environ["NVE2_RUN_ID"])
    units = []
    for sc, s in C.sets(a.scenarios, a.seeds):
        k_star = len(SCENARIOS[sc](s)[1])
        units += C.algo_units(C.set_id(sc, s), k_star, side)
    atomic_write_json(os.path.join(run_dir, "manifest.json"), [u for u, _, _ in units])
    tasks = [(u, n, c, os.path.join(run_dir, "units", u + ".json")) for u, n, c in units]
    n_done = sum(os.path.exists(t[3]) for t in tasks)
    update_status(run_dir, units_total=len(tasks), units_done=n_done)
    todo = [t for t in tasks if not os.path.exists(t[3])]
    with mp.Pool(a.workers) as pool:
        for uid, k_ret, sec, err in pool.imap_unordered(C.run_algo_unit, todo, chunksize=1):
            n_done += 1
            update_status(run_dir, units_done=n_done)
            print(f"{uid} K_ret={k_ret} {sec:.1f}s err={err}", flush=True)


if __name__ == "__main__":
    main()

"""Confirmatory metric runs: all indices and external scores for every candidate. One unit per set.

Usage: tools/launch.py RUN_ID -m experiments.xsyn.metrics --cond {D2|D3|D4} --algo-runs RUN_A [RUN_B ...]
           [--scenarios ...] [--seeds ...] [--workers N]
Every expected algorithm unit must exist in one of the algo runs, otherwise the run fails before
computing anything. Unit files: runs/RUN_ID/solutions/<set>.json (truth + corruption solutions),
runs/RUN_ID/units/<set>.json (metric records; written last, so it marks the unit done).
"""
import multiprocessing as mp
import os

from experiments.xsyn import common as X
from experiments.xsyn.algos import parse
from experiments.e1.common import ROOT, set_id
from bench.io import atomic_write_json, update_status


def set_task(task):
    sid, unit_paths, run_dir = task
    recs, sols = X.set_records(sid, unit_paths)
    atomic_write_json(os.path.join(run_dir, "solutions", sid + ".json"), sols)
    atomic_write_json(os.path.join(run_dir, "units", sid + ".json"), recs)
    return sid, len(recs)


def main():
    a = parse()
    run_dir = os.path.join(ROOT, "runs", os.environ["NVE2_RUN_ID"])
    found = X.find_units([os.path.join(ROOT, "runs", r) for r in a.algo_runs])
    sids = [set_id(sc, s) for sc, s in X.sets(a.cond, a.scenarios, a.seeds)]
    tasks = [(sid, paths, run_dir) for sid, paths in X.expected_paths(sids, found)]
    atomic_write_json(os.path.join(run_dir, "manifest.json"), sids)
    done = lambda sid: os.path.exists(os.path.join(run_dir, "units", sid + ".json"))  # noqa: E731
    n_done = sum(map(done, sids))
    update_status(run_dir, units_total=len(sids), units_done=n_done)
    with mp.Pool(a.workers) as pool:
        for sid, n in pool.imap_unordered(set_task, [t for t in tasks if not done(t[0])]):
            n_done += 1
            update_status(run_dir, units_done=n_done)
            print(f"{sid} {n} candidates", flush=True)


if __name__ == "__main__":
    main()

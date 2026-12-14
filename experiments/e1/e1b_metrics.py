"""E1b-B: indices and external scores for the saved algorithm solutions. One unit per set.

Usage: tools/launch.py RUN_ID -m experiments.e1.e1b_metrics --algo-runs RUN_A [RUN_B ...]
           [--scenarios ...] [--seeds ...] [--workers N]
Every expected algorithm unit (Windows and WSL pools) must exist in one of the algo runs, otherwise
the run fails before computing anything. Unit files: runs/RUN_ID/units/<set>.json (metric records).
"""
import multiprocessing as mp
import os

from experiments.e1 import common as C
from experiments.e1.e1a import parse
from bench.io import atomic_write_json, update_status
from bench.synthetic import SCENARIOS


def set_task(task):
    sid, unit_paths, out = task
    atomic_write_json(out, [C.algo_record(p) for p in unit_paths])
    return sid, len(unit_paths)


def main():
    a = parse()
    run_dir = os.path.join(C.ROOT, "runs", os.environ["NVE2_RUN_ID"])
    found = {}
    for r in a.algo_runs:
        for f in os.listdir(os.path.join(C.ROOT, "runs", r, "units")):
            if f.endswith(".json"):
                found[f[:-5]] = os.path.join(C.ROOT, "runs", r, "units", f)
    tasks, missing = [], []
    for sc, s in C.sets(a.scenarios, a.seeds):
        sid, k_star = C.set_id(sc, s), len(SCENARIOS[sc](s)[1])
        uids = [u for side in ("python", "wsl") for u, _, _ in C.algo_units(sid, k_star, side)]
        missing += [u for u in uids if u not in found]
        tasks.append((sid, [found.get(u) for u in uids], os.path.join(run_dir, "units", sid + ".json")))
    if missing:
        raise RuntimeError(f"{len(missing)} algorithm units missing, e.g. {missing[:3]}")
    atomic_write_json(os.path.join(run_dir, "manifest.json"), [t[0] for t in tasks])
    n_done = sum(os.path.exists(t[2]) for t in tasks)
    update_status(run_dir, units_total=len(tasks), units_done=n_done)
    with mp.Pool(a.workers) as pool:
        for sid, n in pool.imap_unordered(set_task, [t for t in tasks if not os.path.exists(t[2])]):
            n_done += 1
            update_status(run_dir, units_done=n_done)
            print(f"{sid} {n} candidates", flush=True)


if __name__ == "__main__":
    main()

"""E1a: truth + corruptions for every set, all indices and external scores. One unit per set.

Usage: tools/launch.py RUN_ID -m experiments.e1.e1a [--scenarios S1 S2 ...] [--seeds 0 1 ...]
Unit files: runs/RUN_ID/solutions/<set>.json (candidate solutions), runs/RUN_ID/units/<set>.json
(metric records; written last, so it marks the unit done).
"""
import argparse
import os

from experiments.e1 import common as C
from bench.io import atomic_write_json, update_status


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--scenarios", nargs="*")
    p.add_argument("--seeds", nargs="*", type=int)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--algo-runs", nargs="*")  # e1b_metrics only
    return p.parse_args(argv)


def main():
    a = parse()
    run_dir = os.path.join(C.ROOT, "runs", os.environ["NVE2_RUN_ID"])
    todo = C.sets(a.scenarios, a.seeds)
    ids = [C.set_id(sc, s) for sc, s in todo]
    atomic_write_json(os.path.join(run_dir, "manifest.json"), ids)
    paths = [os.path.join(run_dir, "units", i + ".json") for i in ids]
    done = lambda: sum(map(os.path.exists, paths))  # noqa: E731
    update_status(run_dir, units_total=len(ids), units_done=done())
    for (sc, s), sid, path in zip(todo, ids, paths):
        if os.path.exists(path):
            continue
        recs, sols = C.e1a_set(sc, s)
        atomic_write_json(os.path.join(run_dir, "solutions", sid + ".json"),
                          [{"cand": r["cand"], "biclusters": sol} for r, sol in zip(recs, sols)])
        atomic_write_json(path, recs)
        update_status(run_dir, units_done=done())
        print(f"{sid} {len(recs)} candidates", flush=True)


if __name__ == "__main__":
    main()

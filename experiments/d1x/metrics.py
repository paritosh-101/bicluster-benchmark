"""S2.3: the S2.1 indices on the stored E1 (D1) candidates. One unit per set; exploratory.

Usage: tools/launch.py RUN_ID -m experiments.d1x.metrics [--scenarios ...] [--seeds ...] [--workers N]
Reads runs/e1a/solutions (truth + corruptions) and the E1 algorithm units (runs/e1b_algo_*); the data
are regenerated from seeds and checked against the stored sums. Unit files: runs/RUN_ID/units/<set>.json,
one record per candidate keyed by (set, source, cand), as in the E1 records.
"""
import multiprocessing as mp
import os

import numpy as np

from experiments.e1 import common as C
from experiments.e1.e1a import parse
from bench import metrics as M
from bench.io import atomic_write_json, read_json, update_status
from bench.synthetic import SCENARIOS

ALGO_RUNS = ["e1b_algo_py1", "e1b_algo_py2", "e1b_algo_wsl"]


def new_indices(data, sol, key):
    return {"avg_smsr": M.avg_smsr(data, sol), "avg_var": M.avg_var(data, sol),
            "avg_acv": M.avg_acv(data, sol), "avg_aspr": M.avg_aspr(data, sol),
            "ovl": M.ovl(data, sol), "mean_area": M.mean_area(data, sol), "random": M.random_index(key)}


def set_task(task):
    sid, algo_paths, out = task
    scen, seed = C.parse_set_id(sid)
    data = SCENARIOS[scen](seed)[0]
    cands = [("truth" if c["cand"] == "truth" else "corruption", c["cand"], c["biclusters"])
             for c in read_json(os.path.join(C.ROOT, "runs", "e1a", "solutions", sid + ".json"))]
    for p in algo_paths:
        u = read_json(p)
        if abs(float(np.sum(data)) - u["data_sum"]) > 1e-6 * max(1.0, abs(u["data_sum"])):
            raise ValueError(f"{u['unit']}: data differs from the matrix the algorithm saw")
        cands.append(("algorithm", u["unit"].split("__", 2)[2], u["biclusters"]))
    recs = []
    for src, cand, bics in cands:
        sol = [(r, c) for r, c in bics]
        recs.append({"set": sid, "source": src, "cand": cand,
                     **new_indices(data, sol, f"{sid}|{src}|{cand}")})
    atomic_write_json(out, recs)
    return sid, len(recs)


def main():
    a = parse()
    run_dir = os.path.join(C.ROOT, "runs", os.environ["NVE2_RUN_ID"])
    found = {}
    for r in ALGO_RUNS:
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

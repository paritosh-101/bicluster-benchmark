"""D5 metric runs: every index (as on D2) plus the A5 GO enrichment score and its random baseline.
One unit per data set.

Usage: tools/launch.py RUN_ID -m experiments.xyeast.metrics --algo-runs RUN_A [RUN_B ...] [--datasets ...]
           [--workers N]
Every expected algorithm unit must exist in one of the algo runs, otherwise the run fails before
computing anything. Unit files: runs/RUN_ID/units/<dataset>.json (one record per candidate) and
runs/RUN_ID/terms/<dataset>.json (tested GO terms and the background size).
"""
import multiprocessing as mp
import os

from experiments.xsyn.common import find_units
from experiments.xyeast import common as Y
from experiments.xyeast import enrich as E
from experiments.xyeast.algos import parse
from experiments.e1.common import ROOT
from bench.io import atomic_write_json, read_json, update_status


def expected_paths(datasets, found):
    out, missing = [], []
    for ds in datasets:
        uids = [u[0] for u in Y.algo_units(ds)]
        missing += [u for u in uids if u not in found]
        out.append((ds, [found.get(u) for u in uids]))
    if missing:
        raise RuntimeError(f"{len(missing)} algorithm units missing, e.g. {missing[:3]}")
    return out


def set_task(task):
    ds, unit_paths, run_dir = task
    orfs = Y.load(ds)[1]
    terms, T = E.term_matrix(orfs, E.bp_annotations(orfs))
    recs = Y.set_records(ds, unit_paths)
    for r, p in zip(recs, unit_paths):
        sol = [(a, b) for a, b in read_json(p)["biclusters"]]
        r["go_score"], r["go_base"], r["go_n_sets"] = E.solution_scores(T, sol, f"{ds}|go|{r['cand']}")
    atomic_write_json(os.path.join(run_dir, "terms", ds + ".json"),
                      {"n_genes": len(orfs), "n_terms": len(terms), "terms": terms})
    atomic_write_json(os.path.join(run_dir, "units", ds + ".json"), recs)
    return ds, len(recs), len(terms)


def main():
    a = parse()
    run_dir = os.path.join(ROOT, "runs", os.environ["NVE2_RUN_ID"])
    found = find_units([os.path.join(ROOT, "runs", r) for r in a.algo_runs])
    datasets = a.datasets or Y.DATASETS
    tasks = [(ds, paths, run_dir) for ds, paths in expected_paths(datasets, found)]
    atomic_write_json(os.path.join(run_dir, "manifest.json"), datasets)
    done = lambda ds: os.path.exists(os.path.join(run_dir, "units", ds + ".json"))  # noqa: E731
    n_done = sum(map(done, datasets))
    update_status(run_dir, units_total=len(datasets), units_done=n_done)
    with mp.Pool(a.workers) as pool:
        for ds, n, nt in pool.imap_unordered(set_task, [t for t in tasks if not done(t[0])]):
            n_done += 1
            update_status(run_dir, units_done=n_done)
            print(f"{ds} {n} candidates {nt} terms", flush=True)


if __name__ == "__main__":
    main()

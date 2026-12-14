"""D5 yeast runs (PREREG 2 to 5; DECISIONS N18): 17 real data sets, no truth, no corruptions.

Pool as in experiments/xsyn (Python + binaries + R) at K in {3, 5, 8, 10, 15}; ISA once per data set
and seed. Randomised methods run with seeds 0, 1, 2; deterministic ones (QUBIC, BiMax, UniBic) once.
Unit id "<dataset>__<algo>__<grid index>__s<seed>"; candidate id = unit id without the dataset.
Indices: E1 `common.indices` + d1x `new_indices` (random key "<dataset>|algorithm|<cand>").
"""
import os

import numpy as np
import pandas as pd

from experiments.d1x.metrics import new_indices
from experiments.e1 import common as C
from experiments.xsyn.common import INDEX_KEYS, R_PER_K, TIMEOUT  # noqa: F401 (INDEX_KEYS re-exported)
from bench import algorithms as A
from bench import r_algorithms as RA
from bench.io import atomic_write_json, read_json

YEAST_DIR = os.path.join(os.path.dirname(C.ROOT), "biclustlib", "biclustlib", "datasets", "data",
                         "yeast_benchmark")
DATASETS = sorted(f.split(".")[0] for f in os.listdir(YEAST_DIR) if f.endswith(".csv"))
KS = [3, 5, 8, 10, 15]
SEEDS = [0, 1, 2]
DETERMINISTIC = {"QUBIC", "BiMax", "UniBic"}


def load(ds):
    """(data as float64, ORF names) of one data set; biclustlib format, index columns id and ORF."""
    df = pd.read_csv(os.path.join(YEAST_DIR, ds + ".csv"), sep=r"\s+", header=0, index_col=[0, 1])
    return df.to_numpy(dtype=np.float64), [str(o).strip() for o in df.index.get_level_values(1)]


def algo_units(ds):
    """[(unit_id, name, config, seed)] for one data set."""
    py = [(n, c) for n, c in A.config_grid(KS[0], KS) if n in C.POOL["python"] + C.POOL["wsl"]]
    grid = py + [("ISA", {})] + [(n, {"K": k}) for k in KS for n in R_PER_K]
    return [(f"{ds}__{n}__{i}__s{s}", n, c, s) for i, (n, c) in enumerate(grid)
            for s in ([0] if n in DETERMINISTIC else SEEDS)]


def run_unit(task):
    """Worker: run one algorithm config on one data set and save its solution."""
    uid, name, cfg, seed, path = task
    data = load(uid.split("__")[0])[0]
    run = RA.run if name in RA.R_ALGOS else A.run
    res = run(name, data, cfg, seed, timeout=TIMEOUT)
    atomic_write_json(path, dict(res, unit=uid, set=uid.split("__")[0], name=name, config=cfg, seed=seed,
                                 data_sum=float(np.sum(data))))
    return uid, res["K_returned"], res["seconds"], res["error"] is not None


def set_records(ds, unit_paths):
    """Index records for every algorithm candidate of one data set (failed calls: indices NaN)."""
    data = load(ds)[0]
    recs = []
    for p in unit_paths:
        u = read_json(p)
        if abs(float(np.sum(data)) - u["data_sum"]) > 1e-6 * max(1.0, abs(u["data_sum"])):
            raise ValueError(f"{u['unit']}: data differs from the matrix the algorithm saw")
        cand = u["unit"].split("__", 1)[1]
        sol = [(a, b) for a, b in u["biclusters"]]
        r = {"set": ds, "source": "algorithm", "name": u["name"], "config": u["config"], "cand": cand,
             "seed": int(cand.rsplit("__s", 1)[1]), "K_requested": u["K_requested"], "error": u["error"],
             "seconds": u["seconds"], **C.indices(data, sol), **new_indices(data, sol, f"{ds}|algorithm|{cand}")}
        if u["error"] is not None:  # PREREG 4: a failed call is kept with all indices NaN
            r.update({k: float("nan") for k in INDEX_KEYS})
        recs.append(r)
    return recs

"""Confirmatory synthetic runs (PREREG Sections 2 to 6): D2, D3 and D4 in one package.

A set is one (scenario, seed), id "<scenario>__s<seed:02d>" as in E1; scenario names are unique across
D2, D3 and D4, so the set id alone regenerates the data. Candidates: the planted truth, the 24
corruptions, and the algorithm pool (Python + binaries as in E1, plus the R methods) at
K in {K*-2, K*, K*+2}, K >= 2; ISA once per set. Algorithm solutions are stored apart from metric values.
Indices: E1 `common.indices` + d1x `new_indices` + `external.scores`.
"""
import os

import numpy as np

from experiments.d1x.metrics import new_indices
from experiments.e1 import common as C
from bench import algorithms as A
from bench import r_algorithms as RA
from bench.corruptions import all_corruptions
from bench.external import scores
from bench.io import atomic_write_json, read_json
from bench.synthetic import D3_SCENARIOS, D4_SCENARIOS, GROUND_TRUTH, SCENARIOS

TIMEOUT = 600  # seconds per algorithm call, every method (PREREG 4)
CONDITIONS = {  # PREREG 2: scenarios and seeds
    "D2": (GROUND_TRUTH, range(20, 40)),
    "D3": ([s for s in D3_SCENARIOS if not s.endswith("_o10")], range(20, 30)),
    "D4": (list(D4_SCENARIOS), range(20, 30)),
}
GEN = {**{s: SCENARIOS[s] for s in GROUND_TRUTH}, **D3_SCENARIOS, **D4_SCENARIOS}
R_PER_K = ["FABIA", "BCPlaid", "UniBic"]
COUNTS = ("K_returned", "n_valid", "n_invalid")
INDEX_KEYS = [k for k in C.indices(np.zeros((3, 3)), []) if k not in COUNTS] + \
    list(new_indices(np.zeros((3, 3)), [], ""))


def sets(cond, scenarios=None, seeds=None):
    scens, all_seeds = CONDITIONS[cond]
    for s in scenarios or []:
        assert s in scens, f"{s} is not a {cond} scenario"
    return [(sc, s) for sc in (scenarios or scens) for s in (seeds or all_seeds)]


def generate(sid):
    scen, seed = C.parse_set_id(sid)
    return GEN[scen](seed)


def k_star(sid):
    return len(generate(sid)[1])


def algo_units(sid, k_star):
    """[(unit_id, name, config)]: Python and binary units with their E1 ids, then the R units."""
    units = [u for side in ("python", "wsl") for u in C.algo_units(sid, k_star, side)]
    r_grid = [("ISA", {})] + [(n, {"K": k}) for k in C.k_values(k_star) for n in R_PER_K]
    return units + [(f"{sid}__{n}__{i}", n, c) for i, (n, c) in enumerate(r_grid)]


def run_unit(task):
    """Worker: run one algorithm config on one set and save its solution."""
    uid, name, cfg, path = task
    sid = "__".join(uid.split("__")[:2])
    data = generate(sid)[0]
    seed = C.parse_set_id(sid)[1]
    if name in RA.R_ALGOS:
        res = RA.run(name, data, cfg, seed, timeout=TIMEOUT)
    else:
        res = A.run(name, data, cfg, seed, timeout=TIMEOUT)
    atomic_write_json(path, dict(res, unit=uid, set=sid, name=name, config=cfg,
                                 data_sum=float(np.sum(data))))
    return uid, res["K_returned"], res["seconds"], res["error"] is not None


def find_units(run_dirs):
    """{unit_id: path} over the units/ folders of the given run directories."""
    found = {}
    for d in run_dirs:
        for f in os.listdir(os.path.join(d, "units")):
            if f.endswith(".json"):
                found[f[:-5]] = os.path.join(d, "units", f)
    return found


def expected_paths(sids, found):
    """[(sid, [unit paths])]; raises if any expected algorithm unit is missing."""
    out, missing = [], []
    for sid in sids:
        uids = [u for u, _, _ in algo_units(sid, k_star(sid))]
        missing += [u for u in uids if u not in found]
        out.append((sid, [found.get(u) for u in uids]))
    if missing:
        raise RuntimeError(f"{len(missing)} algorithm units missing, e.g. {missing[:3]}")
    return out


def _record(data, truth, sol, key, **meta):
    return {**meta, **C.indices(data, sol), **new_indices(data, sol, key), **scores(sol, truth, data.shape)}


def set_records(sid, unit_paths):
    """Metric records for every candidate of one set, and the truth + corruption solutions."""
    scen, seed = C.parse_set_id(sid)
    data, truth, _ = generate(sid)
    meta = dict(set=sid, scenario=scen, seed=seed)
    cands = [("truth", "truth", None, truth)] + \
        [("corruption", n, f, s) for n, f, s in all_corruptions(truth, data, seed)]
    recs, sols = [], []
    for src, n, f, s in cands:
        cand = n if f is None else f"{n}_{f}"
        recs.append(_record(data, truth, s, f"{sid}|{src}|{cand}", **meta, source=src, name=n,
                            severity=f, cand=cand))
        sols.append({"cand": cand, "biclusters": [[list(map(int, r)), list(map(int, c))] for r, c in s]})
    for p in unit_paths:
        u = read_json(p)
        if abs(float(np.sum(data)) - u["data_sum"]) > 1e-6 * max(1.0, abs(u["data_sum"])):
            raise ValueError(f"{u['unit']}: data differs from the matrix the algorithm saw")
        cand = u["unit"].split("__", 2)[2]
        r = _record(data, truth, [(a, b) for a, b in u["biclusters"]], f"{sid}|algorithm|{cand}", **meta,
                    source="algorithm", name=u["name"], config=u["config"], cand=cand,
                    K_requested=u["K_requested"], error=u["error"], seconds=u["seconds"])
        if u["error"] is not None:  # PREREG 4: a failed call is kept with all indices NaN
            r.update({k: float("nan") for k in INDEX_KEYS})
        recs.append(r)
    return recs, sols

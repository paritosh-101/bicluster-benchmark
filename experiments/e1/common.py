"""E1 shared code (PLAN.md Session 3): sets, the algorithm pool, and all indices for one candidate.

A set is one (ground-truth scenario, seed), id "<scenario>__s<seed:02d>".
Candidates: the planted truth, every corruption (E1a), every algorithm config at K in {K*-2, K*, K*+2}
with K >= 2 (E1b). Solutions are stored apart from metric values (E1b-A vs E1b-B).
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"  # one thread per worker process (PLAN.md 1.3)

import numpy as np  # noqa: E402

from bench import algorithms as A  # noqa: E402
from bench import metrics as M  # noqa: E402
from bench.corruptions import all_corruptions  # noqa: E402
from bench.external import scores  # noqa: E402
from bench.io import atomic_write_json, read_json  # noqa: E402
from bench.synthetic import GROUND_TRUTH, SCENARIOS  # noqa: E402
from bench.validity import split_valid  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEEDS = list(range(20))
GAMMAS = (0.25, 0.5, 1.0)
# BCCA dropped (DEV-2), RInClose dropped (I15), FABIA not installable (I11)
POOL = {"python": ["CCA", "LAS", "Plaid", "xMOTIFs", "SpectralBiclustering", "SpectralCoclustering"],
        "wsl": ["QUBIC", "BiMax"]}


def set_id(scen, seed):
    return f"{scen}__s{seed:02d}"


def parse_set_id(sid):
    scen, s = sid.rsplit("__s", 1)
    return scen, int(s)


def sets(scenarios, seeds):
    """All (scenario, seed) pairs; None means all ground-truth scenarios / seeds 0..19."""
    return [(sc, s) for sc in (scenarios or GROUND_TRUTH) for s in (SEEDS if seeds is None else seeds)]


def k_values(k_star):
    return [k for k in (k_star - 2, k_star, k_star + 2) if k >= 2]


def algo_units(sid, k_star, side):
    """[(unit_id, name, config)] for one set; side is "python" or "wsl"."""
    grid = [(n, c) for n, c in A.config_grid(k_star, k_values(k_star)) if n in POOL[side]]
    return [(f"{sid}__{n}__{i}", n, c) for i, (n, c) in enumerate(grid)]


def indices(data, sol):
    """Every internal index of the plan for one candidate (lower = better), plus coverage and counts."""
    valid, n_invalid = split_valid(sol)
    r = {"K_returned": len(sol), "n_valid": len(valid), "n_invalid": n_invalid,
         "asr": M.asr(data, sol), "avg_ve": M.avg_ve(data, sol), "avg_ve_t": M.avg_ve_t(data, sol)}
    for prefix, f in (("nve", M.ve), ("nve_t", M.ve_t), ("nsr", M.msr)):
        terms = M.normalized_terms(data, valid, f) if len(valid) >= 2 else None
        for agg in M.AGGREGATIONS:
            r[f"{prefix}_{agg}"] = M.aggregate(terms[0], terms[1], valid, agg) if terms else float("nan")
    nve, cov, r2 = r["nve_ratio_of_sums"], M.coverage(data, sol), M.r2_adj(data, sol)
    r["coverage"], r["r2_adj"] = cov, r2
    for g in GAMMAS:
        r[f"nve_cov_g{g}"] = nve / (cov + M.EPS) ** g
    r["nve_r2"] = nve / (r2 + M.EPS) ** 0.5
    return r


def record(data, truth, sol, **meta):
    return {**meta, **indices(data, sol), **scores(sol, truth, data.shape)}


def e1a_set(scen, seed):
    """Truth + 24 corruptions for one set: (metric records, solutions)."""
    data, truth, _ = SCENARIOS[scen](seed)
    sid = set_id(scen, seed)
    cands = [("truth", "truth", None, truth)] + \
        [("corruption", n, f, s) for n, f, s in all_corruptions(truth, data, seed)]
    recs = [record(data, truth, s, set=sid, scenario=scen, seed=seed, source=src, name=n, severity=f,
                   cand=f"{n}" if f is None else f"{n}_{f}")
            for src, n, f, s in cands]
    return recs, [s for *_, s in cands]


def run_algo_unit(task):
    """Worker: run one algorithm config on one set and save its solution (E1b-A)."""
    uid, name, cfg, path = task
    sid = uid.split("__")[0] + "__" + uid.split("__")[1]
    scen, seed = parse_set_id(sid)
    data, _, _ = SCENARIOS[scen](seed)
    res = A.run(name, data, cfg, seed=seed)
    atomic_write_json(path, dict(res, unit=uid, set=sid, name=name, config=cfg,
                                 data_sum=float(np.sum(data))))
    return uid, res["K_returned"], res["seconds"], res["error"] is not None


def algo_record(path):
    """Metric record for one saved algorithm solution (E1b-B). Regenerates the set's data on Windows."""
    u = read_json(path)
    scen, seed = parse_set_id(u["set"])
    data, truth, _ = SCENARIOS[scen](seed)
    if abs(float(np.sum(data)) - u["data_sum"]) > 1e-6 * max(1.0, abs(u["data_sum"])):
        raise ValueError(f"{u['unit']}: data differs from the matrix the algorithm saw")
    sol = [(r, c) for r, c in u["biclusters"]]
    return record(data, truth, sol, set=u["set"], scenario=scen, seed=seed, source="algorithm",
                  name=u["name"], config=u["config"], cand=u["unit"].split("__", 2)[2],
                  K_requested=u["K_requested"], error=u["error"], seconds=u["seconds"])

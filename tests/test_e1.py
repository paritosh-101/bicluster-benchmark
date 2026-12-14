"""Session 3 checks for the E1 stage code (experiments/e1)."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.e1 import common as C  # noqa: E402
from bench import metrics as M  # noqa: E402
from bench.corruptions import all_corruptions  # noqa: E402
from bench.synthetic import SCENARIOS  # noqa: E402


def _same(a, b):
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) < 1e-12


def test_k_values():
    assert C.k_values(4) == [2, 4, 6]
    assert C.k_values(2) == [2, 4]
    assert C.k_values(10) == [8, 10, 12]


def test_pool_excludes_dropped_algorithms():
    names = {n for _, n, _ in C.algo_units("S1__s00", 4, "python") + C.algo_units("S1__s00", 4, "wsl")}
    assert names == {"CCA", "LAS", "Plaid", "xMOTIFs", "SpectralBiclustering", "SpectralCoclustering",
                     "QUBIC", "BiMax"}
    # 8 Windows configs and 3 WSL configs per K
    assert len(C.algo_units("S1__s00", 4, "python")) == 8 * 3
    assert len(C.algo_units("S10_c0.50__s03", 2, "wsl")) == 3 * 2


def test_set_ids_cover_ground_truth():
    sets = C.sets(None, None)
    assert len(sets) == 16 * 20
    assert C.parse_set_id(C.set_id("S10_c0.95", 7)) == ("S10_c0.95", 7)


@pytest.mark.parametrize("scen", ["S1", "S6"])
def test_indices_match_metric_functions(scen):
    data, truth, _ = SCENARIOS[scen](0)
    cands = [truth] + [s for _, _, s in all_corruptions(truth, data, 0)][::5]
    cands.append(truth[:1] + [([0, 1], [0, 1, 2])])  # 1 valid + 1 invalid -> NaN NVE
    for sol in cands:
        r = C.indices(data, sol)
        for agg in M.AGGREGATIONS:
            assert _same(r[f"nve_{agg}"], M.nve(data, sol, agg))
            assert _same(r[f"nsr_{agg}"], M.nsr(data, sol, agg))
            assert _same(r[f"nve_t_{agg}"], M.nve_t(data, sol, agg))
        for g in C.GAMMAS:
            assert _same(r[f"nve_cov_g{g}"], M.nve_cov(data, sol, g))
        assert _same(r["nve_r2"], M.nve_r2(data, sol))
        assert _same(r["avg_ve"], M.avg_ve(data, sol))
        assert _same(r["avg_ve_t"], M.avg_ve_t(data, sol))
        assert _same(r["asr"], M.asr(data, sol))
        assert _same(r["coverage"], M.coverage(data, sol))
    assert math.isnan(C.indices(data, cands[-1])["nve_ratio_of_sums"])


def test_e1a_set_records():
    recs, sols = C.e1a_set("S10_c0.50", 1)
    assert len(recs) == len(sols) == 1 + 24
    assert recs[0]["source"] == "truth" and recs[0]["ce"] == pytest.approx(1.0)
    assert {r["source"] for r in recs[1:]} == {"corruption"}
    assert all(r["set"] == "S10_c0.50__s01" for r in recs)


def test_algo_unit_roundtrip(tmp_path):
    uid, name, cfg = C.algo_units("S10_c0.50__s00", 2, "python")[-1]  # SpectralCoclustering, K = 4
    assert name == "SpectralCoclustering"
    path = str(tmp_path / (uid + ".json"))
    C.run_algo_unit((uid, name, cfg, path))
    rec = C.algo_record(path)
    assert rec["source"] == "algorithm" and rec["K_returned"] == 4 and rec["error"] is None
    assert 0.0 <= rec["ce"] <= 1.0 and not np.isnan(rec["avg_ve"])


def test_aggregate_rank_rules():
    from experiments.e1.aggregate import spearman, top1
    ce = np.array([1.0, 0.5, 0.2])
    assert spearman(np.array([0.1, 0.5, 0.9]), ce) == pytest.approx(1.0)  # lower index = better
    assert spearman(np.array([0.1, np.nan, 0.9]), ce) == pytest.approx(0.5)  # NaN ranked worst
    assert math.isnan(spearman(np.array([0.1, 0.5, 0.9]), np.ones(3)))
    assert top1(np.array([0.1, 0.1, 0.9]), ce) == pytest.approx(0.5)  # tie at the best: averaged
    assert top1(np.array([np.nan, 0.3, 0.2]), ce) == 0.0


def test_boot_ci_cluster_mean():
    from experiments.e1.aggregate import boot_ci
    v, s = np.array([1.0, 3.0, 2.0, np.nan]), np.array([0, 0, 1, 1])
    m, lo, hi = boot_ci(v, s, np.random.default_rng(0))
    assert m == pytest.approx(2.0) and lo == pytest.approx(2.0) and hi == pytest.approx(2.0)  # both seeds mean 2
    m, lo, hi = boot_ci(np.array([0.0, 1.0]), np.array([0, 1]), np.random.default_rng(0))
    assert lo == pytest.approx(0.0) and hi == pytest.approx(1.0)

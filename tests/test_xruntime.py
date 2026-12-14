"""Session 6: A6 runtime (experiments/xruntime, PREREG 8 A6, DECISIONS N24)."""
import math

import numpy as np

from experiments.xruntime import runtime as R
from experiments.xruntime import aggregate as G
from bench import metrics as M


def test_unit_grid():
    units = R.units()
    assert len(units) == 50 and len(set(u[0] for u in units)) == 50
    assert {u[1] for u in units} == {(1000, 100), (5000, 200)}
    assert {u[2] for u in units} == {5, 10, 20, 50, 100} and {u[3] for u in units} == set(range(5))
    assert units[0][0] == "1000x100__K5__r0"


def test_instance_is_seeded_and_shaped():
    d1, s1 = R.instance("1000x100__K20__r3", (1000, 100), 20)
    d2, s2 = R.instance("1000x100__K20__r3", (1000, 100), 20)
    assert d1.shape == (1000, 100) and np.array_equal(d1, d2) and s1 == s2
    assert len(s1) == 20
    for r, c in s1:
        assert len(set(r)) == 50 and len(set(c)) == 10
        assert max(r) < 1000 and max(c) < 100
    d3, _ = R.instance("1000x100__K20__r4", (1000, 100), 20)
    assert not np.array_equal(d1, d3)


def test_time_unit_values_match_direct_calls():
    uid, shape, k, rep = "1000x100__K5__r0", (1000, 100), 5, 0
    rec = R.time_unit(uid, shape, k, rep)
    data, sol = R.instance(uid, shape, k)
    assert set(rec["seconds"]) == set(R.INDICES) and set(rec["value"]) == set(R.INDICES)
    assert all(s > 0 for s in rec["seconds"].values())
    assert rec["value"]["NVE"] == M.nve(data, sol)
    assert rec["value"]["AvgVE"] == M.avg_ve(data, sol)
    assert rec["value"]["R2adj"] == M.r2_adj(data, sol)
    assert rec["n_super_evals"] == 10 and rec["n_rows"] == 1000 and rec["K"] == 5


def test_summary_median_min_max():
    recs = [{"unit": f"u{i}", "n_rows": 10, "n_cols": 4, "K": 5, "rep": i,
             "seconds": {"AvgVE": s}} for i, s in enumerate([0.3, 0.1, 0.2, 0.5, 0.4])]
    rows = G.summary(G.long_table(recs))
    assert len(rows) == 1
    r = rows[0]
    assert r["index"] == "AvgVE" and r["n"] == 5
    assert math.isclose(r["median_s"], 0.3) and r["min_s"] == 0.1 and r["max_s"] == 0.5

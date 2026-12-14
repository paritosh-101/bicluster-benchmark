import sys
from itertools import product

import numpy as np
import pytest
from munkres import Munkres

from bench import external as E
from bench.synthetic import SCENARIOS

KEYS = ["ce", "prelic_relevance", "prelic_recovery", "prelic_f", "csi"]


def ce_reference(pred, truth, n, m):
    """Original biclustlib CE (Munkres on cell sets), for the equality test."""
    if not pred:
        return 0.0
    ps = [set(product(r, c)) for r, c in pred]
    ts = [set(product(r, c)) for r, c in truth]
    cost = [[sys.maxsize - len(b & g) for g in ts] for b in ps]
    dmax = sum(sys.maxsize - cost[i][j] for i, j in Munkres().compute(cost))
    pc, tc = np.zeros((n, m), int), np.zeros((n, m), int)
    for r, c in pred:
        pc[np.ix_(r, c)] += 1
    for r, c in truth:
        tc[np.ix_(r, c)] += 1
    return dmax / np.maximum(pc, tc).sum()


def rand_sol(rng, k, n, m):
    return [(sorted(rng.choice(n, rng.integers(1, 10), replace=False).tolist()),
             sorted(rng.choice(m, rng.integers(1, 6), replace=False).tolist())) for _ in range(k)]


def test_ce_equals_original_on_small_cases():
    rng = np.random.default_rng(0)
    for _ in range(30):
        n, m = 15, 8
        truth = rand_sol(rng, rng.integers(1, 4), n, m)
        pred = rand_sol(rng, rng.integers(1, 6), n, m)
        assert E.scores(pred, truth, (n, m))["ce"] == pytest.approx(ce_reference(pred, truth, n, m), abs=1e-12)


@pytest.fixture(scope="module")
def s1():
    data, truth, _ = SCENARIOS["S1"](0)
    return data.shape, truth


def test_truth_vs_itself(s1):
    shape, truth = s1
    s = E.scores(truth, truth, shape)
    assert all(s[k] == pytest.approx(1.0) for k in KEYS), s


def test_random_is_lower(s1):
    shape, truth = s1
    rng = np.random.default_rng(1)
    rand = [(sorted(rng.choice(shape[0], len(r), replace=False).tolist()),
             sorted(rng.choice(shape[1], len(c), replace=False).tolist())) for r, c in truth]
    s = E.scores(rand, truth, shape)
    assert all(s[k] < 0.5 for k in ["ce", "prelic_relevance", "prelic_recovery", "prelic_f"]), s
    assert s["csi"] < 0.9 * E.scores(truth, truth, shape)["csi"], s


def test_empty_prediction_is_zero(s1):
    shape, truth = s1
    s = E.scores([], truth, shape)
    assert all(s[k] == 0.0 for k in KEYS), s


def test_csi_equals_original_disagreement_formula():
    import scipy.sparse as sp
    import bench.third_party.evaluation.csi as C
    rng = np.random.default_rng(5)
    for _ in range(20):
        n, m = 12, 7
        truth = rand_sol(rng, rng.integers(1, 4), n, m)
        pred = rand_sol(rng, rng.integers(1, 6), n, m)
        p, t = E._model(pred), E._model(truth)
        a = [C._calculate_association(C._biclustering_to_soft_clustering(x, n, m), n, m, True) for x in (p, t)]
        co = [C._calculate_coassociation(x) for x in a]
        be = [C._calculate_beta(x) for x in a]
        orig = abs(sp.triu(co[0] - co[1], k=1)).sum() + abs(be[0] - be[1]).sum() * (co[0].shape[0] - 1)
        assert C._calculate_disagreements(co[0], co[1], be[0], be[1], True) == orig


def test_fast_csi_equals_original():
    from bench.third_party.evaluation.csi import csi
    rng = np.random.default_rng(6)
    for _ in range(40):
        n, m = 12, 7
        truth = rand_sol(rng, rng.integers(1, 4), n, m)
        pred = rand_sol(rng, rng.integers(1, 8), n, m) + ([([], [])] if rng.random() < 0.2 else [])
        ref = csi(E._model(pred), E._model(truth), n, m)
        assert E.csi_fast(pred, truth, (n, m)) == pytest.approx(ref, abs=1e-12)


def test_fast_csi_equals_original_on_s1(s1):
    from bench.third_party.evaluation.csi import csi
    from bench.corruptions import all_corruptions
    shape, truth = s1
    data = SCENARIOS["S1"](0)[0]
    for name, f, sol in all_corruptions(truth, data, 0)[::3]:
        ref = csi(E._model(sol), E._model(truth), *shape)
        assert E.csi_fast(sol, truth, shape) == pytest.approx(ref, abs=1e-12), name

import numpy as np
import pytest

from bench import corruptions as C
from bench import metrics as M
from bench.synthetic import SCENARIOS, GROUND_TRUTH


@pytest.fixture(scope="module")
def s1():
    data, truth, _ = SCENARIOS["S1"](0)
    return data, truth


def planted_mask(truth, shape):
    mask = np.zeros(shape, bool)
    for r, c in truth:
        mask[np.ix_(r, c)] = True
    return mask


@pytest.mark.parametrize("name", sorted(C.CORRUPTIONS))
def test_deterministic_and_well_formed(name, s1):
    data, truth = s1
    a = C.corrupt(name, truth, data, 0.25, seed=3)
    assert a == C.corrupt(name, truth, data, 0.25, seed=3)
    assert a != truth
    for r, c in a:
        assert r == sorted(set(r)) and c == sorted(set(c))
        assert 0 <= r[0] and r[-1] < data.shape[0] and 0 <= c[0] and c[-1] < data.shape[1]


@pytest.mark.parametrize("name", ["row_noise", "col_noise", "shrink", "expand", "duplicate",
                                  "cherry_pick", "random"])
def test_seed_matters(name, s1):
    data, truth = s1
    assert C.corrupt(name, truth, data, 0.25, seed=1) != C.corrupt(name, truth, data, 0.25, seed=2)


def test_counts(s1):
    data, truth = s1
    k = len(truth)
    assert len(C.corrupt("duplicate", truth, data, 0.5, 0)) == k + 2
    assert len(C.corrupt("drop", truth, data, 0.25, 0)) == k - 1
    assert len(C.corrupt("drop", truth, data, 0.9, 0)) == 2  # keep >= 2
    assert len(C.corrupt("split", truth, data, None, 0)) == 2 * k
    assert len(C.corrupt("merge", truth, data, None, 0)) == k // 2
    assert len(C.corrupt("cherry_pick", truth, data, 0.1, 0)) == 2


def test_coverage_direction(s1):
    data, truth = s1
    cr = M.coverage(data, truth)
    assert M.coverage(data, C.corrupt("expand", truth, data, 0.25, 0)) > cr
    assert M.coverage(data, C.corrupt("shrink", truth, data, 0.25, 0)) < cr


def test_noise_replaces_with_background(s1):
    data, truth = s1
    mask = planted_mask(truth, data.shape)
    out = C.corrupt("row_noise", truth, data, 0.25, 0)
    for (r0, c0), (r1, c1) in zip(truth, out):
        assert c1 == c0 and len(r1) == len(r0)
        new = sorted(set(r1) - set(r0))
        assert len(new) == round(0.25 * len(r0))
        assert not mask[np.ix_(new, c0)].any()
    out = C.corrupt("col_noise", truth, data, 0.5, 0)
    for (r0, c0), (r1, c1) in zip(truth, out):
        new = sorted(set(c1) - set(c0))
        assert r1 == r0 and len(new) == round(0.5 * len(c0)) and not mask[np.ix_(r0, new)].any()


def test_shrink_keeps_three(s1):
    data, truth = s1
    tiny = [(list(range(4)), list(range(4))), (list(range(10, 14)), list(range(10, 14)))]
    for r, c in C.corrupt("shrink", tiny, data, 0.5, 0):
        assert len(r) == 3 and len(c) == 3


def test_cherry_pick_lowest_ve(s1):
    data, truth = s1
    ves = [M.ve(data[np.ix_(r, c)]) for r, c in truth]
    best = set(np.argsort(ves)[:2])
    out = C.corrupt("cherry_pick", truth, data, 0.1, 0)
    for r, c in out:
        assert any(set(r) <= set(truth[k][0]) and set(c) <= set(truth[k][1]) for k in best)


def test_random_same_sizes(s1):
    data, truth = s1
    out = C.corrupt("random", truth, data, None, 0)
    assert [(len(r), len(c)) for r, c in out] == [(len(r), len(c)) for r, c in truth]


def test_all_candidates_every_ground_truth_scenario():
    for name in GROUND_TRUTH:
        data, truth, _ = SCENARIOS[name](0)
        cands = C.all_corruptions(truth, data, seed=0)
        assert len(cands) == 7 * 3 + 3  # 7 graded corruptions x 3 severities + split, merge, random


def test_small_background_pool_is_capped():
    # DEV-3: S4 seed 18 has 4 background columns where f = 0.5 asks for 8; all 4 are used
    from bench.corruptions import _bg_cols, corrupt
    from bench.synthetic import SCENARIOS
    data, truth, _ = SCENARIOS["S4"](18)
    k = max(range(len(truth)), key=lambda i: len(_bg_cols(truth, i, data.shape[1])) < round(0.5 * len(truth[i][1])))
    pool = set(_bg_cols(truth, k, data.shape[1]).tolist())
    for name, i in (("col_noise", 1), ("expand", 3)):
        out = corrupt(name, truth, data, 0.5, seed=18 * 1000 + i * 10 + 2)
        assert pool <= set(out[k][1])

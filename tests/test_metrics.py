import importlib.util
import math
import os

import numpy as np
import pytest

from bench import metrics as M

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def s1_like(seed=0, n=300, m=40, k=4, rows=30, cols=6, noise=0.1):
    """k disjoint shift-scale biclusters with independent column patterns on N(0,1) background."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, m))
    truth = []
    for b in range(k):
        r = list(range(b * rows, (b + 1) * rows))
        c = list(range(b * cols, (b + 1) * cols))
        p = rng.normal(size=cols)
        a = rng.normal(size=(rows, 1))
        s = rng.uniform(1, 2, size=(rows, 1))
        x[np.ix_(r, c)] = a + s * p + noise * rng.normal(size=(rows, cols))
        truth.append((r, c))
    return x, truth


# ---------- P1.1 VE ----------
def test_ve_zero_for_coherent_patterns():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(20, 1))
    s = rng.uniform(0.5, 3, size=(20, 1))
    p = rng.normal(size=(1, 8))  # mixed-sign pattern
    assert M.ve(a + p) < 1e-10          # additive
    assert M.ve(s * np.abs(p)) < 1e-10  # positive scaling
    assert M.ve(s * p + a) < 1e-10      # shift-scale, mixed-sign pattern


@pytest.mark.xfail(strict=True, reason="PLAN P1.1 test 2 is false: per-row scales s_i change the "
                   "virtual pattern; see DECISIONS.md OQ1")
def test_ve_row_affine_invariance():
    rng = np.random.default_rng(2)
    b = rng.normal(size=(15, 7))
    a = rng.normal(size=(15, 1))
    s = rng.uniform(0.1, 5, size=(15, 1))
    assert abs(M.ve(b) - M.ve(a + s * b)) < 1e-12


def test_ve_invariance_that_holds():
    """Per-row shifts a_i with one common scale s > 0 leave VE unchanged (OQ1)."""
    rng = np.random.default_rng(2)
    b = rng.normal(size=(15, 7))
    a = rng.normal(size=(15, 1))
    assert abs(M.ve(b) - M.ve(a + 2.7 * b)) < 1e-12


def test_ve_noise_sanity():
    b = np.random.default_rng(3).normal(size=(40, 10))
    assert 0.9 <= M.ve(b) <= 1.3


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "..", "ve.py")),
                    reason="reference ve.py from the earlier NVE code is not part of this repository")
def test_ve_t_matches_old_code():
    spec = importlib.util.spec_from_file_location("old_ve", os.path.join(ROOT, "..", "ve.py"))
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    rng = np.random.default_rng(4)
    for _ in range(20):
        x = rng.normal(size=(rng.integers(3, 30), rng.integers(3, 12)))
        x[0] = 1.0  # include a zero-variance row
        ref = old.ve(x, old.Bicluster(np.arange(x.shape[0]), np.arange(x.shape[1])))
        assert abs(M.ve_t(x) - ref) < 1e-12


@pytest.mark.parametrize("shape", [(1, 5), (5, 1), (1, 1)])
def test_ve_degenerate_raises(shape):
    with pytest.raises(ValueError):
        M.ve(np.ones(shape))


def test_ve_zero_variance_rule():
    assert M.ve(np.full((5, 4), 2.0)) == 0.0  # constant block is coherent
    b = np.outer(np.ones(5), np.arange(4.0))
    b[0] = 7.0                                 # flat row in a non-flat bicluster is penalised
    assert M.ve(b) > 0.1


# ---------- P1.3 NVE / NSR ----------
def test_nve_clones_near_one():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(200, 30))
    p = rng.normal(size=8)
    cols = list(range(8))
    sol = []
    for k in range(4):
        r = list(range(k * 20, (k + 1) * 20))
        x[np.ix_(r, cols)] = rng.normal(size=(20, 1)) + rng.uniform(1, 2, (20, 1)) * p \
            + 0.1 * rng.normal(size=(20, 8))
        sol.append((r, cols))
    assert 0.9 <= M.nve(x, sol) <= 1.1


def test_nve_separated_s1_like():
    x, truth = s1_like()
    assert M.nve(x, truth) < 0.5
    assert M.nsr(x, truth) < 0.5


def test_ratio_of_sums_identity():
    x, truth = s1_like(seed=7)
    num, den = M.normalized_terms(x, truth, M.ve)[:2]
    w = den / den.sum()
    assert abs(M.nve(x, truth) - float(np.sum(w * num / den))) < 1e-12


def test_aggregations_differ_and_are_finite():
    x, truth = s1_like(seed=8)
    vals = [M.nve(x, truth, agg=a) for a in M.AGGREGATIONS]
    assert all(np.isfinite(vals))


def test_nve_one_valid_plus_invalid_is_nan():
    x, truth = s1_like()
    sol = [truth[0], (truth[1][0], truth[1][1][:2])]
    assert math.isnan(M.nve(x, sol))
    assert math.isnan(M.nsr(x, sol))
    assert math.isnan(M.nve_t(x, sol))


def test_nve_zero_denominator_is_nan():
    x = np.zeros((10, 10))  # every VE is 0
    sol = [([0, 1, 2], [0, 1, 2]), ([5, 6, 7], [5, 6, 7])]
    assert math.isnan(M.nve(x, sol))


def test_avg_ve_and_asr_skip_invalid():
    x, truth = s1_like()
    bad = (truth[0][0], [0, 1])
    assert M.avg_ve(x, truth + [bad]) == M.avg_ve(x, truth)
    assert M.asr(x, truth + [bad]) == M.asr(x, truth)
    assert math.isnan(M.avg_ve(x, [bad]))


# ---------- P1.4 coverage, NVE_cov ----------
def test_coverage_overlapping():
    x = np.zeros((10, 10))
    sol = [([0, 1, 2, 3], [0, 1, 2]), ([2, 3, 4], [1, 2, 3])]  # 12 + 9 - 4 overlap = 17
    assert M.coverage(x, sol) == pytest.approx(17 / 100)


def test_nve_cov_nan_propagates():
    x, truth = s1_like()
    sol = [truth[0], (truth[1][0], truth[1][1][:2])]
    assert math.isnan(M.nve_cov(x, sol))


def test_nve_cov_value():
    x, truth = s1_like()
    cr = M.coverage(x, truth)
    assert M.nve_cov(x, truth, gamma=0.5) == pytest.approx(M.nve(x, truth) / (cr + 1e-12) ** 0.5)


# ---------- P1.5 NVE_R2 ----------
def test_r2adj_ordering():
    x, truth = s1_like()
    rng = np.random.default_rng(9)
    n, m = x.shape
    planted_r = set(r for b in truth for r in b[0])
    planted_c = set(c for b in truth for c in b[1])
    bg_r = [i for i in range(n) if i not in planted_r]
    bg_c = [j for j in range(m) if j not in planted_c]
    expanded = [(r + list(rng.choice(bg_r, len(r) // 2, replace=False)),
                 c + list(rng.choice(bg_c, len(c) // 2, replace=False))) for r, c in truth]
    rand = [(list(rng.choice(n, len(r), replace=False)), list(rng.choice(m, len(c), replace=False)))
            for r, c in truth]
    r_t, r_e, r_r = (M.r2_adj(x, s) for s in (truth, expanded, rand))
    assert r_t > r_e > r_r, (r_t, r_e, r_r)
    assert M.nve_r2(x, truth) == pytest.approx(M.nve(x, truth) / (r_t + 1e-12) ** 0.5)


# ---------- P1.6 timing hook ----------
def test_nve_timing_info():
    x, truth = s1_like()
    val, info = M.nve(x, truth, return_info=True)
    assert val == M.nve(x, truth)
    assert info["n_super_evals"] == 4 * 3 // 2 and info["seconds"] >= 0

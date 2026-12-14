"""S2.1 indices (DECISIONS.md N9): hand-computed small matrices and known invariances."""
import math

import numpy as np

from bench import metrics as M

B22 = np.array([[1.0, 2.0], [3.0, 4.0]])
# rows: r12 = 0.5, r13 = -1, r23 = -0.5; columns (with ties): r = -0.5, -sqrt(3)/2, 0 (worked by hand)
B33 = np.array([[1.0, 2.0, 3.0], [1.0, 3.0, 2.0], [3.0, 2.0, 1.0]])


def shift_scale(seed, n=12, m=6, signs=False):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, 1))
    s = rng.uniform(0.5, 3, size=(n, 1))
    if signs:
        s *= rng.choice([-1, 1], size=(n, 1))
    return a + s * rng.normal(size=(1, m))


# ---------- SMSR ----------
def test_smsr_hand_2x2():
    # cells: (1.5*2-1*2.5)^2/(1.5^2*2^2), (1.5*3-2*2.5)^2/(1.5^2*3^2), (3.5*2-3*2.5)^2/(3.5^2*2^2),
    # (3.5*3-4*2.5)^2/(3.5^2*3^2); every numerator is 0.25
    want = 0.25 * (1 / 9 + 1 / 20.25 + 1 / 49 + 1 / 110.25) / 4
    assert abs(M.smsr(B22) - want) < 1e-12


def test_smsr_zero_for_scaling_and_global_scale_invariant():
    rng = np.random.default_rng(0)
    b = rng.uniform(1, 3, size=(10, 1)) * rng.uniform(1, 3, size=(1, 5))
    assert M.smsr(b) < 1e-20
    x = rng.uniform(1, 3, size=(8, 5))
    assert abs(M.smsr(x) - M.smsr(4.2 * x)) < 1e-12


def test_smsr_nan_for_zero_mean():
    b = np.array([[1.0, -1.0, 2.0], [2.0, -2.0, 1.0], [3.0, 1.0, 1.0]])  # row 0 mean 2/3, col 1 mean -2/3
    assert np.isfinite(M.smsr(b))
    b[0] = [1.0, -1.0, 0.0]  # row 0 mean exactly 0
    assert math.isnan(M.smsr(b))


# ---------- VAR ----------
def test_var_hand_and_invariances():
    assert abs(M.var(B22) - 5.0) < 1e-12           # mean 2.5: 2.25 + 0.25 + 0.25 + 2.25
    assert M.var(np.full((4, 3), 7.0)) == 0.0
    x = np.random.default_rng(1).normal(size=(6, 4))
    assert abs(M.var(x) - M.var(x + 3.3)) < 1e-10  # shift invariant
    assert abs(M.var(np.vstack([x, x])) - 2 * M.var(x)) < 1e-10  # a sum, grows with size


# ---------- ACV ----------
def test_acv_hand_3x3():
    # rows: mean |r| = (0.5 + 1 + 0.5) / 3 = 2/3; columns: (0.5 + 0.866 + 0) / 3 = 0.455
    assert abs(M.acv(B33) - 2 / 3) < 1e-12


def test_acv_one_for_perfectly_correlated_rows():
    assert abs(M.acv(shift_scale(2, signs=True)) - 1.0) < 1e-12


def test_acv_transpose_and_permutation_invariant():
    x = np.random.default_rng(3).normal(size=(7, 5))
    assert abs(M.acv(x) - M.acv(x.T)) < 1e-12
    p = np.random.default_rng(4)
    assert abs(M.acv(x) - M.acv(x[p.permutation(7)][:, p.permutation(5)])) < 1e-12


def test_acv_zero_variance_rule():
    assert math.isnan(M.acv(np.full((4, 4), 2.0)))       # both terms undefined
    const_rows = np.repeat(np.array([[1.0], [2.0], [5.0], [3.0]]), 4, axis=1)
    assert abs(M.acv(const_rows) - 1.0) < 1e-12           # columns all equal up to shift


# ---------- ASpR ----------
def test_aspr_hand_3x3():
    # rows: (0.5 - 1 - 0.5) / 3 = -1/3; columns (average ranks): (-0.5 - 0.866 + 0) / 3 = -0.455
    assert abs(M.aspr(B33) - (-1 / 3)) < 1e-12


def test_aspr_one_for_monotone_rows_and_signed():
    assert abs(M.aspr(shift_scale(5)) - 1.0) < 1e-12
    b = np.array([[1.0, 2, 3, 4], [4, 3, 2, 1], [1, 2, 3, 4]])
    # rows: pairs -1, +1, -1 -> -1/3; columns (ranks (1.5,3,1.5) x2, (2.5,1,2.5) x2): two +1, four -1
    # -> -1/3. Signed: ASpR = -1/3, while ACV (absolute values) = 1.
    assert abs(M.aspr(b) - (-1 / 3)) < 1e-12
    assert abs(M.acv(b) - 1.0) < 1e-12
    assert abs(M.aspr(b) - M.aspr(b.T)) < 1e-12


def test_aspr_invariant_to_monotone_transform():
    x = np.random.default_rng(6).uniform(0.1, 5, size=(6, 5))
    assert abs(M.aspr(x) - M.aspr(np.exp(x))) < 1e-12


# ---------- VE^T ----------
def ve_t_eq23(b):
    """Pontes et al. 2015 Eq. 23 written out directly (columns standardised over rows, ddof 0)."""
    zc = (b - b.mean(axis=0)) / b.std(axis=0)
    rho = b.mean(axis=1)
    zr = (rho - rho.mean()) / rho.std()
    return np.mean(np.abs(zc - zr[:, None]))


def test_ve_t_hand_3x2():
    # columns (1,2,3) -> (-1.2247, 0, 1.2247); (0,0,3) -> (-0.7071, -0.7071, 1.4142);
    # row means (0.5, 1, 3) -> (-0.9258, -0.4629, 1.3887); mean |diff| = 1.4142 / 6
    b = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 3.0]])
    assert abs(M.ve_t(b) - 0.23570) < 1e-4


def test_ve_t_matches_published_eq23():
    for seed in range(5):
        x = np.random.default_rng(seed).normal(size=(9, 6))
        assert abs(M.ve_t(x) - ve_t_eq23(x)) < 1e-12


def test_ve_t_zero_for_column_shift_scale():
    assert M.ve_t(shift_scale(7).T) < 1e-10


# ---------- solution level ----------
A = (list(range(0, 4)), list(range(0, 4)))
B = (list(range(2, 6)), list(range(2, 6)))
C = (list(range(10, 13)), list(range(10, 13)))
TINY = ([20, 21], [20, 21])  # invalid (2 x 2), ignored


def test_ovl_and_mean_area_hand():
    data = np.zeros((25, 25))
    # |A n B| = 2 * 2 = 4 cells, |A u B| = 16 + 16 - 4 = 28; C disjoint from both
    assert abs(M.ovl(data, [A, B, C, TINY]) - (4 / 28) / 3) < 1e-12
    assert M.ovl(data, [A, C]) == 0.0
    assert math.isnan(M.ovl(data, [A, TINY]))
    assert abs(M.mean_area(data, [A, B, C, TINY]) - 41 / 3) < 1e-12
    assert math.isnan(M.mean_area(data, [TINY]))


def test_averages_over_valid_biclusters():
    data = np.random.default_rng(8).uniform(1, 3, size=(25, 25))
    sol = [A, C, TINY]
    for avg, f in ((M.avg_smsr, M.smsr), (M.avg_var, M.var), (M.avg_acv, M.acv), (M.avg_aspr, M.aspr)):
        want = np.mean([f(data[np.ix_(r, c)]) for r, c in (A, C)])
        assert abs(avg(data, sol) - want) < 1e-12
        assert math.isnan(avg(data, [TINY]))


def test_random_index_seeded():
    a = M.random_index("S1__s00|truth|truth")
    assert a == M.random_index("S1__s00|truth|truth")
    assert a != M.random_index("S1__s00|corruption|shrink_0.1")
    vals = [M.random_index(f"k{i}") for i in range(2000)]
    assert 0 <= min(vals) and max(vals) < 1 and abs(np.mean(vals) - 0.5) < 0.03

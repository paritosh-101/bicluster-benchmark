"""S2.2: D3 Prelic-style generator and D4 size conditions (DECISIONS.md N10)."""
import hashlib

import numpy as np
import pytest

from bench import metrics as M
from bench import synthetic as S

# sha256(data bytes + repr(planted))[:16] of the E1 generators, recorded before the D4 refactor
E1_HASHES = {
    ("S1", 0): "59df174a6296c860", ("S1", 7): "c639108677a26334",
    ("S5", 0): "5b195d19ecd2b04f", ("S5", 7): "4410a1a099d3bfbc",
    ("S7", 0): "ce912c221628af13", ("S7", 7): "571f216a0873892c",
    ("S8", 0): "15de7118c1378334", ("S8", 7): "a266e201af6f7130",
    ("S10_c0.80", 0): "05be0e44a0413def", ("S10_c0.80", 7): "e8581d069b3765c6",
    ("S11", 0): "d45723c57436663a", ("S11", 7): "8d61118322e1b9f2",
}


@pytest.mark.parametrize("key", sorted(E1_HASHES))
def test_default_shape_unchanged(key):
    d, p, _ = S.SCENARIOS[key[0]](key[1])
    assert hashlib.sha256(d.tobytes() + repr(p).encode()).hexdigest()[:16] == E1_HASHES[key]


# ---------- D4 ----------
@pytest.mark.parametrize("name", S.D4_BASE)
def test_d4_shapes_and_sizes(name):
    small, ps, _ = S.SCENARIOS[name](3)
    big, pb, meta = S.D4_SCENARIOS[f"{name}_big"](3)
    assert small.shape == (300, 40) and big.shape == S.BIG_SHAPE
    assert meta["name"] == f"{name}_big"
    assert len(pb) == len(ps)
    for (rs, cs), (rb, cb) in zip(ps, pb):
        assert len(rb) == round(len(rs) * 1000 / 300) and len(cb) == round(len(cs) * 100 / 40)
        assert 0 <= min(rb) and max(rb) < 1000 and 0 <= min(cb) and max(cb) < 100
        assert len(set(rb)) == len(rb) and len(set(cb)) == len(cb)
    big2, pb2, _ = S.D4_SCENARIOS[f"{name}_big"](3)
    assert np.array_equal(big, big2) and pb == pb2
    assert not np.array_equal(big, S.D4_SCENARIOS[f"{name}_big"](4)[0])


def test_d4_structure_kept():
    _, p5, _ = S.D4_SCENARIOS["S5_big"](0)
    assert set(p5[2][0]) & set(p5[3][0]) and set(p5[2][1]) & set(p5[3][1])   # S5 overlap kept
    _, p7, _ = S.D4_SCENARIOS["S7_big"](0)
    assert all(c == p7[0][1] for _, c in p7)                                  # S7 clones share columns
    _, p11, _ = S.D4_SCENARIOS["S11_big"](0)
    assert set(p11[1][0]) <= set(p11[0][0]) and set(p11[1][1]) <= set(p11[0][1])  # S11 nested
    d10, p10, _ = S.D4_SCENARIOS["S10_c0.80_big"](0)
    assert p10[0][1] == p10[1][1] and not set(p10[0][0]) & set(p10[1][0])


# ---------- D3 ----------
def blocks(planted):
    return [(set(r), set(c)) for r, c in planted]


@pytest.mark.parametrize("kind", S.PRELIC_KINDS)
def test_d3_noise_series_layout(kind):
    for sd in S.PRELIC_NOISE:
        d, p, meta = S.D3_SCENARIOS[f"P_{kind}_n{sd:.2f}"](1)
        assert d.shape == (100, 100) and len(p) == 10
        assert meta["kind"] == kind and meta["noise"] == sd and meta["overlap"] == 0
        for k, (r, c) in enumerate(p):
            assert r == list(range(10 * k, 10 * k + 10)) and c == r


def test_d3_values_noise_free():
    d, p, _ = S.prelic(0, "constant")
    mask = np.zeros(d.shape, bool)
    for r, c in p:
        mask[np.ix_(r, c)] = True
    assert np.all(d[mask] == 1.0) and np.all(d[~mask] == 0.0)
    assert np.array_equal(d, S.prelic(5, "constant")[0])        # only noise depends on the seed
    a, pa, _ = S.prelic(0, "additive")
    assert np.all(a[~mask] == 0.0)
    for r, c in pa:
        assert M.msr(a[np.ix_(r, c)]) < 1e-20                   # additive: a_i + b_j
    assert not np.array_equal(a, S.prelic(5, "additive")[0])


def test_d3_noise_level():
    clean, _, _ = S.prelic(2, "constant")
    noisy, _, _ = S.prelic(2, "constant", noise=0.2)
    assert abs(np.std(noisy - clean) - 0.2) < 0.01
    assert np.array_equal(noisy, S.prelic(2, "constant", noise=0.2)[0])
    assert not np.array_equal(noisy, S.prelic(3, "constant", noise=0.2)[0])


@pytest.mark.parametrize("d", S.PRELIC_OVERLAP)
def test_d3_overlap_series(d):
    data, p, meta = S.D3_SCENARIOS[f"P_constant_o{d:02d}"](0)
    assert data.shape == (100, 100) and len(p) == 10 and meta["noise"] == 0.0 and meta["overlap"] == d
    b = blocks(p)
    for k in range(9):
        assert len(b[k][0] & b[k + 1][0]) == d and len(b[k][1] & b[k + 1][1]) == d
        assert len(b[k][0]) == 10 and len(b[k][1]) == 10
    count = np.zeros(data.shape)
    for r, c in p:
        count[np.ix_(r, c)] += 1
    assert np.array_equal(data, count)                           # contributions add


def test_d3_bad_input():
    with pytest.raises(ValueError):
        S.prelic(0, "scale")
    with pytest.raises(ValueError):
        S.prelic(0, "constant", overlap=11)

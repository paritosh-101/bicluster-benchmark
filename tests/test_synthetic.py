import numpy as np
import pytest

from bench.synthetic import SCENARIOS, GROUND_TRUTH

OVERLAP_OK = {"S5", "S11"}


@pytest.mark.parametrize("name", sorted(SCENARIOS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scenario(name, seed):
    data, planted, meta = SCENARIOS[name](seed)
    n, m = data.shape
    assert (n, m) == ((3000, 100) if name == "S13" else (300, 40))
    assert np.all(np.isfinite(data))
    assert meta["name"] == name
    cnt = np.zeros((n, m), dtype=int)
    for rows, cols in planted:
        assert len(set(rows)) == len(rows) and len(set(cols)) == len(cols)
        assert 0 <= min(rows) and max(rows) < n and 0 <= min(cols) and max(cols) < m
        cnt[np.ix_(rows, cols)] += 1
    if name not in OVERLAP_OK:
        assert cnt.max() <= 1, "unintended overlap"
    else:
        assert cnt.max() == 2
    data2, planted2, _ = SCENARIOS[name](seed)
    assert np.array_equal(data, data2) and planted == planted2
    if seed == 0:
        d1 = SCENARIOS[name](1)[0]
        assert not np.array_equal(data, d1)


def test_expected_counts():
    k = {"S1": 4, "S2": 4, "S3": 4, "S3b": 4, "S4": 4, "S5": 4, "S6": 4, "S7": 4, "S8": 5,
         "S9": 10, "S9a": 8, "S9b": 3, "S11": 2, "S12": 0, "S13": 10}
    for name, kk in k.items():
        assert len(SCENARIOS[name](0)[1]) == kk, name
    for c in (0.0, 0.5, 0.8, 0.95, 1.0):
        _, planted, meta = SCENARIOS[f"S10_c{c:.2f}"](0)
        assert meta["c"] == c and len(planted) == 2
        assert planted[0][1] == planted[1][1] and not set(planted[0][0]) & set(planted[1][0])


def test_s3b_has_negative_rows():
    data, planted, meta = SCENARIOS["S3b"](0)
    assert all(0.25 <= f <= 0.35 for f in meta["neg_fraction"])


def test_s11_nested():
    _, (outer, inner), _ = SCENARIOS["S11"](0)
    assert (len(outer[0]), len(outer[1]), len(inner[0]), len(inner[1])) == (60, 15, 20, 6)
    assert set(inner[0]) <= set(outer[0]) and set(inner[1]) <= set(outer[1])


def test_s10_pattern_similarity():
    """Column patterns of the two biclusters correlate more as c grows (c = 1 identical)."""
    corr = []
    for c in (0.0, 1.0):
        data, planted, _ = SCENARIOS[f"S10_c{c:.2f}"](3)
        p = [data[np.ix_(r, cc)].mean(axis=0) for r, cc in planted]
        corr.append(np.corrcoef(p[0], p[1])[0, 1])
    assert corr[1] > 0.99 and corr[0] < corr[1]


def test_ground_truth_list():
    assert "S12" not in GROUND_TRUTH and "S13" not in GROUND_TRUTH
    assert "S9a" not in GROUND_TRUTH and "S9b" not in GROUND_TRUTH
    assert {"S1", "S3b", "S9", "S11", "S10_c0.95"} <= set(GROUND_TRUTH)

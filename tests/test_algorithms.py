import numpy as np
import pytest

from bench import algorithms as A
from bench.synthetic import SCENARIOS

KEYS = {"biclusters", "K_requested", "K_returned", "error", "seconds"}


@pytest.fixture(scope="module")
def small():
    data, _, _ = SCENARIOS["S1"](0)
    return data[:120, :20]


@pytest.mark.parametrize("name", A.PYTHON_ALGOS)
def test_python_algorithm_interface(name, small):
    cfg = next(c for n, c in A.config_grid(4) if n == name)
    if name == "LAS":
        cfg = dict(cfg, randomized_searches=20)  # keep the test fast
    x = small[:50, :10] if name == "BCCA" else small  # BCCA is O(n^2) in rows
    r = A.run(name, x, cfg, seed=0)
    assert set(r) >= KEYS
    assert r["error"] is None, r["error"]
    assert r["K_returned"] == len(r["biclusters"])
    for rows, cols in r["biclusters"]:  # empty biclusters are kept (counted, invalid)
        assert all(isinstance(i, int) for i in rows + cols)
        assert all(0 <= i < x.shape[0] for i in rows)
        assert all(0 <= j < x.shape[1] for j in cols)


def test_same_seed_same_output(small):
    cfg = {"K": 3, "randomized_searches": 10}
    assert A.run("LAS", small, cfg, 1)["biclusters"] == A.run("LAS", small, cfg, 1)["biclusters"]


def test_errors_are_recorded_not_raised(small):
    r = A.run("CCA", small, {"K": 3, "msr_factor": "bad"}, 0)
    assert r["error"] and r["biclusters"] == [] and r["K_returned"] == 0


def test_spectral_biclustering_returns_all_blocks(small):
    r = A.run("SpectralBiclustering", small, {"K": 3}, 0)
    assert r["K_returned"] == 9
    rows_seen = {tuple(b[0]) for b in r["biclusters"]}
    assert len(rows_seen) == 3  # F6: blocks must not all share one row cluster


def test_binarise_rule():
    x = np.array([[0.0, 0.0, 0.0, 10.0], [2.0, 2.0, 2.0, 2.0]])  # second row: sd 0, nothing is above
    b = A.binarise(x)
    assert b.tolist() == [[False, False, False, True], [False, False, False, False]]


def test_discretise_levels():
    d = A.discretise(np.linspace(-1, 1, 50).reshape(5, 10))
    assert d.min() == 0 and d.max() == 9 and d.dtype.kind == "i"

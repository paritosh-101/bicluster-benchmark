"""S1.2 check (replaces the WSL smoke test): QUBIC and BiMax run natively from ROOT/bin through
algorithms.run on a 60x12 matrix with one planted 15x5 block, without error."""
import numpy as np
import pytest

from bench import algorithms


def _smoke_matrix():
    rng = np.random.default_rng(0)
    data = rng.normal(size=(60, 12))
    data[:15, :5] = 3.0 + rng.normal(scale=0.05, size=(15, 5))  # constant-ish up-regulated block
    return data


@pytest.mark.parametrize("name,cfg", [("QUBIC", {"K": 3, "consistency": 0.95}), ("BiMax", {"K": 3})])
def test_binary_runs_natively(name, cfg):
    res = algorithms.run(name, _smoke_matrix(), cfg, seed=0)
    assert res["error"] is None, res["error"]
    assert 1 <= res["K_returned"] <= 3
    for rows, cols in res["biclusters"]:
        assert all(0 <= i < 60 for i in rows) and all(0 <= j < 12 for j in cols)

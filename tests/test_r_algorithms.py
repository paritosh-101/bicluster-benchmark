"""S1.5 check: each R method runs once on the 60x12 smoke matrix with one planted 15x5 block, and its
solution parses into the common format. Also: a timeout is recorded as an error, not an empty solution."""
import os

import pytest

from bench import r_algorithms as RA
from test_binary_smoke import _smoke_matrix

pytestmark = pytest.mark.skipif(not os.path.exists(RA.RSCRIPT), reason="conda env bmc_r missing")


@pytest.mark.parametrize("name", RA.R_ALGOS)
def test_r_method_runs_and_parses(name):
    res = RA.run(name, _smoke_matrix(), {"K": 3}, seed=0)
    assert res["error"] is None, res["error"]
    assert res["K_returned"] == len(res["biclusters"])
    for rows, cols in res["biclusters"]:
        assert all(isinstance(i, int) and 0 <= i < 60 for i in rows)
        assert all(isinstance(j, int) and 0 <= j < 12 for j in cols)


def test_timeout_is_recorded():
    res = RA.run("ISA", _smoke_matrix(), {"K": 3}, seed=0, timeout=0.01)
    assert res["error"] == "timeout after 0.01 s" and res["biclusters"] == []

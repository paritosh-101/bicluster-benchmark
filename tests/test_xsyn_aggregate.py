"""Session 4: confirmatory tests (PREREG 7) and A4 (PREREG 8) in experiments/xsyn/aggregate.py."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import wilcoxon

from experiments.xsyn import aggregate as G


def _ps(rho_a, rho_b):
    n = len(rho_a)
    rows = []
    for i in range(n):
        for idx, r in (("avg_ve", rho_a[i]), ("nve_ratio_of_sums", rho_b[i])):
            rows.append({"subset": "algorithm", "set": f"S{i % 5}__s{20 + i // 5}", "scenario": f"S{i % 5}",
                         "seed": 20 + i // 5, "index": idx, "rho_ce": r, "rho_prelic_f": r, "rho_csi": r})
    return pd.DataFrame(rows)


def test_holm():
    assert np.allclose(G.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(G.holm([0.5, 0.9]), [1.0, 1.0])


def test_paired_drops_nan_and_matches_scipy():
    rng = np.random.default_rng(1)
    b = rng.uniform(-1, 1, 20)
    a = b + rng.uniform(0.05, 0.2, 20)
    a[3] = np.nan
    r = G.paired(_ps(a, b), "avg_ve", "nve_ratio_of_sums", "greater")
    d = (a - b)[~np.isnan(a)]
    assert r["n_sets"] == 19 and r["n_dropped"] == 1
    assert r["p"] == pytest.approx(wilcoxon(d, alternative="greater").pvalue)
    assert r["mean_diff"] == pytest.approx(d.mean()) and r["median_diff"] == pytest.approx(np.median(d))
    assert r["ci_lo"] < r["mean_diff"] < r["ci_hi"]


def test_one_sample():
    a = -np.linspace(0.1, 0.5, 10)
    r = G.paired(_ps(a, a), "avg_ve", None, "less")
    assert r["n_sets"] == 10 and r["p"] == pytest.approx(wilcoxon(a, alternative="less").pvalue)


def test_hypotheses_on_d2():
    df = G.load_cond("D2")
    h = G.hypotheses(G.per_set(df))
    ce = h[h.external == "ce"]
    assert list(ce[ce.family == "H"].test) == ["H1", "H2", "H3", "H4", "H5"]
    f = ce[ce.family == "F"]
    assert len(f) == 8 and (f.p_holm >= f.p - 1e-15).all()
    assert len(ce[ce.family == "A4"]) == 5
    assert ((ce.n_sets + ce.n_dropped) == 320).all()
    assert set(h.external) == {"ce", "prelic_f", "csi"}

"""Session 5: D5 yeast runs and A5 GO enrichment (experiments/xyeast, PREREG 3, 4 and 8 A5)."""
import math

import numpy as np
import pytest
from scipy import sparse
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

from experiments.xyeast import common as Y
from experiments.xyeast import enrich as E
from bench.io import atomic_write_json


def test_datasets_and_loader():
    assert len(Y.DATASETS) == 17 and Y.DATASETS[0] == "01_alpha_factor"
    data, orfs = Y.load("06_1M_sorbitol")
    assert data.shape == (1030, 7) and data.dtype == np.float64 and len(orfs) == 1030
    assert not np.isnan(data).any() and orfs[0] == orfs[0].strip()


def test_units_of_a_dataset():
    units = Y.algo_units("06_1M_sorbitol")
    assert len({u for u, *_ in units}) == len(units) == 173
    seeds = {}
    for uid, name, cfg, seed in units:
        seeds.setdefault(name, set()).add(seed)
        assert uid.endswith(f"__s{seed}") and uid.startswith("06_1M_sorbitol__")
    for n in ("QUBIC", "BiMax", "UniBic"):
        assert seeds[n] == {0}
    for n in ("CCA", "LAS", "Plaid", "xMOTIFs", "SpectralBiclustering", "SpectralCoclustering",
              "ISA", "FABIA", "BCPlaid"):
        assert seeds[n] == {0, 1, 2}
    assert sorted(c["K"] for _, n, c, s in units if n == "LAS" and s == 0) == Y.KS
    assert [c for _, n, c, _ in units if n == "ISA"] == [{}, {}, {}]


def test_run_unit_and_records(tmp_path):
    uid, name, cfg, seed = next(u for u in Y.algo_units("06_1M_sorbitol") if u[1] == "BiMax")
    p = str(tmp_path / (uid + ".json"))
    Y.run_unit((uid, name, cfg, seed, p))
    failed = dict(unit="06_1M_sorbitol__CCA__0__s1", name="CCA", config={"K": 3}, K_requested=3,
                  K_returned=0, biclusters=[], seconds=600.0, error="timeout",
                  data_sum=float(Y.load("06_1M_sorbitol")[0].sum()))
    q = str(tmp_path / "failed.json")
    atomic_write_json(q, failed)
    recs = Y.set_records("06_1M_sorbitol", [p, q])
    assert [r["cand"] for r in recs] == [uid.split("__", 1)[1], "CCA__0__s1"]
    assert recs[0]["seed"] == 0 and recs[0]["error"] is None and not math.isnan(recs[0]["random"])
    assert all(math.isnan(recs[1][k]) for k in Y.INDEX_KEYS)
    failed["data_sum"] += 1.0
    atomic_write_json(q, failed)
    with pytest.raises(ValueError):
        Y.set_records("06_1M_sorbitol", [q])


def test_hypergeom_and_bh_match_references():
    rng = np.random.default_rng(1)
    T = sparse.csr_matrix(rng.random((40, 300)) < 0.05)
    sets = [rng.choice(300, size=n, replace=False) for n in (5, 20, 60)]
    p = E.pvalues(T, sets)
    for j, s in enumerate(sets):
        for t in range(0, 40, 7):
            k, K = int(T[t, s].sum()), int(T[t].sum())
            table = [[k, len(s) - k], [K - k, 300 - K - len(s) + k]]
            assert p[t, j] == pytest.approx(fisher_exact(table, alternative="greater")[1], rel=1e-9)
        assert np.allclose(E.bh(p)[:, j], multipletests(p[:, j], method="fdr_bh")[1])


def test_enriched_detects_planted_term():
    T = np.zeros((3, 100), bool)
    T[0, :20] = True                 # planted term
    T[1, ::2] = True                 # 50 genes, unrelated
    T[2, 90:] = True
    T = sparse.csr_matrix(T)
    hit = E.enriched(T, [np.arange(10), np.arange(40, 50)])
    assert hit.tolist() == [True, False]


def test_go_annotations_propagate_and_filter():
    orfs = ["YAL003W", "YNOTAGENE"]
    ann = E.bp_annotations(orfs)
    assert ann["YNOTAGENE"] == set()
    assert "GO:0006414" in ann["YAL003W"]          # translational elongation (direct, EFB1)
    assert "GO:0008150" in ann["YAL003W"]          # propagated up to the BP root
    terms, T = E.term_matrix(orfs, ann, lo=1, hi=500)
    assert T.shape == (len(terms), 2) and "GO:0008150" in terms and T[:, 1].sum() == 0
    assert E.term_matrix(orfs, ann, lo=5, hi=500)[1].shape[0] == 0   # PREREG: 5 to 500 genes


def test_aggregate_per_dataset_and_records():
    import pandas as pd
    from experiments.d1x.aggregate import INDICES
    from experiments.xyeast import aggregate as G
    n = 6
    df = pd.DataFrame({k: np.linspace(0, 1, n) for k in INDICES})
    df["mean_area"] = [1, 2, 3, 4, 5, 5]          # higher better, tie at the top
    df["avg_ve"] = [np.nan, 5, 4, 3, 2, 1]        # lower better, NaN ranked worst
    df["go_score"] = [0.0, 0.1, 0.2, 0.3, 0.4, 0.6]
    df["go_base"], df["set"], df["go_excess"] = 0.0, "d", df.go_score
    df.loc[n] = df.loc[0]
    df.loc[n, "go_score"] = np.nan                # no valid bicluster: not an A5 candidate
    p = G.per_dataset(df).set_index("index")
    assert p.loc["mean_area", "n_cands"] == n
    assert p.loc["mean_area", "sel_score"] == pytest.approx(0.5) and p.loc["mean_area", "sel_n_tied"] == 2
    assert p.loc["avg_ve", "rho"] == pytest.approx(1.0) and p.loc["avg_ve", "sel_score"] == 0.6
    with pytest.raises(ValueError):
        G.records(["xy_mpilot"])  # covers one data set, not 17


def test_size_binned_rho():
    import pandas as pd
    from experiments.d1x.aggregate import INDICES
    from experiments.xyeast import aggregate as G
    n = 15
    area = np.arange(n, dtype=float)
    df = pd.DataFrame({k: np.zeros(n) for k in INDICES})
    df["mean_area"] = area
    # GO score rises with size across bins but falls with size inside each bin
    df["go_score"] = np.repeat([0.0, 0.4, 0.8], 5) + np.tile([0.3, 0.2, 0.1, 0.05, 0.0], 3)
    df["avg_acv"] = -np.tile(np.arange(5.0), 3)   # higher better: tracks GO score inside each bin
    df["set"] = "d"
    b = G.size_binned(df).set_index("index")
    assert b.loc["avg_acv", "n_bins"] == 3
    assert b.loc["avg_acv", "rho_size"] == pytest.approx(1.0)
    assert b.loc["mean_area", "rho_size"] == pytest.approx(-1.0)
    assert np.isnan(b.loc["asr", "rho_size"])     # constant index: rho undefined in every bin
    assert G.size_binned(df.iloc[:12]).set_index("index").loc["avg_acv", "n_bins"] == 0  # bins of 4 < 5

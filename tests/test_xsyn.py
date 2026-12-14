"""Session 3: confirmatory synthetic experiment code (experiments/xsyn, PREREG Sections 2 to 6)."""
import math
import os

import numpy as np
import pytest

from experiments.e1 import common as C
from experiments.xsyn import common as X
from bench import metrics as M
from bench.io import atomic_write_json


def test_sets_match_prereg():
    d2, d3, d4 = (X.sets(c) for c in ("D2", "D3", "D4"))
    assert len(d2) == 320 and len(d3) == 220 and len(d4) == 60
    assert {s for _, s in d2} == set(range(20, 40))
    assert {s for _, s in d3} == {s for _, s in d4} == set(range(20, 30))
    assert not any(sc.endswith("_o10") for sc, _ in d3)
    assert {sc for sc, _ in d3 if "_o" in sc} == {f"P_{k}_o{d:02d}" for k in ("constant", "additive")
                                                   for d in (0, 2, 4, 6, 8)}
    assert len({sc for sc, _ in d4}) == 6


def test_units_of_a_set():
    sid = C.set_id("P_additive_n0.10", 20)
    k_star = X.k_star(sid)
    assert k_star == 10
    units = X.algo_units(sid, k_star)
    assert len({u for u, _, _ in units}) == len(units) == 11 * 3 + 3 * 3 + 1
    isa = [c for _, n, c in units if n == "ISA"]
    assert isa == [{}]
    for n in ("FABIA", "BCPlaid", "UniBic", "LAS", "xMOTIFs"):
        assert sorted(c["K"] for _, m, c in units if m == n) == [8, 10, 12]
    # Python and binary units keep the E1 unit ids
    assert [u for u, _, _ in units[:33]] == [u for side in ("python", "wsl")
                                             for u, _, _ in C.algo_units(sid, k_star, side)]


def test_k_grid_drops_k_below_2():
    sid = C.set_id("S11", 20)  # K* = 2
    assert sorted({c.get("K") for _, n, c in X.algo_units(sid, X.k_star(sid)) if n != "ISA"}) == [2, 4]


def test_run_unit_writes_solution(tmp_path):
    sid = C.set_id("P_constant_n0.05", 20)
    path = str(tmp_path / "u.json")
    uid, k_ret, sec, err = X.run_unit((f"{sid}__SpectralCoclustering__7", "SpectralCoclustering",
                                       {"K": 10}, path))
    u = __import__("json").load(open(path))
    assert not err and u["error"] is None and k_ret == u["K_returned"] == 10
    assert u["set"] == sid and abs(u["data_sum"] - float(np.sum(X.generate(sid)[0]))) < 1e-9


def _fake_algo_run(tmp_path, sid, error_uid=None):
    data = X.generate(sid)[0]
    for uid, name, cfg in X.algo_units(sid, X.k_star(sid)):
        err = "timeout after 600 s" if uid == error_uid else None
        atomic_write_json(str(tmp_path / "units" / (uid + ".json")),
                          {"unit": uid, "set": sid, "name": name, "config": cfg, "K_requested": cfg.get("K"),
                           "K_returned": 0 if err else 2, "error": err, "seconds": 1.0,
                           "biclusters": [] if err else [[[0, 1, 2, 3], [0, 1, 2]], [[5, 6, 7], [4, 5, 6, 7]]],
                           "data_sum": float(np.sum(data))})


def test_set_records(tmp_path):
    sid = C.set_id("S11", 21)
    units = X.algo_units(sid, X.k_star(sid))
    bad = units[3][0]
    _fake_algo_run(tmp_path, sid, error_uid=bad)
    found = X.find_units([str(tmp_path)])
    recs, sols = X.set_records(sid, [found[u] for u, _, _ in units])
    assert len(recs) == 1 + 24 + len(units) and len(sols) == 25
    keys = set(C.indices(np.zeros((5, 5)), [])) | {"avg_smsr", "avg_var", "avg_acv", "avg_aspr", "ovl",
                                                   "mean_area", "random", "ce", "prelic_f", "csi"}
    for r in recs:
        assert keys <= set(r)
        assert r["random"] == M.random_index(f"{sid}|{r['source']}|{r['cand']}") or r.get("error")
    by = {(r["source"], r["cand"]): r for r in recs}
    assert by[("truth", "truth")]["ce"] == pytest.approx(1.0)
    e = by[("algorithm", bad.split("__", 2)[2])]
    assert e["error"] == "timeout after 600 s"
    for k in X.INDEX_KEYS:  # PREREG 4: a failed call is kept with all indices NaN
        assert math.isnan(e[k]), k
    assert e["ce"] == 0.0


def test_missing_unit_or_wrong_data_fails(tmp_path):
    sid = C.set_id("S11", 22)
    _fake_algo_run(tmp_path, sid)
    units = X.algo_units(sid, X.k_star(sid))
    found = X.find_units([str(tmp_path)])
    os.remove(found[units[0][0]])
    with pytest.raises(RuntimeError):
        X.expected_paths([sid], X.find_units([str(tmp_path)]))
    p = found[units[1][0]]
    u = __import__("json").load(open(p))
    atomic_write_json(p, dict(u, data_sum=u["data_sum"] + 1.0))
    with pytest.raises(ValueError):
        X.set_records(sid, [p])

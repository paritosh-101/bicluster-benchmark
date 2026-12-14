"""Uniform algorithm wrappers (PLAN.md P2.1).

run(name, data, config, seed) -> {"biclusters": [(rows, cols), ...], "K_requested", "K_returned",
"error": None or str, "seconds"}. Exceptions are caught and recorded, never hidden.
Each call runs in a forked child with its own process group and a wall-clock timeout (TIMEOUT, PREREG 4
and 9.7); on timeout the whole group (including any binary it started) is killed and the call is a
recorded failure ("error" set, no biclusters).
QUBIC, BiMax and RInClose call the Linux binaries in ROOT/bin (native on this machine; RInClose has no binary here).
"""
import os
import pickle
import random
import select
import signal
import time
import traceback

import numpy as np

PYTHON_ALGOS = ["CCA", "LAS", "Plaid", "BCCA", "xMOTIFs", "SpectralBiclustering", "SpectralCoclustering"]
WSL_ALGOS = ["QUBIC", "BiMax", "RInClose"]
RINCLOSE_TIMEOUT = 300
TIMEOUT = 600  # seconds per call (Decision B11, PREREG 4)


def binarise(x):
    """BiMax input (pre-declared): 1 if x_ij > row mean + 1 row sd (ddof 0), else 0."""
    return x > x.mean(axis=1, keepdims=True) + x.std(axis=1, keepdims=True)


def discretise(x, levels=10):
    """xMOTIFs input (pre-declared): equal-width levels over the whole matrix's range, 0..levels-1
    (as R biclust::discretize(nof=10, quant=FALSE))."""
    edges = np.linspace(x.min(), x.max(), levels + 1)[1:-1]
    return np.digitize(x, edges).astype(int)


def _cca(data, cfg, seed):
    from .third_party.cca import ChengChurchAlgorithm
    est = ((data.max() - data.min()) ** 2 / 12) * 0.005  # biclustlib's "estimate"
    return ChengChurchAlgorithm(num_biclusters=cfg["K"], msr_threshold=cfg.get("msr_factor", 1.0) * est).run(data)


def _las(data, cfg, seed):
    from .third_party.las import LargeAverageSubmatrices
    return LargeAverageSubmatrices(num_biclusters=cfg["K"],
                                   randomized_searches=cfg.get("randomized_searches", 1000)).run(data)


def _plaid(data, cfg, seed):
    from .third_party.plaid import Plaid
    return Plaid(num_biclusters=cfg["K"]).run(data)


def _bcca(data, cfg, seed):
    from .third_party.bcca import BiCorrelationClusteringAlgorithm
    return BiCorrelationClusteringAlgorithm(correlation_threshold=cfg["correlation_threshold"]).run(data)


def _xmotifs(data, cfg, seed):
    from .third_party.xmotifs import ConservedGeneExpressionMotifs
    return ConservedGeneExpressionMotifs(num_biclusters=cfg["K"]).run(discretise(data))


def _spectral_bi(data, cfg, seed):
    from sklearn.cluster import SpectralBiclustering
    m = SpectralBiclustering(n_clusters=cfg["K"], random_state=seed).fit(data)
    # all r*c checkerboard blocks (F6: never take only the first K entries)
    return [(np.nonzero(r)[0], np.nonzero(c)[0]) for r, c in zip(m.rows_, m.columns_)]


def _spectral_co(data, cfg, seed):
    from sklearn.cluster import SpectralCoclustering
    m = SpectralCoclustering(n_clusters=cfg["K"], random_state=seed).fit(data)
    return [(np.nonzero(r)[0], np.nonzero(c)[0]) for r, c in zip(m.rows_, m.columns_)]


def _qubic(data, cfg, seed):
    from .third_party.linux_wrappers.qubic import QualitativeBiclustering
    return QualitativeBiclustering(num_biclusters=cfg["K"], consistency=cfg.get("consistency", 0.95)).run(data)


def _bimax(data, cfg, seed):
    from .third_party.linux_wrappers.bimax import BinaryInclusionMaximalBiclusteringAlgorithm
    return BinaryInclusionMaximalBiclusteringAlgorithm(num_biclusters=cfg["K"], min_rows=3, min_cols=3).run(
        binarise(data))


def _rinclose(data, cfg, seed):
    from .third_party.linux_wrappers.rinclose import RInClose
    algo = RInClose(min_rows=3, min_cols=3, noise_tol=0.1)
    algo.timeout = RINCLOSE_TIMEOUT
    return algo.run(data)


_FUNCS = {"CCA": _cca, "LAS": _las, "Plaid": _plaid, "BCCA": _bcca, "xMOTIFs": _xmotifs,
          "SpectralBiclustering": _spectral_bi, "SpectralCoclustering": _spectral_co,
          "QUBIC": _qubic, "BiMax": _bimax, "RInClose": _rinclose}


def _as_lists(sol):
    bics = sol.biclusters if hasattr(sol, "biclusters") else sol
    out = []
    for b in bics:
        r, c = (b.rows, b.cols) if hasattr(b, "rows") else b
        out.append((sorted(int(i) for i in r), sorted(int(j) for j in c)))
    return out


def _run_inline(name, data, config, seed):
    random.seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()
    res = {"biclusters": [], "K_requested": config.get("K"), "K_returned": 0, "error": None}
    try:
        bics = _as_lists(_FUNCS[name](np.asarray(data, dtype=np.float64), config, seed))
        if name == "RInClose":  # enumerative: keep the K largest by area, record the total
            res["n_found"] = len(bics)
            bics = sorted(bics, key=lambda b: -len(b[0]) * len(b[1]))[:config["K"]]
        res["biclusters"] = bics
        res["K_returned"] = len(bics)
    except Exception:
        res["error"] = traceback.format_exc(limit=3)[-1500:]
    res["seconds"] = time.perf_counter() - t0
    return res


def run(name, data, config, seed, timeout=TIMEOUT):
    """_run_inline in a forked child (own process group), result returned through a pipe.

    A raw fork works inside daemonic mp.Pool workers, where multiprocessing children are not allowed.
    """
    t0 = time.perf_counter()
    rfd, wfd = os.pipe()
    pid = os.fork()
    if pid == 0:  # child
        os.close(rfd)
        try:
            os.setpgid(0, 0)
            with os.fdopen(wfd, "wb") as f:
                f.write(pickle.dumps(_run_inline(name, data, config, seed)))
        finally:
            os._exit(0)
    os.close(wfd)
    try:
        os.setpgid(pid, pid)  # also set here, so the group exists before any timeout kill
    except OSError:
        pass  # the child already set it, or already exited
    chunks, timed_out = [], False
    with os.fdopen(rfd, "rb") as f:
        while True:
            left = t0 + timeout - time.perf_counter()
            if left <= 0 or not select.select([f], [], [], left)[0]:
                timed_out = True
                break
            chunk = os.read(f.fileno(), 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
    if timed_out:
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    _, status = os.waitpid(pid, 0)
    if timed_out or not chunks:
        res = {"biclusters": [], "K_requested": config.get("K"), "K_returned": 0,
               "error": f"timeout after {timeout} s" if timed_out else
               f"worker died without a result (wait status {status}, exit {os.waitstatus_to_exitcode(status)})"}
    else:
        res = pickle.loads(b"".join(chunks))
    res["seconds"] = time.perf_counter() - t0
    return res


def config_grid(k_star, ks=None):
    """List of (name, config). ks: K values for algorithms that take K (default [k_star])."""
    ks = ks or [k_star]
    grid = []
    for k in ks:
        grid += [("CCA", {"K": k, "msr_factor": f}) for f in (1.0, 0.5, 2.0)]
        grid += [(n, {"K": k}) for n in ("LAS", "Plaid", "xMOTIFs", "SpectralBiclustering",
                                         "SpectralCoclustering", "BiMax", "RInClose")]
        grid += [("QUBIC", {"K": k, "consistency": c}) for c in (0.95, 0.85)]
    grid += [("BCCA", {"correlation_threshold": t}) for t in (0.8, 0.9)]
    return grid

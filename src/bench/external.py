"""External scores against a reference (planted) solution, all oriented higher = better (PLAN P2.5).

CE (Horta and Campello similarity form), Prelic relevance, recovery and F (harmonic mean), CSI.
Built on the copied biclustlib evaluation code (third_party/evaluation), except CSI, which uses
csi_fast (exact; equal to biclustlib's csi in tests, but without the n m x n m co-association
matrix). An empty prediction scores 0.0 on every measure (biclustlib's convention; DECISIONS.md).
"""
import numpy as np

from .third_party.evaluation.prelic import prelic_recovery, prelic_relevance
from .third_party.evaluation.subspace import clustering_error
from .third_party.models import Bicluster, Biclustering


def _model(solution):
    return Biclustering([Bicluster(np.asarray(r, dtype=int), np.asarray(c, dtype=int)) for r, c in solution])


def _membership(solution, n, m):
    mem = np.zeros((n * m, len(solution)), dtype=bool)
    for k, (r, c) in enumerate(solution):
        mem[(np.asarray(r, dtype=int)[:, None] + np.asarray(c, dtype=int)[None, :] * n).ravel(), k] = True
    return mem


def csi_fast(pred, truth, shape):
    """CSI (Horta and Campello 2014) as biclustlib computes it, without building co-association matrices.

    Uncovered cells are singleton clusters. co(x, y) = number of clusters containing both cells,
    beta(x) = number of clusters containing x minus 1. Cells with the same (predicted, reference)
    membership are interchangeable, so sum_{x<y} min(coP, coR) is a sum over membership groups.
    """
    if not pred and not truth:
        return 1.0
    if not pred or not truth:
        return 0.0
    n, m = shape
    n_obj = n * m
    mp, mr = _membership(pred, n, m), _membership(truth, n, m)
    beta_p = np.maximum(mp.sum(1) - 1, 0)
    beta_r = np.maximum(mr.sum(1) - 1, 0)

    def upper_sum(sol):  # sum_{x<y} co(x, y) = sum_k (|B_k|^2 - |B_k|) / 2
        sizes = np.array([len(r) * len(c) for r, c in sol], dtype=np.int64)
        return int(np.sum(sizes * sizes - sizes) // 2)

    both = mp.any(1) & mr.any(1)  # min(coP, coR) = 0 unless both cells are covered by both
    sig, cnt = np.unique(np.hstack([mp[both], mr[both]]), axis=0, return_counts=True)
    sp, sr = sig[:, :len(pred)].astype(np.float64), sig[:, len(pred):].astype(np.float64)
    min_sum = 0.0
    for a in range(0, len(cnt), 2000):  # chunk rows to bound memory
        mins = np.minimum(sp[a:a + 2000] @ sp.T, sr[a:a + 2000] @ sr.T)
        min_sum += cnt[a:a + 2000] @ mins @ cnt
        min_sum -= np.sum(cnt[a:a + 2000] * np.diagonal(mins[:, a:a + 2000]))
    min_sum = int(round(min_sum)) // 2
    agreements = min_sum + int(np.minimum(beta_p, beta_r).sum()) * (n_obj - 1)
    disagreements = (upper_sum(pred) + upper_sum(truth) - 2 * min_sum
                     + int(np.abs(beta_p - beta_r).sum()) * (n_obj - 1))
    return agreements / (agreements + disagreements)


def scores(pred, truth, shape):
    """pred, truth: lists of (rows, cols); shape: (n_rows, n_cols) of the data matrix."""
    p, t = _model(pred), _model(truth)
    n, m = shape
    rel, rec = prelic_relevance(p, t), prelic_recovery(p, t)
    return {"ce": float(clustering_error(p, t, n, m)),
            "prelic_relevance": float(rel),
            "prelic_recovery": float(rec),
            "prelic_f": float(2 * rel * rec / (rel + rec)) if rel + rec > 0 else 0.0,
            "csi": float(csi_fast(pred, truth, shape))}

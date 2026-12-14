"""Controlled corruptions of the planted solution T (PLAN.md P2.4). Every corruption is seeded.

"Background" rows for bicluster k are rows i whose cells (i, J_k) lie in no planted bicluster
(i.e. i is not a row of any planted bicluster sharing a column with k); background columns
likewise. This is the cell-level reading of "rows outside all planted biclusters" (DECISIONS.md).
"""
import numpy as np

from . import metrics
from .validity import split_valid

SEVERITIES = (0.10, 0.25, 0.50)


def _bg_rows(truth, k, n):
    used = set()
    for r, c in truth:
        if set(c) & set(truth[k][1]):
            used |= set(r)
    return np.array(sorted(set(range(n)) - used))


def _bg_cols(truth, k, m):
    used = set()
    for r, c in truth:
        if set(r) & set(truth[k][0]):
            used |= set(c)
    return np.array(sorted(set(range(m)) - used))


def _pick(rng, pool, size):
    # DEV-3: if the background pool is smaller than asked, use all of it (only S4 seed 18 in E1)
    return rng.choice(pool, min(size, len(pool)), replace=False).tolist()


def _replace(rng, idx, frac, pool):
    n_rep = int(round(frac * len(idx)))
    keep = rng.choice(idx, len(idx) - n_rep, replace=False).tolist()
    return keep + _pick(rng, pool, n_rep)


def _shrink(rng, r, c, f):
    nr = max(min(3, len(r)), len(r) - int(round(f * len(r))))
    nc = max(min(3, len(c)), len(c) - int(round(f * len(c))))
    return rng.choice(r, nr, replace=False).tolist(), rng.choice(c, nc, replace=False).tolist()


def corrupt(name, truth, data, f, seed):
    """Return the corrupted solution as a list of (sorted rows, sorted cols)."""
    rng = np.random.default_rng(seed)
    n, m = data.shape
    k_t = len(truth)
    if name == "row_noise":
        out = [(_replace(rng, r, f, _bg_rows(truth, k, n)), c) for k, (r, c) in enumerate(truth)]
    elif name == "col_noise":
        out = [(r, _replace(rng, c, f, _bg_cols(truth, k, m))) for k, (r, c) in enumerate(truth)]
    elif name == "shrink":
        out = [_shrink(rng, r, c, f) for r, c in truth]
    elif name == "expand":
        out = [(list(r) + _pick(rng, _bg_rows(truth, k, n), int(round(f * len(r)))),
                list(c) + _pick(rng, _bg_cols(truth, k, m), int(round(f * len(c)))))
               for k, (r, c) in enumerate(truth)]
    elif name == "split":
        out = []
        for r, c in truth:
            p = rng.permutation(r).tolist()
            out += [(p[:len(p) // 2], c), (p[len(p) // 2:], c)]
    elif name == "merge":
        order = rng.permutation(k_t).tolist()
        out = [(list(set(truth[a][0]) | set(truth[b][0])), list(set(truth[a][1]) | set(truth[b][1])))
               for a, b in zip(order[0::2], order[1::2])]
        if k_t % 2:
            out.append(truth[order[-1]])
    elif name == "duplicate":
        out = list(truth)
        for k in rng.choice(k_t, min(k_t, max(1, int(round(f * k_t)))), replace=False):
            r, c = truth[k]
            out.append((_replace(rng, r, max(1, int(round(0.1 * len(r)))) / len(r), _bg_rows(truth, k, n)), c))
    elif name == "drop":
        n_drop = min(max(1, int(round(f * k_t))), k_t - 2)
        keep = sorted(rng.choice(k_t, k_t - n_drop, replace=False))
        out = [truth[k] for k in keep]
    elif name == "cherry_pick":
        valid, _ = split_valid(truth)
        ves = [metrics.ve(data[np.ix_(r, c)]) for r, c in valid]
        out = [_shrink(rng, *valid[k], f) for k in np.argsort(ves, kind="stable")[:2]]
    elif name == "random":
        out = [(rng.choice(n, len(r), replace=False).tolist(), rng.choice(m, len(c), replace=False).tolist())
               for r, c in truth]
    else:
        raise ValueError(f"unknown corruption {name}")
    return [(sorted(int(i) for i in r), sorted(int(j) for j in c)) for r, c in out]


# name -> takes a severity
CORRUPTIONS = {"row_noise": True, "col_noise": True, "shrink": True, "expand": True, "split": False,
               "merge": False, "duplicate": True, "drop": True, "cherry_pick": True, "random": False}


def all_corruptions(truth, data, seed):
    """[(name, f or None, solution)] for every corruption and severity (E1 candidates)."""
    out = []
    for i, (name, graded) in enumerate(CORRUPTIONS.items()):
        for j, f in enumerate(SEVERITIES if graded else [None]):
            out.append((name, f, corrupt(name, truth, data, f, seed=seed * 1000 + i * 10 + j)))
    return out

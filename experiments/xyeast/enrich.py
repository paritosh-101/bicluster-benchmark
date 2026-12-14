"""A5 GO biological process enrichment (PREREG 8 A5; DECISIONS N19).

goatools reads go-basic.obo; GAF lines of aspect P without a NOT qualifier give each ORF (GAF symbol or
synonym, as in map_check) its terms, propagated to every is_a ancestor (goatools `get_all_parents`).
Per data set: background = all genes of the data set; tested terms = BP terms with 5 to 500 background
genes. Per gene set: one-sided hypergeometric test (over-representation) per term, BH across the tested
terms; the set is enriched if any adjusted p <= 0.05. Solution score = fraction of valid biclusters
whose gene set is enriched; baseline = the same with 10 size-matched random gene sets per bicluster.
"""
import functools
import gzip
import os
import zlib

import numpy as np
from scipy import sparse
from scipy.stats import hypergeom

from experiments.e1.common import ROOT
from bench.validity import split_valid

OBO = os.path.join(ROOT, "data", "go", "go-basic.obo")
GAF = os.path.join(ROOT, "data", "go", "sgd.gaf.gz")
LO, HI, ALPHA, N_RANDOM = 5, 500, 0.05, 10


@functools.lru_cache(maxsize=1)
def _godag():
    from goatools.obo_parser import GODag
    return GODag(OBO, prt=None)


@functools.lru_cache(maxsize=1)
def _gaf_bp():
    """{name: set of direct BP GO ids} over GAF symbols and synonyms (NOT annotations skipped)."""
    out = {}
    with gzip.open(GAF, "rt") as fh:
        for line in fh:
            if line.startswith("!"):
                continue
            c = line.rstrip("\n").split("\t")
            if c[8] != "P" or "NOT" in c[3].split("|"):
                continue
            for name in {c[2]} | set(c[10].split("|")):
                out.setdefault(name, set()).add(c[4])
    return out


def bp_annotations(orfs):
    """{orf: set of BP GO ids, propagated over is_a}; terms missing from the DAG (obsolete) are dropped."""
    dag, gaf, ann = _godag(), _gaf_bp(), {}
    for o in orfs:
        terms = set()
        for go in gaf.get(o, ()):
            if go in dag:
                t = dag[go]  # alt ids resolve to the main term
                terms |= {t.id} | t.get_all_parents()
        ann[o] = {t for t in terms if dag[t].namespace == "biological_process"}
    return ann


def term_matrix(orfs, ann, lo=LO, hi=HI):
    """(terms, csr bool terms x genes) for the terms with lo..hi annotated genes among `orfs`."""
    counts = {}
    for o in orfs:
        for t in ann[o]:
            counts[t] = counts.get(t, 0) + 1
    terms = sorted(t for t, n in counts.items() if lo <= n <= hi)
    pos = {t: i for i, t in enumerate(terms)}
    ij = [(pos[t], g) for g, o in enumerate(orfs) for t in ann[o] if t in pos]
    r, c = (np.array(v, dtype=int) for v in zip(*ij)) if ij else (np.zeros(0, int), np.zeros(0, int))
    return terms, sparse.csr_matrix((np.ones(len(r), bool), (r, c)), shape=(len(terms), len(orfs)))


def pvalues(T, sets):
    """terms x sets one-sided hypergeometric p-values (P[X >= observed count])."""
    n_genes = T.shape[1]
    cols = np.concatenate([np.full(len(s), j) for j, s in enumerate(sets)])
    S = sparse.csr_matrix((np.ones(len(cols)), (np.concatenate(sets), cols)), shape=(n_genes, len(sets)))
    k = (T.astype(float) @ S).toarray()
    big_k = np.asarray(T.sum(axis=1), dtype=float)
    n = np.array([len(s) for s in sets], dtype=float)[None, :]
    return hypergeom.sf(k - 1, n_genes, big_k, n)


def bh(p):
    """Benjamini-Hochberg adjusted p-values, column by column."""
    m = p.shape[0]
    order = np.argsort(p, axis=0)
    ranked = np.take_along_axis(p, order, axis=0) * m / np.arange(1, m + 1)[:, None]
    adj = np.minimum(np.minimum.accumulate(ranked[::-1], axis=0)[::-1], 1.0)
    out = np.empty_like(adj)
    np.put_along_axis(out, order, adj, axis=0)
    return out


def enriched(T, sets, alpha=ALPHA):
    """Boolean per gene set: at least one tested term with BH-adjusted p <= alpha."""
    if T.shape[0] == 0 or not sets:
        return np.zeros(len(sets), bool)
    return (bh(pvalues(T, sets)) <= alpha).any(axis=0)


def solution_scores(T, sol, key):
    """(score, random baseline, n_valid); NaN scores if the solution has no valid bicluster."""
    valid = split_valid(sol)[0]
    if not valid:
        return float("nan"), float("nan"), 0
    rows = [np.asarray(r, dtype=int) for r, _ in valid]
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    rand = [rng.choice(T.shape[1], len(r), replace=False) for r in rows for _ in range(N_RANDOM)]
    hit = enriched(T, rows + rand)
    return float(hit[:len(rows)].mean()), float(hit[len(rows):].mean()), len(rows)

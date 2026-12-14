"""Internal validation indices for biclustering solutions (PLAN.md P1).

Orientation: rows = objects (genes), columns = features (conditions).
A solution is a list of biclusters (rows, cols) of index lists. Invalid biclusters (validity.py) are
excluded from every index. Undefined values are NaN, never a "perfect" score (PLAN.md 1.6).
"""
import time
import zlib

import numpy as np
from scipy.stats import rankdata

from .validity import split_valid

EPS = 1e-12
AGGREGATIONS = ("ratio_of_sums", "mean_of_ratios", "size_weighted_mean")


def _standardise_rows(x):
    """(x - row mean) / row sd (ddof=0); a zero-variance row becomes all zeros."""
    c = x - x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    return np.divide(c, sd, out=np.zeros_like(c), where=sd > 0)


def ve(b):
    """Virtual Error (Divina et al. 2012; Pontes et al. 2007), submitted paper Eqs. 4-5.

    Pattern rho_j = column means; rows and pattern are standardised over the columns;
    VE = mean |b_hat_ij - rho_hat_j|. Zero-variance rule: see DECISIONS.md.
    """
    b = np.asarray(b, dtype=np.float64)
    if b.ndim != 2 or b.shape[0] < 2 or b.shape[1] < 2:
        raise ValueError(f"VE needs at least 2 rows and 2 columns, got shape {b.shape}")
    rho = _standardise_rows(b.mean(axis=0, keepdims=True))
    return float(np.mean(np.abs(_standardise_rows(b) - rho)))


def ve_t(b):
    """Transposed VE: equals the published VE^T (Pontes et al. 2015 Eq. 23; DECISIONS N9)."""
    return ve(np.asarray(b).T)


def msr(b):
    """Mean squared residue (Cheng and Church 2000)."""
    b = np.asarray(b, dtype=np.float64)
    r = b - b.mean(axis=1, keepdims=True) - b.mean(axis=0, keepdims=True) + b.mean()
    return float(np.mean(r ** 2))


def smsr(b):
    """Scaling MSR (Mukhopadhyay et al. 2009; Pontes et al. 2015 Eq. 6). NaN if a row or column mean is 0."""
    b = np.asarray(b, dtype=np.float64)
    ri, cj = b.mean(axis=1, keepdims=True), b.mean(axis=0, keepdims=True)
    if np.any(ri == 0) or np.any(cj == 0):
        return float("nan")
    return float(np.mean((ri * cj - b * b.mean()) ** 2 / (ri ** 2 * cj ** 2)))


def var(b):
    """Bicluster variance (Hartigan 1972; Pontes et al. 2015 Eq. 4): a sum, as printed."""
    b = np.asarray(b, dtype=np.float64)
    return float(np.sum((b - b.mean()) ** 2))


def _mean_row_corr(x, absolute):
    """Mean off-diagonal Pearson correlation between rows of x; NaN if any row is constant."""
    if np.any(np.ptp(x, axis=1) == 0):
        return float("nan")
    z = _standardise_rows(x)
    r = z @ z.T / x.shape[1]
    off = r[~np.eye(len(x), dtype=bool)]
    return float(np.mean(np.abs(off) if absolute else off))


def _max_terms(row_term, col_term):
    """Max of the row and column terms, ignoring an undefined one (DECISIONS N9)."""
    terms = [t for t in (row_term, col_term) if not np.isnan(t)]
    return max(terms) if terms else float("nan")


def acv(b):
    """Average correlation value (Teng and Chan 2008; Pontes et al. 2015 Eq. 13). Higher is better."""
    b = np.asarray(b, dtype=np.float64)
    return _max_terms(_mean_row_corr(b, True), _mean_row_corr(b.T, True))


def aspr(b):
    """Average Spearman's rho (Ayadi et al. 2009; Pontes et al. 2015 Eq. 14). Signed; higher is better."""
    b = np.asarray(b, dtype=np.float64)
    return _max_terms(_mean_row_corr(rankdata(b, axis=1), False),
                      _mean_row_corr(rankdata(b, axis=0).T, False))


def _sub(data, b):
    return data[np.ix_(b[0], b[1])]


def _average(data, solution, f):
    valid, _ = split_valid(solution)
    if not valid:
        return float("nan")
    return float(np.mean([f(_sub(data, b)) for b in valid]))


def avg_ve(data, solution):
    return _average(data, solution, ve)


def avg_ve_t(data, solution):
    return _average(data, solution, ve_t)


def asr(data, solution):
    """Average squared residue = mean MSR over valid biclusters (naming as in the submission)."""
    return _average(data, solution, msr)


def avg_smsr(data, solution):
    return _average(data, solution, smsr)


def avg_var(data, solution):
    return _average(data, solution, var)


def avg_acv(data, solution):
    return _average(data, solution, acv)


def avg_aspr(data, solution):
    return _average(data, solution, aspr)


def mean_area(data, solution):
    """Mean |I||J| over valid biclusters (size baseline). NaN if none is valid."""
    valid, _ = split_valid(solution)
    return float(np.mean([len(r) * len(c) for r, c in valid])) if valid else float("nan")


def ovl(data, solution):
    """Mean pairwise Jaccard overlap of the cell sets of valid biclusters (descriptor). NaN if < 2 valid."""
    valid, _ = split_valid(solution)
    if len(valid) < 2:
        return float("nan")
    sets = [(set(r), set(c)) for r, c in valid]
    jac = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            (ri, ci), (rj, cj) = sets[i], sets[j]
            inter = len(ri & rj) * len(ci & cj)
            jac.append(inter / (len(ri) * len(ci) + len(rj) * len(cj) - inter))
    return float(np.mean(jac))


def random_index(key):
    """Seeded random baseline: one U(0, 1) draw, seed = crc32(key) (DECISIONS N9)."""
    return float(np.random.default_rng(zlib.crc32(key.encode())).uniform())


def normalized_terms(data, valid, f):
    """For valid biclusters: num_k = f(B_k), den_k = min_{j != k} f(B_kj), plus timing info.

    B_kj = (I_k u I_j, J_k u J_j) is symmetric, so each pair is evaluated once.
    """
    t0 = time.perf_counter()
    k = len(valid)
    num = np.array([f(_sub(data, b)) for b in valid])
    pair = np.full((k, k), np.inf)
    for i in range(k):
        for j in range(i + 1, k):
            rows = np.union1d(valid[i][0], valid[j][0])
            cols = np.union1d(valid[i][1], valid[j][1])
            pair[i, j] = pair[j, i] = f(data[np.ix_(rows, cols)])
    den = pair.min(axis=1)
    info = {"n_super_evals": k * (k - 1) // 2, "seconds": time.perf_counter() - t0}
    return num, den, info


def _normalized(data, solution, f, agg, return_info):
    valid, _ = split_valid(solution)
    info = {"n_super_evals": 0, "seconds": 0.0}
    if len(valid) < 2:
        val = float("nan")
    else:
        num, den, info = normalized_terms(data, valid, f)
        val = aggregate(num, den, valid, agg)
    return (val, info) if return_info else val


def aggregate(num, den, valid, agg):
    """Solution value from normalized_terms output (valid: the >= 2 valid biclusters)."""
    if agg == "ratio_of_sums":
        val = num.sum() / den.sum() if den.sum() > 0 else float("nan")
    else:
        # any bicluster with a zero denominator makes its ratio, and so the mean, undefined
        ratios = np.divide(num, den, out=np.full(len(num), np.nan), where=den > 0)
        if agg == "mean_of_ratios":
            val = ratios.mean()
        elif agg == "size_weighted_mean":
            w = np.array([len(r) * len(c) for r, c in valid], dtype=float)
            val = np.sum(w * ratios) / w.sum()
        else:
            raise ValueError(f"unknown aggregation {agg}")
    return float(val)


def nve(data, solution, agg="ratio_of_sums", return_info=False):
    """NVE: VE normalised by the best super-bicluster VE. Needs >= 2 valid biclusters, else NaN.

    With return_info=True also returns {"n_super_evals", "seconds"} (for E4 timing).
    """
    return _normalized(data, solution, ve, agg, return_info)


def nve_t(data, solution, agg="ratio_of_sums", return_info=False):
    """NVE built on transposed VE (ablation only)."""
    return _normalized(data, solution, ve_t, agg, return_info)


def nsr(data, solution, agg="ratio_of_sums", return_info=False):
    """NSR (Lee et al.): the same normalisation with MSR in place of VE."""
    return _normalized(data, solution, msr, agg, return_info)


def coverage(data, solution):
    """CR = |union of cells of valid biclusters| / (n m)."""
    valid, _ = split_valid(solution)
    mask = np.zeros(data.shape, dtype=bool)
    for r, c in valid:
        mask[np.ix_(r, c)] = True
    return float(mask.mean())


def nve_cov(data, solution, gamma=0.5):
    """NVE / (CR + eps)^gamma. NaN in NVE propagates (no '0 / sqrt(CR) = 0' hole)."""
    return nve(data, solution) / (coverage(data, solution) + EPS) ** gamma


def r2_adj(data, solution):
    """Adjusted R^2 of a piecewise fit (PLAN.md P1.5), clipped below at 0.

    Inside each valid bicluster, each row is fitted by least squares as alpha_i + beta_i * rho_j
    (rho = virtual pattern = column means); cells in several biclusters take the mean fitted value;
    uncovered cells take the global mean. p = 1 + sum_k (2|I_k| + |J_k|). NaN if N - p <= 0.
    """
    x = np.asarray(data, dtype=np.float64)
    valid, _ = split_valid(solution)
    n_obs = x.size
    p = 1 + sum(2 * len(r) + len(c) for r, c in valid)
    if n_obs - p <= 0:
        return float("nan")
    fit_sum = np.zeros_like(x)
    fit_cnt = np.zeros_like(x)
    for r, c in valid:
        b = x[np.ix_(r, c)]
        rho = b.mean(axis=0)
        rc = rho - rho.mean()
        var = np.sum(rc ** 2)
        beta = (b - b.mean(axis=1, keepdims=True)) @ rc / var if var > 0 else np.zeros(len(r))
        fitted = b.mean(axis=1, keepdims=True) + beta[:, None] * rc[None, :]
        fit_sum[np.ix_(r, c)] += fitted
        fit_cnt[np.ix_(r, c)] += 1
    fit = np.where(fit_cnt > 0, fit_sum / np.maximum(fit_cnt, 1), x.mean())
    ss_res = np.sum((x - fit) ** 2)
    ss_tot = np.sum((x - x.mean()) ** 2)
    r2 = 1 - (ss_res / (n_obs - p)) / (ss_tot / (n_obs - 1))
    return float(max(r2, 0.0))


def nve_r2(data, solution):
    """NVE / (R2_adj + eps)^0.5 (candidate replacement for the coverage term)."""
    return nve(data, solution) / (r2_adj(data, solution) + EPS) ** 0.5

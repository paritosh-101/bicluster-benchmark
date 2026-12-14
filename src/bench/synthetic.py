"""Synthetic scenarios v2 (PLAN.md P2.3). Copied from ../synthetic_datasets.py with a seed argument.

Every generator: seed -> (data, planted, meta); planted is a list of (rows, cols) index lists,
meta is a dict with at least "name". Rows = objects (genes), columns = features (conditions).
S1-S9b keep the old designs (same constants, same RandomState draws); S3b, S9, S10, S11, S12 and
S13 are new. Never compare index values across different matrices (F9).
"""
from functools import partial

import numpy as np

M_ROWS, N_COLS = 300, 40


def _non_overlapping_block(rng, m, n, nr, nc, existing):
    """Random contiguous nr x nc block sharing no cell with any (row_set, col_set) in existing."""
    for _ in range(500):
        r0 = rng.randint(0, m - nr)
        c0 = rng.randint(0, n - nc)
        rows = np.arange(r0, r0 + nr)
        cols = np.arange(c0, c0 + nc)
        rs, cs = set(rows), set(cols)
        if not any(rs & er and cs & ec for er, ec in existing):
            return rows, cols
    raise ValueError(f"Could not place {nr}x{nc} block without overlap in {m}x{n} matrix")


def _out(data, planted, name, **meta):
    planted = [(list(map(int, r)), list(map(int, c))) for r, c in planted]
    return data, planted, dict(name=name, **meta)


def _additive_blocks(rng, data, specs, pattern_sd, shift_sd, noise, planted, existing):
    """Place additive (pattern + row shift + noise) blocks without overlap."""
    m, n = data.shape
    for nr, nc in specs:
        rows, cols = _non_overlapping_block(rng, m, n, nr, nc, existing)
        existing.append((set(rows), set(cols)))
        pattern = rng.randn(nc) * pattern_sd
        shifts = rng.randn(nr) * shift_sd
        data[np.ix_(rows, cols)] += pattern[None, :] + shifts[:, None] + rng.randn(nr, nc) * noise
        planted.append((rows, cols))


def _scaler(shape):
    """D4 (DECISIONS N10): (m, n, row scaler, column scaler, name suffix); identity at the E1 shape."""
    m, n = shape
    suffix = "" if (m, n) == (M_ROWS, N_COLS) else "_big"
    return m, n, lambda x: int(round(x * m / M_ROWS)), lambda x: int(round(x * n / N_COLS)), suffix


def _stretch(v, n):
    """Fixed pattern v resampled to length n by linear interpolation (unchanged if len(v) == n)."""
    return v if len(v) == n else np.interp(np.linspace(0, len(v) - 1, n), np.arange(len(v)), v)


SPECS = [(40, 10), (35, 12), (30, 8), (45, 10)]


def s1(seed, shape=(M_ROWS, N_COLS)):
    """Pure additive biclusters, well separated, low noise."""
    rng = np.random.RandomState(seed)
    m, n, sr, sc, suffix = _scaler(shape)
    data = rng.randn(m, n) * 0.3
    planted, existing = [], []
    for nr, nc in SPECS:
        nr, nc = sr(nr), sc(nc)
        rows, cols = _non_overlapping_block(rng, m, n, nr, nc, existing)
        existing.append((set(rows), set(cols)))
        trend = rng.randn(nc) * 3.0
        row_shift = rng.randn(nr) * 1.5
        signal = trend[None, :] + row_shift[:, None] + rng.randn(nr, nc) * 0.1
        data[np.ix_(rows, cols)] += signal
        planted.append((rows, cols))
    return _out(data, planted, "S1" + suffix)


def s2(seed):
    """Pure scaling biclusters with all-positive column patterns."""
    rng = np.random.RandomState(seed)
    data = rng.randn(M_ROWS, N_COLS) * 0.3
    planted, existing = [], []
    for nr, nc in SPECS:
        rows, cols = _non_overlapping_block(rng, M_ROWS, N_COLS, nr, nc, existing)
        existing.append((set(rows), set(cols)))
        pattern = np.abs(rng.randn(nc)) * 2.0 + 0.5
        scales = rng.uniform(0.5, 4.0, size=nr)
        data[np.ix_(rows, cols)] += scales[:, None] * pattern[None, :] + rng.randn(nr, nc) * 0.1
        planted.append((rows, cols))
    return _out(data, planted, "S2")


def _s3(seed, neg_fraction):
    rng = np.random.RandomState(seed)
    data = rng.randn(M_ROWS, N_COLS) * 0.3
    planted, existing, fracs = [], [], []
    for nr, nc in SPECS:
        rows, cols = _non_overlapping_block(rng, M_ROWS, N_COLS, nr, nc, existing)
        existing.append((set(rows), set(cols)))
        pattern = rng.randn(nc) * 2.5
        scales = rng.uniform(0.5, 3.0, size=nr)
        shifts = rng.randn(nr) * 1.5
        noise = rng.randn(nr, nc) * 0.15
        if neg_fraction:
            neg = rng.choice(nr, int(round(neg_fraction * nr)), replace=False)
            scales[neg] *= -1  # anti-correlated rows
            fracs.append(len(neg) / nr)
        data[np.ix_(rows, cols)] += scales[:, None] * pattern[None, :] + shifts[:, None] + noise
        planted.append((rows, cols))
    return data, planted, fracs


def s3(seed):
    """Shift + positive scale with mixed-sign patterns (coherent under Divina VE, F1)."""
    data, planted, _ = _s3(seed, 0.0)
    return _out(data, planted, "S3")


def s3b(seed):
    """As S3, but about 30% of each bicluster's rows have negative scale (anti-correlated)."""
    data, planted, fracs = _s3(seed, 0.3)
    return _out(data, planted, "S3b", neg_fraction=fracs)


def s4(seed):
    """2 small clean (15x6) + 2 large noisy (80x15) additive biclusters."""
    rng = np.random.RandomState(seed)
    data = rng.randn(M_ROWS, N_COLS) * 0.3
    planted, existing = [], []
    for _ in range(2):
        nr, nc = 15, 6
        rows, cols = _non_overlapping_block(rng, M_ROWS, N_COLS, nr, nc, existing)
        existing.append((set(rows), set(cols)))
        pattern = rng.randn(nc) * 3.0
        shifts = rng.randn(nr) * 1.0
        data[np.ix_(rows, cols)] += pattern[None, :] + shifts[:, None] + rng.randn(nr, nc) * 0.05
        planted.append((rows, cols))
    for _ in range(2):
        nr, nc = 80, 15
        rows, cols = _non_overlapping_block(rng, M_ROWS, N_COLS, nr, nc, existing)
        existing.append((set(rows), set(cols)))
        pattern = rng.randn(nc) * 2.5
        shifts = rng.randn(nr) * 1.0
        data[np.ix_(rows, cols)] += pattern[None, :] + shifts[:, None] + rng.randn(nr, nc) * 1.2
        planted.append((rows, cols))
    return _out(data, planted, "S4")


def s5(seed, shape=(M_ROWS, N_COLS)):
    """2 well-separated + 2 heavily overlapping (same pattern) biclusters. Overlap is additive."""
    rng = np.random.RandomState(seed)
    m, n, sr, sc, suffix = _scaler(shape)

    def block(r0, nr, c0, nc):
        return np.arange(sr(r0), sr(r0) + sr(nr)), np.arange(sc(c0), sc(c0) + sc(nc))

    data = rng.randn(m, n) * 0.3
    planted = []
    for rows, cols in [block(0, 40, 0, 10), block(150, 40, 25, 10)]:
        nr, nc = len(rows), len(cols)
        pattern = rng.randn(nc) * 3.0
        shifts = rng.randn(nr) * 1.0
        data[np.ix_(rows, cols)] += pattern[None, :] + shifts[:, None] + rng.randn(nr, nc) * 0.15
        planted.append((rows, cols))
    base = np.array([2.0, 1.5, 0.5, -0.5, -1.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0])
    for rows, cols in [block(60, 50, 12, 12), block(80, 50, 16, 12)]:
        nr, nc = len(rows), len(cols)
        shifts = rng.randn(nr) * 1.0
        data[np.ix_(rows, cols)] += _stretch(base, nc)[None, :] + shifts[:, None] + rng.randn(nr, nc) * 0.15
        planted.append((rows, cols))
    return _out(data, planted, "S5" + suffix)


def s6(seed):
    """2 proper (30x8) + 2 thin constant (30x2) biclusters; the thin ones are invalid under 3x3."""
    rng = np.random.RandomState(seed)
    data = rng.randn(M_ROWS, N_COLS) * 0.3
    planted, existing = [], []
    for _ in range(2):
        nr, nc = 30, 8
        rows, cols = _non_overlapping_block(rng, M_ROWS, N_COLS, nr, nc, existing)
        existing.append((set(rows), set(cols)))
        pattern = rng.randn(nc) * 3.0
        shifts = rng.randn(nr) * 1.0
        data[np.ix_(rows, cols)] += pattern[None, :] + shifts[:, None] + rng.randn(nr, nc) * 0.15
        planted.append((rows, cols))
    for _ in range(2):
        nr, nc = 30, 2
        rows, cols = _non_overlapping_block(rng, M_ROWS, N_COLS, nr, nc, existing)
        existing.append((set(rows), set(cols)))
        data[np.ix_(rows, cols)] += 5.0 + rng.randn(nr, nc) * 0.1
        planted.append((rows, cols))
    return _out(data, planted, "S6")


def s7(seed, shape=(M_ROWS, N_COLS)):
    """4 clones: identical pattern on the same 10 columns, different row bands."""
    rng = np.random.RandomState(seed)
    m, n, sr, sc, suffix = _scaler(shape)
    data = rng.randn(m, n) * 0.3
    cols = np.arange(sc(10), sc(10) + sc(10))
    master = _stretch(np.array([3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -1.0, 0.0, 1.0, 2.0]), len(cols))
    nr, planted = sr(35), []
    for r0 in [0, 50, 120, 200]:
        rows = np.arange(sr(r0), sr(r0) + nr)
        shifts = rng.randn(nr) * 1.0
        data[np.ix_(rows, cols)] += master[None, :] + shifts[:, None] + rng.randn(nr, len(cols)) * 0.15
        planted.append((rows, cols))
    return _out(data, planted, "S7" + suffix)


def s8(seed, shape=(M_ROWS, N_COLS)):
    """5 same-size biclusters with noise sigma = 0.05, 0.2, 0.5, 1.0, 2.0."""
    rng = np.random.RandomState(seed)
    m, n, sr, sc, suffix = _scaler(shape)
    data = rng.randn(m, n) * 0.2
    levels = [0.05, 0.2, 0.5, 1.0, 2.0]
    planted, existing = [], []
    for sigma in levels:
        _additive_blocks(rng, data, [(sr(35), sc(8))], 3.0, 1.0, sigma, planted, existing)
    return _out(data, planted, "S8" + suffix, noise_levels=levels)


def s9a(seed):
    """8 medium (25x5) moderately noisy biclusters. Kept, but never compared with S9b (F9)."""
    rng = np.random.RandomState(seed)
    data = rng.randn(M_ROWS, N_COLS) * 0.3
    planted, existing = [], []
    _additive_blocks(rng, data, [(25, 5)] * 8, 2.5, 1.0, 0.4, planted, existing)
    return _out(data, planted, "S9a")


def s9b(seed):
    """3 tiny (10x4) very clean biclusters. Kept, but never compared with S9a (F9)."""
    rng = np.random.RandomState(seed)
    data = rng.randn(M_ROWS, N_COLS) * 0.3
    planted, existing = [], []
    _additive_blocks(rng, data, [(10, 4)] * 3, 3.5, 0.8, 0.05, planted, existing)
    return _out(data, planted, "S9b")


def s9(seed):
    """One matrix: 8 tiling (25x5, noise 0.4) + 2 very clean small (10x4, noise 0.05) biclusters.

    The coverage question is tested by candidates on this same matrix (truth vs expand vs
    cherry-pick). meta["tiling"] and meta["clean"] give the planted indices of each group.
    """
    rng = np.random.RandomState(seed)
    data = rng.randn(M_ROWS, N_COLS) * 0.3
    planted, existing = [], []
    _additive_blocks(rng, data, [(25, 5)] * 8, 2.5, 1.0, 0.4, planted, existing)
    _additive_blocks(rng, data, [(10, 4)] * 2, 3.5, 0.8, 0.05, planted, existing)
    return _out(data, planted, "S9", tiling=list(range(8)), clean=[8, 9])


def s10(seed, c, shape=(M_ROWS, N_COLS)):
    """Graded separability: 2 biclusters (40 rows each, different rows) on the same 10 columns.

    pattern2 = c * pattern1 + sqrt(1 - c^2) * independent pattern; c = 1 gives identical patterns.
    """
    rng = np.random.RandomState(seed)
    m, n, sr, sc, suffix = _scaler(shape)
    data = rng.randn(m, n) * 0.3
    nr, nc = sr(40), sc(10)
    c0 = rng.randint(0, n - nc)
    cols = np.arange(c0, c0 + nc)
    r0, r1 = sorted(rng.choice(np.arange(0, m - nr, nr), 2, replace=False))
    p1 = rng.randn(nc) * 3.0
    q = rng.randn(nc) * 3.0
    p2 = c * p1 + np.sqrt(1 - c ** 2) * q
    planted = []
    for r_start, p in [(r0, p1), (r1, p2)]:
        rows = np.arange(r_start, r_start + nr)
        shifts = rng.randn(nr) * 1.0
        data[np.ix_(rows, cols)] += p[None, :] + shifts[:, None] + rng.randn(nr, nc) * 0.15
        planted.append((rows, cols))
    return _out(data, planted, f"S10_c{c:.2f}" + suffix, c=c)


def s11(seed, shape=(M_ROWS, N_COLS)):
    """Nested: a 20x6 bicluster inside a 60x15 bicluster with a different pattern.

    The inner signal is added on top of the outer one (plaid-style layering, as in S5's overlap).
    """
    rng = np.random.RandomState(seed)
    m, n, sr, sc, suffix = _scaler(shape)
    R, C, ri, ci = sr(60), sc(15), sr(20), sc(6)
    data = rng.randn(m, n) * 0.3
    rows, cols = _non_overlapping_block(rng, m, n, R, C, [])
    p_out = rng.randn(C) * 3.0
    data[np.ix_(rows, cols)] += p_out[None, :] + rng.randn(R, 1) * 1.0 + rng.randn(R, C) * 0.15
    i0 = rng.randint(0, R - ri)
    j0 = rng.randint(0, C - ci)
    in_rows, in_cols = rows[i0:i0 + ri], cols[j0:j0 + ci]
    p_in = rng.randn(ci) * 3.0
    data[np.ix_(in_rows, in_cols)] += p_in[None, :] + rng.randn(ri, 1) * 1.0 + rng.randn(ri, ci) * 0.15
    return _out(data, [(rows, cols), (in_rows, in_cols)], "S11" + suffix)


PRELIC_KINDS = ("constant", "additive")
PRELIC_NOISE = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25)
PRELIC_OVERLAP = (0, 2, 4, 6, 8, 10)  # HANDOFF 6.1 levels; the confirmatory levels are fixed in PREREG.md


def prelic(seed, kind, noise=0.0, overlap=0):
    """D3, Prelic-style (DECISIONS N10): 100x100, ten 10x10 biclusters on a background of 0.

    Bicluster k sits on rows = columns k(10 - overlap) .. k(10 - overlap) + 9, so neighbours share
    `overlap` rows and columns (overlap 0: block diagonal). constant: +1 per bicluster; additive:
    + a_i + b_j, a, b ~ N(0, 1) per bicluster. Overlapping contributions add. Then N(0, noise^2) on
    every cell. The seed draws only the additive effects and the noise.
    """
    if kind not in PRELIC_KINDS or not 0 <= overlap <= 10:
        raise ValueError(f"bad Prelic-style setting kind={kind!r}, overlap={overlap}")
    rng = np.random.RandomState(seed)
    data = np.zeros((100, 100))
    planted = []
    for k in range(10):
        idx = np.arange(k * (10 - overlap), k * (10 - overlap) + 10)
        if kind == "constant":
            data[np.ix_(idx, idx)] += 1.0
        else:
            data[np.ix_(idx, idx)] += rng.randn(10)[:, None] + rng.randn(10)[None, :]
        planted.append((idx, idx))
    if noise > 0:
        data += rng.randn(100, 100) * noise
    return _out(data, planted, f"P_{kind}_n{noise:.2f}_o{overlap:02d}", kind=kind, noise=noise,
                overlap=overlap)


def s12(seed):
    """Null: pure Gaussian noise, no planted biclusters (not used in the gate)."""
    rng = np.random.RandomState(seed)
    return _out(rng.randn(M_ROWS, N_COLS) * 0.3, [], "S12")


def s13(seed):
    """Scale (E4 only): 3000x100 with 10 additive biclusters of 100-200 rows x 8-15 columns."""
    rng = np.random.RandomState(seed)
    data = rng.randn(3000, 100) * 0.3
    specs = list(zip(rng.randint(100, 201, size=10), rng.randint(8, 16, size=10)))
    planted, existing = [], []
    _additive_blocks(rng, data, specs, 3.0, 1.0, 0.15, planted, existing)
    return _out(data, planted, "S13")


C_LEVELS = (0.0, 0.5, 0.8, 0.95, 1.0)
SCENARIOS = {"S1": s1, "S2": s2, "S3": s3, "S3b": s3b, "S4": s4, "S5": s5, "S6": s6, "S7": s7,
             "S8": s8, "S9": s9, "S9a": s9a, "S9b": s9b, "S11": s11, "S12": s12, "S13": s13}
SCENARIOS.update({f"S10_c{c:.2f}": partial(s10, c=c) for c in C_LEVELS})

# D3 (Prelic-style) and D4 (size) conditions, DECISIONS N10. Kept apart from the E1 SCENARIOS.
D3_SCENARIOS = {f"P_{k}_n{sd:.2f}": partial(prelic, kind=k, noise=sd)
                for k in PRELIC_KINDS for sd in PRELIC_NOISE}
D3_SCENARIOS.update({f"P_{k}_o{d:02d}": partial(prelic, kind=k, overlap=d)
                     for k in PRELIC_KINDS for d in PRELIC_OVERLAP})
BIG_SHAPE = (1000, 100)
D4_BASE = ["S1", "S5", "S7", "S8", "S10_c0.80", "S11"]
D4_SCENARIOS = {f"{name}_big": partial(SCENARIOS[name], shape=BIG_SHAPE) for name in D4_BASE}

# Scenarios with a ground truth used in E1 (PLAN.md Session 3).
GROUND_TRUTH = ["S1", "S2", "S3", "S3b", "S4", "S5", "S6", "S7", "S8", "S9"] + \
    [f"S10_c{c:.2f}" for c in C_LEVELS] + ["S11"]

"""Minimum-size rule (PLAN.md Section 3): a bicluster needs >= MIN_ROWS rows and >= MIN_COLS columns."""
MIN_ROWS = 3
MIN_COLS = 3


def is_valid(b):
    rows, cols = b
    return len(rows) >= MIN_ROWS and len(cols) >= MIN_COLS


def split_valid(solution):
    """Return (valid biclusters, number of invalid ones)."""
    valid = [b for b in solution if is_valid(b)]
    return valid, len(solution) - len(valid)

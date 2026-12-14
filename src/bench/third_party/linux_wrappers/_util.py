import os

import numpy as np

# ROOT/bin (bmc_benchmark): binaries copied from biclustlib; was ~/nve2_bin under WSL
BIN_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[os.pardir] * 4, "bin"))

def parse_in_chunks(filename, chunksize, rows_idx, cols_idx):
    with open(filename, 'r') as f:
        all_lines = f.readlines()
        chunk = 4

        for i in range(0, len(all_lines), chunksize):
            rows, cols = all_lines[i + rows_idx], all_lines[i + cols_idx]
            rows = np.array(rows.strip().split(), dtype=int)
            cols = np.array(cols.strip().split(), dtype=int)
            yield rows, cols

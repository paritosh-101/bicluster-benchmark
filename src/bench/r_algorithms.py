"""R algorithm wrappers (HANDOFF 4.3, Decision B12): ISA, FABIA, BCPlaid, UniBic via Rscript in conda env bmc_r.

run(name, data, config, seed, timeout) -> the same dict as algorithms.run. Data and config go to a temp
folder as CSV/JSON; r/run_algo.R writes the solution as JSON. A timeout or a nonzero exit is recorded in
"error", never returned as an empty solution.
"""
import json
import os
import shutil
import subprocess
import tempfile
import time

import numpy as np

R_ALGOS = ["ISA", "FABIA", "BCPlaid", "UniBic"]
RSCRIPT = "/home/paritosh/anaconda3/envs/bmc_r/bin/Rscript"
SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r", "run_algo.R")
TIMEOUT = 600  # seconds per call (Decision B11)
THREAD_ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def run(name, data, config, seed, timeout=TIMEOUT):
    assert name in R_ALGOS, name
    t0 = time.perf_counter()
    res = {"biclusters": [], "K_requested": config.get("K"), "K_returned": 0, "error": None}
    tmp = tempfile.mkdtemp()
    try:
        paths = [os.path.join(tmp, f) for f in ("data.csv", "config.json", "out.json")]
        np.savetxt(paths[0], np.asarray(data, dtype=np.float64), delimiter=",", fmt="%.17g")
        with open(paths[1], "w") as f:
            json.dump(config, f)
        p = subprocess.run([RSCRIPT, SCRIPT, name, *paths, str(seed)], capture_output=True, text=True,
                           timeout=timeout, stdin=subprocess.DEVNULL, env={**os.environ, **THREAD_ENV})
        if p.returncode != 0:
            res["error"] = f"Rscript exit {p.returncode}: {p.stderr[-1500:]}"
        else:
            with open(paths[2]) as f:
                bics = json.load(f)["biclusters"]
            res["biclusters"] = [(sorted(int(i) for i in b["rows"]), sorted(int(j) for j in b["cols"]))
                                 for b in bics]
            res["K_returned"] = len(res["biclusters"])
    except subprocess.TimeoutExpired:
        res["error"] = f"timeout after {timeout} s"
    finally:
        shutil.rmtree(tmp)
    res["seconds"] = time.perf_counter() - t0
    return res

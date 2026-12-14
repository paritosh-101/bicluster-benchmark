"""Launch a detached run.

Usage: python tools/launch.py RUN_ID -m module [args...]
Starts `python -m tools.run_wrapper RUN_ID -m module [args]` in a new session (survives the
terminal and the agent), logging to logs/RUN_ID.log, and writes runs/RUN_ID/launch.json.
"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from bench.io import atomic_write_json  # noqa: E402

PY = "/home/paritosh/anaconda3/envs/torch/bin/python"
THREAD_ENV = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def main(argv):
    run_id, rest = argv[0], argv[1:]
    cmd = [PY, "-m", "tools.run_wrapper", run_id] + rest
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "runs", run_id), exist_ok=True)
    log = open(os.path.join(ROOT, "logs", run_id + ".log"), "a", encoding="utf-8")
    p = subprocess.Popen(cmd, start_new_session=True, stdin=subprocess.DEVNULL, stdout=log,
                         stderr=subprocess.STDOUT, close_fds=True, cwd=ROOT,
                         env={**os.environ, **THREAD_ENV})
    atomic_write_json(os.path.join(ROOT, "runs", run_id, "launch.json"),
                      {"pid": p.pid, "command": cmd, "start": time.strftime("%Y-%m-%d %H:%M:%S")})
    print(f"launched {run_id} pid={p.pid}")


if __name__ == "__main__":
    main(sys.argv[1:])

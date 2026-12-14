"""Run a module as a tracked run: status.json goes running -> done | failed.

Usage: python -m tools.run_wrapper RUN_ID -m module [args...]
The module sees its run id in the env var NVE2_RUN_ID; it writes manifest.json and units_done itself.
"""
import os
import runpy
import sys
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from bench.io import update_status  # noqa: E402

def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def main(argv):
    run_id, rest = argv[0], argv[1:]
    assert rest[0] == "-m", "expected -m module"
    module, args = rest[1], rest[2:]
    run_dir = os.path.join(ROOT, "runs", run_id)
    os.environ["NVE2_RUN_ID"] = run_id
    update_status(run_dir, state="running", pid=os.getpid(), started=now(), finished=None, error=None)
    print(f"[{now()}] wrapper start {run_id}: {module} {args}", flush=True)
    try:
        sys.argv = [module] + args
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    except BaseException as e:  # record everything, including SystemExit with nonzero code
        if isinstance(e, SystemExit) and e.code in (None, 0):
            pass
        else:
            tb = traceback.format_exc()
            print(tb, flush=True)
            update_status(run_dir, state="failed", finished=now(), error=tb[-2000:])
            sys.exit(1)
    update_status(run_dir, state="done", finished=now())
    print(f"[{now()}] wrapper done {run_id}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

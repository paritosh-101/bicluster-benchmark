"""Session 3: 600 s wall-clock per-call timeout of algorithms.run (PREREG 4 and 9.7).

A timeout is a recorded failure (error set, no biclusters). It must also kill processes the call
started (QUBIC and BiMax run binaries through subprocess) and work inside a daemonic mp.Pool worker.
"""
import multiprocessing as mp
import os
import subprocess
import time

import numpy as np
import pytest

from bench import algorithms as A


def _slow(data, cfg, seed):
    time.sleep(30)
    return [([0, 1, 2], [0, 1, 2])]


def _grandchild(data, cfg, seed):
    p = subprocess.Popen(["sleep", "30"])
    with open(cfg["pidfile"], "w") as f:
        f.write(str(p.pid))
    p.wait()
    return []


def _crash(data, cfg, seed):
    os._exit(3)


@pytest.fixture(autouse=True)
def fake_algos(monkeypatch):
    monkeypatch.setitem(A._FUNCS, "slow", _slow)
    monkeypatch.setitem(A._FUNCS, "grandchild", _grandchild)
    monkeypatch.setitem(A._FUNCS, "crash", _crash)


X = np.random.RandomState(0).randn(30, 10)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    with open(f"/proc/{pid}/stat") as f:  # a zombie is dead
        return f.read().split(")")[-1].split()[0] != "Z"


def test_default_timeout_is_600():
    assert A.TIMEOUT == 600


def test_timeout_is_recorded_failure():
    t0 = time.perf_counter()
    r = A.run("slow", X, {"K": 3}, 0, timeout=1)
    assert time.perf_counter() - t0 < 5
    assert r["error"] == "timeout after 1 s"
    assert r["biclusters"] == [] and r["K_returned"] == 0 and r["K_requested"] == 3
    assert r["seconds"] >= 1


def test_timeout_kills_grandchild(tmp_path):
    pidfile = str(tmp_path / "pid")
    r = A.run("grandchild", X, {"K": 3, "pidfile": pidfile}, 0, timeout=1)
    assert r["error"] == "timeout after 1 s"
    pid = int(open(pidfile).read())
    time.sleep(0.5)
    assert not _alive(pid)


def _pool_task(_):
    return A.run("slow", X, {"K": 3}, 0, timeout=1)


def test_timeout_inside_daemonic_pool_worker():
    with mp.get_context("fork").Pool(1) as pool:
        r = pool.map(_pool_task, [0])[0]
    assert r["error"] == "timeout after 1 s" and r["biclusters"] == []


def test_dead_worker_is_recorded():
    r = A.run("crash", X, {"K": 3}, 0, timeout=10)
    assert r["error"] and "exit" in r["error"] and r["biclusters"] == []


def test_result_unchanged_under_timeout():
    cfg = {"K": 3, "randomized_searches": 10}
    assert A.run("LAS", X, cfg, 1)["biclusters"] == A._run_inline("LAS", X, cfg, 1)["biclusters"]

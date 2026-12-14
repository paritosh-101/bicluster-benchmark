import json
import os

from bench import io


def test_atomic_write_json_roundtrip(tmp_path):
    p = tmp_path / "a" / "x.json"
    io.atomic_write_json(p, {"k": [1, 2]})
    assert json.loads(p.read_text()) == {"k": [1, 2]}
    assert not os.path.exists(str(p) + ".tmp")


def test_update_status_merges(tmp_path):
    io.update_status(tmp_path, state="running", units_total=3)
    io.update_status(tmp_path, units_done=1)
    s = json.loads((tmp_path / "status.json").read_text())
    assert s == {"state": "running", "units_total": 3, "units_done": 1}


def test_solution_roundtrip(tmp_path):
    sol = [([0, 1, 2], [3, 4, 5]), ([7, 8, 9], [0, 1, 2])]
    p = tmp_path / "s.json"
    io.save_solution(p, sol)
    assert io.load_solution(p) == sol

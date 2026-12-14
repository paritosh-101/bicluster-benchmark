"""Atomic file writes, run status helpers and solution (de)serialisation."""
import json
import os


def atomic_write_text(path, text):
    path = str(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=1))


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def update_status(run_dir, **fields):
    """Merge fields into run_dir/status.json (atomic)."""
    p = os.path.join(str(run_dir), "status.json")
    s = read_json(p) if os.path.exists(p) else {}
    s.update(fields)
    atomic_write_json(p, s)


def save_solution(path, biclusters):
    atomic_write_json(path, [[list(map(int, r)), list(map(int, c))] for r, c in biclusters])


def load_solution(path):
    return [(r, c) for r, c in read_json(path)]

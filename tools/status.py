"""One line per run: id, state, units_done/units_total, elapsed, last log line."""
import glob
import json
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def last_line(path):
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 2000))
        lines = f.read().decode("utf-8", "replace").strip().splitlines()
    return lines[-1][:100] if lines else ""


def main():
    rows = sorted(glob.glob(os.path.join(ROOT, "runs", "*", "status.json")), key=os.path.getmtime)
    if not rows:
        print("no runs")
    for p in rows:
        run_id = os.path.basename(os.path.dirname(p))
        s = json.load(open(p))
        started = s.get("started")
        end = time.mktime(time.strptime(s["finished"], "%Y-%m-%d %H:%M:%S")) if s.get("finished") else time.time()
        el = (end - time.mktime(time.strptime(started, "%Y-%m-%d %H:%M:%S"))) / 60 if started else float("nan")
        print(f"{run_id:28s} {s.get('state', '?'):8s} {s.get('units_done', '?')}/{s.get('units_total', '?'):<6} "
              f"{el:7.1f} min | {last_line(os.path.join(ROOT, 'logs', run_id + '.log'))}")


if __name__ == "__main__":
    main()

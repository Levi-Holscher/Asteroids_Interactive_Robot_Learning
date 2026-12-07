"""
Progress indicator for demo collection: every 10 s, prints one line summarising a demo file.

    python demo_progress.py                      # data/demos_muktaka.sqlite
    python demo_progress.py --player levi        # data/demos_levi.sqlite
    python demo_progress.py --interval 5

Sample line:
     87 completed.  70 win/ 12 oo bounds/  5 oo time.    14    25    18     9     4

The numbers after "oo time." are wins by number of hits: wins with 0 hits, 1 hit, ...
up to the most hits in any win (max_hits + 1 columns).
"Completed" = win, out of bounds or timeout; abandoned ("quit") and unfinished
("running") runs are not counted.

The file is opened read-only and closed again after each query, so it is safe to run
while play.py is recording.
"""

import argparse
import sqlite3
import time
from pathlib import Path

from game.recorder import demo_db_path


def summary_line(db_path):
    # mode=ro: read-only, and fails instead of creating an empty file if the path is wrong
    con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        counts = dict(con.execute(
            "SELECT outcome, COUNT(*) FROM episodes GROUP BY outcome").fetchall())
        win_hits = dict(con.execute(
            "SELECT hits, COUNT(*) FROM episodes WHERE outcome='win' GROUP BY hits").fetchall())
    finally:
        con.close()

    wins = counts.get("win", 0)
    oob = counts.get("out_of_bounds", 0)
    timeout = counts.get("timeout", 0)
    line = (f"{wins + oob + timeout:4d} completed. "
            f"{wins:3d} win/{oob:3d} oo bounds/{timeout:3d} oo time. ")
    if win_hits:
        max_hits = max(win_hits)
        line += "".join(f"{win_hits.get(h, 0):6d}" for h in range(max_hits + 1))
    return line


def main():
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--player", default="muktaka", help="reads data/demos_<player>.sqlite")
    ap.add_argument("--db", help="path to a demo file (overrides --player)")
    ap.add_argument("--interval", type=float, default=10.0, help="seconds between updates")
    args = ap.parse_args()
    db_path = args.db or demo_db_path(args.player)

    try:
        while True:
            try:
                print(f"{time.strftime('%H:%M:%S')}  {summary_line(db_path)}", flush=True)
            except sqlite3.Error as e:   # e.g. file not created yet, or briefly locked
                print(f"{time.strftime('%H:%M:%S')}  could not read {db_path}: {e}", flush=True)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

"""
Confirm the recovery-demo result before it goes in the paper.

Dec 7 finding (3 training seeds x 50 validation fields): wall-time inputs + recovery demos
(play.py --random-start) raised success from ~68% to ~79%; either one alone did nothing.
This reruns it bigger: every combination of

    wall inputs      off / on
    recovery demos   excluded / included
    demo runs        all easy wins / clean only (at most 1 hit)

x 5 training seeds, each pilot flown on all 100 validation fields (all 20 asteroids seen).

    python check_recovery.py --jobs 8      # ~40 pilots
    python check_recovery.py --report      # only print the table

Results: results/recovery_check.csv, one row per pilot, resumable like run_f7.py.
"""

import argparse
import csv
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import config

FIELDS = ("wall", "recovery", "data", "train_seed", "n", "wins", "hits_total",
          "hit_free_wins", "out_of_bounds", "timeout", "train_examples", "seconds")
DATA_MAX_HITS = {"all": None, "clean": 1}


def run_one(wall, recovery, data_name, train_seed, seeds):
    from evaluate import run_episode
    from game.demos import load_demos, with_mirrored
    from game.pilot import BCPilot

    t0 = time.time()
    data = load_demos(difficulty="easy", max_hits=DATA_MAX_HITS[data_name],
                      random_starts="include" if recovery else "exclude")
    data = with_mirrored(data)
    pilot = BCPilot(seed=train_seed, wall_inputs=bool(wall)).fit(data)
    rng = np.random.default_rng(2000 + train_seed)
    runs = [run_episode(pilot, s, "easy", "all", None, rng) for s in seeds]
    return dict(wall=int(wall), recovery=int(recovery), data=data_name, train_seed=train_seed,
                n=len(runs), wins=sum(r["outcome"] == "win" for r in runs),
                hits_total=sum(r["hits"] for r in runs),
                hit_free_wins=sum(r["outcome"] == "win" and r["hits"] == 0 for r in runs),
                out_of_bounds=sum(r["outcome"] == "out_of_bounds" for r in runs),
                timeout=sum(r["outcome"] == "timeout" for r in runs),
                train_examples=len(data.y), seconds=round(time.time() - t0, 1))


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return [{k: (v if k == "data" else float(v) if k == "seconds" else int(v))
                 for k, v in row.items()} for row in csv.DictReader(f)]


def append_row(path, row):
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row[k] for k in FIELDS})


def report(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["data"], r["recovery"], r["wall"]), []).append(r)
    print(f"\n{'data':6s} {'recovery':8s} {'wall':5s}  {'success [95%]':16s} {'hits/run':>8s} "
          f"{'hit-free':>8s} {'score':>6s}  {'walls':>5s}  pilots")
    for (data, rec, wall), rs in sorted(groups.items()):
        n = sum(r["n"] for r in rs)
        p = sum(r["wins"] for r in rs) / n
        half = 1.96 * math.sqrt(max(p * (1 - p), 1e-12) / n)
        hits = sum(r["hits_total"] for r in rs)
        oob = sum(r["out_of_bounds"] for r in rs)
        score = (1000 * sum(r["wins"] for r in rs) - 1000 * oob
                 + config.SCORE_HIT_PENALTY * hits) / n
        clean = sum(r["hit_free_wins"] for r in rs) / n
        each = " ".join(f"{r['wins'] / r['n']:.0%}" for r in sorted(rs, key=lambda r: r["train_seed"]))
        print(f"{data:6s} {'yes' if rec else 'no':8s} {'yes' if wall else 'no':5s}  "
              f"{p:5.1%} [{max(0, p - half):.0%}-{min(1, p + half):.0%}]  {hits / n:8.2f} "
              f"{clean:8.1%} {score:6.0f}  {oob:5d}  {each}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Confirm the recovery-demo + wall-input result")
    ap.add_argument("--train-seeds", type=int, default=5)
    ap.add_argument("--n", type=int, default=None, help="fly only the first n validation fields")
    ap.add_argument("--out", default="results/recovery_check.csv")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)

    if args.report:
        report(read_rows(args.out))
        return 0
    seeds = list(config.VALIDATION_SEEDS)
    seeds = seeds[: args.n] if args.n else seeds
    done = {(r["wall"], r["recovery"], r["data"], r["train_seed"]) for r in read_rows(args.out)}
    jobs = [(w, rec, d, s) for d in DATA_MAX_HITS for rec in (0, 1) for w in (0, 1)
            for s in range(args.train_seeds) if (w, rec, d, s) not in done]
    print(f"{len(jobs)} pilots to train and fly ({len(done)} already done), {len(seeds)} fields each")

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futs = [pool.submit(run_one, w, rec, d, s, seeds) for w, rec, d, s in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            append_row(args.out, row)
            print(f"[{i}/{len(jobs)}] data={row['data']} recovery={row['recovery']} "
                  f"wall={row['wall']} seed {row['train_seed']}: {row['wins']}/{row['n']} wins "
                  f"({(time.time() - t0) / 60:.0f} min so far)", flush=True)
    report(read_rows(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

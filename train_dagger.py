"""
HG-DAgger rounds: retrain the pilot on demos + your corrections, then score it.

    python train_dagger.py --round 0      # no corrections yet: the starting pilot
    python play_dagger.py --player levi --pilot models/dagger_round0.pkl    # you correct it
    python train_dagger.py --round 1      # retrain with your corrections, score it
    python play_dagger.py --player levi --pilot models/dagger_round1.pkl
    ...
    python train_dagger.py --report       # the table of all rounds so far

Each round:
1. Training data = base demos (easy wins with at most DAGGER_BASE_MAX_HITS hits, the
   best data from our tests) + EVERY correction tick recorded so far with play_dagger.py
   (only the ticks where you held a key; see game/demos.py, dagger="include").
   Round 0 uses no corrections. --weight W counts every correction tick W times
   (default DAGGER_CORRECTION_WEIGHT): corrections are rare but the most informative ticks.
2. Train DAGGER_EVAL_PILOTS pilots (training seeds 0, 1, 2; same setup as before: sees all
   20 asteroids, mirrored data, wall inputs). Seed 0 is saved as models/dagger_round<N>.pkl:
   that is the one you fly and correct next.
3. Fly each pilot on the 100 validation fields and score it:
       +1000 reach the top, -1000 wall, 0 timeout, DAGGER_HIT_PENALTY (-500) per hit,
   plus hit-free success (reach the top with 0 hits).
4. Append the round to results/dagger_rounds.csv and print all rounds.

Fair comparison: DAgger only "works" if it beats the same pilot trained on the same
amount of ordinary extra demos. With ~15-20 minutes of corrections that's hard to match
exactly; the table at least shows how many correction ticks each round used.
"""

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import config

FIELDS = ("round", "weight", "train_seed", "base_ticks", "dagger_ticks", "dagger_runs", "n", "top",
          "wall", "timeout", "hits", "hit_free", "score")


def score_runs(runs, hit_penalty):
    n = len(runs)
    count = lambda f: sum(1 for r in runs if f(r))
    top = count(lambda r: r["outcome"] == "win")
    wall = count(lambda r: r["outcome"] == "out_of_bounds")
    hits = sum(r["hits"] for r in runs)
    return dict(n=n, top=top, wall=wall, timeout=count(lambda r: r["outcome"] == "timeout"),
                hits=hits, hit_free=count(lambda r: r["outcome"] == "win" and r["hits"] == 0),
                score=(1000 * top - 1000 * wall + hit_penalty * hits) / n)


def load_round_data(base_max_hits, use_dagger, files=None, prune=None):
    """Base demos (+ every correction if use_dagger). prune: optional obs -> obs applied to
    every tick, as in load_demos (used by final_test.py's pruned DAgger conditions)."""
    from game.demos import load_demos
    base = load_demos(files, difficulty="easy", max_hits=base_max_hits, prune=prune)
    if not use_dagger:
        return base, 0, 0
    corr = load_demos(files, difficulty="easy", dagger="only", prune=prune)
    if len(corr.y) == 0:
        return base, 0, 0
    offset = len(base.run_info)
    both = base._replace(X=np.vstack([base.X, corr.X]), y=np.concatenate([base.y, corr.y]),
                         runs=np.concatenate([base.runs, corr.runs + offset]),
                         prev=np.concatenate([base.prev, corr.prev]),
                         ticks=np.concatenate([base.ticks, corr.ticks]),
                         run_info=base.run_info + corr.run_info)
    return both, len(corr.y), len(corr.run_info)


def train_and_score(rnd, seed, seeds, base_max_hits, hit_penalty, out_model, files=None,
                    weight=1.0):
    from evaluate import run_episode
    from game.demos import with_mirrored
    from game.pilot import BCPilot
    data, dagger_ticks, dagger_runs = load_round_data(base_max_hits, rnd > 0, files)
    pilot = BCPilot(seed=seed, wall_inputs=True, correction_weight=weight).fit(with_mirrored(data))
    if seed == 0:
        pilot.save(out_model)
    runs = [run_episode(pilot, s, "easy") for s in seeds]
    row = dict(round=rnd, weight=weight, train_seed=seed, base_ticks=len(data.y) - dagger_ticks,
               dagger_ticks=dagger_ticks, dagger_runs=dagger_runs)
    row.update(score_runs(runs, hit_penalty))
    return row


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        rows = [{k: (float(v) if k in ("score", "weight") else int(v)) for k, v in r.items()}
                for r in csv.DictReader(f)]
    for r in rows:
        r.setdefault("weight", 1.0)          # files from before the weight column
    return rows


def report(rows):
    print(f"\n{'round':>5s} {'weight':>6s} {'corrections':>12s} {'score':>7s} {'(pilots)':>18s} "
          f"{'top':>5s} {'wall':>5s} {'tmout':>5s} {'hits/run':>8s} {'hit-free':>8s}")
    for rnd, wt in sorted({(r["round"], r["weight"]) for r in rows}):
        rs = [r for r in rows if r["round"] == rnd and r["weight"] == wt]
        n = sum(r["n"] for r in rs)
        per = "/".join(f"{r['score']:.0f}" for r in sorted(rs, key=lambda r: r["train_seed"]))
        corr = f"{rs[0]['dagger_ticks']} ticks"
        print(f"{rnd:5d} {wt:5g}x {corr:>12s} {np.mean([r['score'] for r in rs]):7.0f} {per:>18s} "
              f"{sum(r['top'] for r in rs) / n:5.0%} {sum(r['wall'] for r in rs) / n:5.0%} "
              f"{sum(r['timeout'] for r in rs) / n:5.0%} {sum(r['hits'] for r in rs) / n:8.2f} "
              f"{sum(r['hit_free'] for r in rs) / n:8.1%}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--round", type=int, help="round number (0 = no corrections)")
    ap.add_argument("--n", type=int, help="fly only the first n validation fields")
    ap.add_argument("--pilots", type=int, default=config.DAGGER_EVAL_PILOTS)
    ap.add_argument("--out", default="results/dagger_rounds.csv")
    ap.add_argument("--weight", type=float, default=config.DAGGER_CORRECTION_WEIGHT,
                    help="count each correction tick this many times in training")
    ap.add_argument("--report", action="store_true", help="only print the table")
    args = ap.parse_args(argv)
    if args.report:
        report(read_rows(args.out))
        return 0
    if args.round is None:
        ap.error("give --round N (or --report)")

    seeds = list(config.VALIDATION_SEEDS)[: args.n] if args.n else list(config.VALIDATION_SEEDS)
    tag = "" if args.weight == config.DAGGER_CORRECTION_WEIGHT else f"_w{args.weight:g}"
    model = f"models/dagger_round{args.round}{tag}.pkl"
    t0 = time.time()
    jobs = [(args.round, s, seeds, config.DAGGER_BASE_MAX_HITS, config.DAGGER_HIT_PENALTY, model,
             None, args.weight) for s in range(args.pilots)]
    if args.pilots == 1:
        rows = [train_and_score(*jobs[0])]
    else:
        with ProcessPoolExecutor(max_workers=args.pilots) as pool:
            rows = list(pool.map(train_and_score, *zip(*jobs)))
    old = [r for r in read_rows(args.out)                                 # rerun replaces
           if (r["round"], r["weight"]) != (args.round, args.weight)]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in old + rows:
            w.writerow({k: r[k] for k in FIELDS})
    print(f"Round {args.round} (weight {args.weight:g}x): {rows[0]['dagger_ticks']} correction ticks from "
          f"{rows[0]['dagger_runs']} runs; saved {model} ({time.time() - t0:.0f} s)")
    report(read_rows(args.out))
    print(f"\nNext: python play_dagger.py --player <you> --pilot {model}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

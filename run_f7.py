"""
F7: do pilots that see only k asteroids fly better when a human-trained focus model
picks those k, instead of a hand-made rule or chance?

For every (rule, k) and every training seed:
    1. load the human demos, pruning each tick's observation with that rule and k
       (so the pilot trains on exactly the view it will fly with)
    2. train a behavior cloning pilot (mirrored data, wall inputs: the best setup so far)
    3. fly it on the validation fields, pruning the same way every tick
"all" (sees all 20 nearest asteroids) is the baseline.

    python run_f7.py                       # full sweep, ~1-2 h on one core
    python run_f7.py --jobs 4              # use 4 CPU cores
    python run_f7.py --rules all focus --ks 3 --train-seeds 1 --n 20    # quick check
    python run_f7.py --report              # only print the table from the results file
    python run_f7.py --max-hits 1 --out results/f7_sweep_clean.csv   # clean demos only
    python run_f7.py --kind knn --compact --rules all focus --ks 5 --train-seeds 1 \
        --max-hits 1 --out results/f7_knn.csv      # nearest-neighbor pilot (side experiment)
    python run_f7.py --runs 15 30 60 0 --ks 5 --train-seeds 10 --max-hits 1 \
        --out results/f7_curve.csv                 # learning curve: 15/30/60/all demo runs

--runs: train each pilot on only N demo runs (0 = all of them), picked at random by
training seed, so every rule with the same seed trains on the same runs. train_seconds
is the time to fit the pilot alone (no flying).

Results go to results/f7_sweep.csv, one row per pilot, written as each one finishes.
Rerunning skips pilots already in the file, so an interrupted sweep picks up where it
stopped (delete the file, or use --out, to start over).

Table: per (rule, k), the pilots' flights are pooled. success = share of runs that crossed
the top (95% interval over all pooled runs); "pilots" lists each pilot's own success rate,
because pilots trained with different seeds can differ a lot.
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

RULES = ("all", "focus", "min_approach", "closest_now", "random")
FIELDS = ("rule", "k", "train_seed", "n", "wins", "hits_total", "hit_free_wins",
          "out_of_bounds", "timeout", "train_examples", "seconds", "runs", "train_seconds")
DEFAULTS = {"runs": "0", "train_seconds": "nan"}   # older results files lack these columns


def settings_list(rules, ks):
    """(rule, k) pairs; 'all' has no k (stored as 0)."""
    out = []
    for rule in rules:
        if rule == "all":
            out.append(("all", 0))
        else:
            out.extend((rule, k) for k in ks)
    return out


def run_one(rule, k, train_seed, seeds, difficulty, focus_path, demo_files=None, max_hits=None,
            kind="mlp", compact=False, n_runs=0):
    """Train one pruned pilot and fly it. Returns a result row (dict)."""
    from evaluate import prune, run_episode
    from game.demos import load_demos, take_runs, with_mirrored
    from game.pilot import BCPilot

    t0 = time.time()
    focus_model = None
    if rule == "focus":
        from game.focus import FocusModel
        focus_model = FocusModel.load(focus_path)
    kk = None if rule == "all" else k
    train_rng = np.random.default_rng(1000 + train_seed)        # only used by "random"
    data = load_demos(demo_files, difficulty=difficulty, max_hits=max_hits,
                      prune=lambda obs: prune(obs, rule, kk, train_rng, focus_model))
    if n_runs:
        data = take_runs(data, n_runs, seed=train_seed)
    data = with_mirrored(data)
    t_fit = time.time()
    pilot = BCPilot(seed=train_seed, wall_inputs=True, kind=kind, compact=compact,
                    n_neighbors=config.PILOT_KNN_NEIGHBORS).fit(data)
    train_seconds = round(time.time() - t_fit, 1)

    fly_rng = np.random.default_rng(2000 + train_seed)
    runs = [run_episode(pilot, s, difficulty, rule, kk, fly_rng, focus_model) for s in seeds]
    return dict(rule=rule, k=k, train_seed=train_seed, n=len(runs),
                wins=sum(r["outcome"] == "win" for r in runs),
                hits_total=sum(r["hits"] for r in runs),
                hit_free_wins=sum(r["outcome"] == "win" and r["hits"] == 0 for r in runs),
                out_of_bounds=sum(r["outcome"] == "out_of_bounds" for r in runs),
                timeout=sum(r["outcome"] == "timeout" for r in runs),
                train_examples=len(data.y), seconds=round(time.time() - t0, 1),
                runs=n_runs, train_seconds=train_seconds)


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        rows = [{**DEFAULTS, **row} for row in csv.DictReader(f)]
    return [{k: (v if k == "rule" else float(v) if k in ("seconds", "train_seconds") else int(v))
             for k, v in row.items()} for row in rows]


def append_row(path, row):
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row[k] for k in FIELDS})


def report(rows):
    """Print one line per (demo runs, rule, k): pooled success with a 95% interval, hits
    per run, hit-free wins, score, mean training time, and each pilot's own success rate."""
    groups = {}
    for r in rows:
        groups.setdefault((r["runs"], r["rule"], r["k"]), []).append(r)
    order = {rule: i for i, rule in enumerate(RULES)}
    print(f"\n{'runs':>4s} {'rule':13s} {'k':>3s}  {'success [95%]':18s} {'hits/run':>8s} "
          f"{'hit-free':>8s} {'score':>6s}  {'out/timeout':>11s} {'fit s':>6s}  pilots")
    last = None
    for (runs, rule, k), rs in sorted(groups.items(),
                                      key=lambda kv: (kv[0][0] or 10**9, kv[0][2],
                                                      order.get(kv[0][1], 99))):
        if (runs, k) != last and last is not None:
            print()
        last = (runs, k)
        n = sum(r["n"] for r in rs)
        p = sum(r["wins"] for r in rs) / n
        half = 1.96 * math.sqrt(max(p * (1 - p), 1e-12) / n)
        hits = sum(r["hits_total"] for r in rs) / n
        clean = sum(r["hit_free_wins"] for r in rs) / n
        oob = sum(r["out_of_bounds"] for r in rs)
        to = sum(r["timeout"] for r in rs)
        score = (1000 * sum(r["wins"] for r in rs) - 1000 * oob
                 + config.SCORE_HIT_PENALTY * sum(r["hits_total"] for r in rs)) / n
        each = " ".join(f"{r['wins'] / r['n']:.0%}" for r in sorted(rs, key=lambda r: r["train_seed"]))
        kk = "-" if rule == "all" else str(k)
        fit = float(np.mean([r["train_seconds"] for r in rs]))
        nr = "all" if not runs else str(runs)
        print(f"{nr:>4s} {rule:13s} {kk:>3s}  {p:5.1%} [{max(0, p - half):.0%}-{min(1, p + half):.0%}]"
              f"{'':4s} {hits:8.2f} {clean:8.1%} {score:6.0f}  {oob:5d}/{to:<5d} {fit:6.1f}  {each}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--rules", nargs="+", default=list(RULES), choices=RULES)
    ap.add_argument("--ks", nargs="+", type=int, default=list(config.F7_KS))
    ap.add_argument("--train-seeds", type=int, default=config.F7_TRAIN_SEEDS,
                    help="pilots per setting (different random training starts)")
    ap.add_argument("--n", type=int, default=None, help="fly only the first n validation fields")
    ap.add_argument("--difficulty", default="easy")
    ap.add_argument("--max-hits", type=int, default=None,
                    help="train only on demo runs with at most this many hits (1 = clean demos)")
    ap.add_argument("--kind", default="mlp", choices=("mlp", "knn", "logreg"),
                    help="pilot function: neural net (default), nearest neighbors, or "
                         "logistic regression (use a separate --out per kind)")
    ap.add_argument("--compact", action="store_true",
                    help="move visible asteroids to the first slots (for knn after pruning)")
    ap.add_argument("--runs", nargs="+", type=int, default=[0],
                    help="train on only this many demo runs (0 = all); several = learning curve")
    ap.add_argument("--focus-model", default="models/focus.pkl")
    ap.add_argument("--out", default="results/f7_sweep.csv")
    ap.add_argument("--jobs", type=int, default=1, help="CPU cores to use")
    ap.add_argument("--report", action="store_true", help="only print the table")
    args = ap.parse_args(argv)

    if args.report:
        report(read_rows(args.out))
        return 0
    if "focus" in args.rules and not os.path.exists(args.focus_model):
        print(f"No focus model at {args.focus_model}; run  python train_focus.py  first.")
        return 1

    seeds = list(config.VALIDATION_SEEDS)
    seeds = seeds[: args.n] if args.n else seeds
    done = {(r["runs"], r["rule"], r["k"], r["train_seed"]) for r in read_rows(args.out)}
    jobs = [(nr, rule, k, s) for nr in args.runs for rule, k in settings_list(args.rules, args.ks)
            for s in range(args.train_seeds) if (nr, rule, k, s) not in done]
    print(f"{len(jobs)} pilots to train and fly ({len(done)} already in {args.out}), "
          f"{len(seeds)} fields each, {args.jobs} core(s)")

    t0 = time.time()
    def finished(row, i):
        append_row(args.out, row)
        print(f"[{i}/{len(jobs)}] runs={row['runs'] or 'all':<3} {row['rule']:12s} k={row['k']:<2d} seed {row['train_seed']}: "
              f"{row['wins']}/{row['n']} wins, {row['hits_total'] / row['n']:.2f} hits/run "
              f"({row['seconds']:.0f} s; {(time.time() - t0) / 60:.0f} min so far)", flush=True)

    if args.jobs <= 1:
        for i, (nr, rule, k, s) in enumerate(jobs, 1):
            finished(run_one(rule, k, s, seeds, args.difficulty, args.focus_model,
                             max_hits=args.max_hits, kind=args.kind, compact=args.compact,
                             n_runs=nr), i)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futs = [pool.submit(run_one, rule, k, s, seeds, args.difficulty, args.focus_model,
                                max_hits=args.max_hits, kind=args.kind, compact=args.compact,
                                n_runs=nr)
                    for nr, rule, k, s in jobs]
            for i, fut in enumerate(as_completed(futs), 1):
                finished(fut.result(), i)
    report(read_rows(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

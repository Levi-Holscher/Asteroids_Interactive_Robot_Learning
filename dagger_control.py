"""
Equal-ticks control for HG-DAgger: is it the corrections, or just more data?

    python dagger_control.py --ticks 6898          # match DAgger round 3's correction ticks

Trains pilots exactly like train_dagger.py (base demos, mirrored, wall inputs, extra ticks
counted DAGGER_CORRECTION_WEIGHT times), but the extra ticks are ORDINARY demos instead of
corrections: whole easy runs that reached the top with 2+ hits (the only easy demos not
already in the base data), sampled at random until there are at least --ticks of them.
Scores each pilot on the validation fields; writes results/dagger_control.csv.

Caveat: those extra runs had more hits than the base runs, so they are somewhat worse
demos. Flying ~7,000 ticks of fresh ordinary demos would be the cleanest control.
"""

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import config
from train_dagger import score_runs


def select_runs(data, keep_run):
    """DemoData with only the runs where keep_run[run_id] is True, renumbered from 0."""
    keep_ids = np.flatnonzero(keep_run)
    new_id = {old: i for i, old in enumerate(keep_ids)}
    rows = np.isin(data.runs, keep_ids)
    return data._replace(X=data.X[rows], y=data.y[rows], prev=data.prev[rows],
                         ticks=data.ticks[rows],
                         runs=np.array([new_id[r] for r in data.runs[rows]], dtype=np.int64),
                         run_info=[data.run_info[i] for i in keep_ids])


def load_control_data(n_ticks, sample_seed=0, files=None):
    """Base demos + ordinary extra runs (marked like corrections so they get the same weight)."""
    from game.demos import load_demos
    base = load_demos(files, difficulty="easy", max_hits=config.DAGGER_BASE_MAX_HITS)
    wins = load_demos(files, difficulty="easy")                 # all easy wins, any hits
    extra_pool = np.array([r["hits"] is not None and r["hits"] > config.DAGGER_BASE_MAX_HITS
                           for r in wins.run_info])
    order = np.random.default_rng(sample_seed).permutation(np.flatnonzero(extra_pool))
    chosen, total = [], 0
    for i in order:
        if total >= n_ticks:
            break
        chosen.append(i)
        total += wins.run_info[i]["ticks"]
    if total < n_ticks:
        print(f"warning: only {total} extra ticks available (asked for {n_ticks})")
    mask = np.zeros(len(wins.run_info), dtype=bool)
    mask[chosen] = True
    extra = select_runs(wins, mask)
    extra = extra._replace(run_info=[dict(r, dagger=True) for r in extra.run_info])
    offset = len(base.run_info)
    both = base._replace(X=np.vstack([base.X, extra.X]), y=np.concatenate([base.y, extra.y]),
                         runs=np.concatenate([base.runs, extra.runs + offset]),
                         prev=np.concatenate([base.prev, extra.prev]),
                         ticks=np.concatenate([base.ticks, extra.ticks]),
                         run_info=base.run_info + extra.run_info)
    return both, len(extra.y), len(extra.run_info)


def train_and_score(seed, n_ticks, weight, seeds, files=None):
    from evaluate import run_episode
    from game.demos import with_mirrored
    from game.pilot import BCPilot
    data, extra_ticks, extra_runs = load_control_data(n_ticks, sample_seed=seed, files=files)
    pilot = BCPilot(seed=seed, wall_inputs=True, correction_weight=weight).fit(with_mirrored(data))
    runs = [run_episode(pilot, s, "easy") for s in seeds]
    row = dict(train_seed=seed, weight=weight, base_ticks=len(data.y) - extra_ticks,
               extra_ticks=extra_ticks, extra_runs=extra_runs)
    row.update(score_runs(runs, config.DAGGER_HIT_PENALTY))
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--ticks", type=int, required=True, help="extra ordinary demo ticks to add")
    ap.add_argument("--weight", type=float, default=config.DAGGER_CORRECTION_WEIGHT)
    ap.add_argument("--pilots", type=int, default=config.DAGGER_EVAL_PILOTS)
    ap.add_argument("--n", type=int, help="fly only the first n validation fields")
    ap.add_argument("--out", default="results/dagger_control.csv")
    args = ap.parse_args(argv)
    seeds = list(config.VALIDATION_SEEDS)[: args.n] if args.n else list(config.VALIDATION_SEEDS)
    jobs = [(s, args.ticks, args.weight, seeds) for s in range(args.pilots)]
    with ProcessPoolExecutor(max_workers=args.pilots) as pool:
        rows = list(pool.map(train_and_score, *zip(*jobs)))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n = sum(r["n"] for r in rows)
    print(f"Control: base + {rows[0]['extra_ticks']} ordinary ticks ({args.weight:g}x), "
          f"{len(rows)} pilots x {len(seeds)} fields")
    per = " / ".join("%.0f" % r["score"] for r in rows)
    print(f"score {np.mean([r['score'] for r in rows]):.0f} ({per})  "
          f"top {sum(r['top'] for r in rows) / n:.0%}  wall {sum(r['wall'] for r in rows) / n:.0%}  "
          f"hits/run {sum(r['hits'] for r in rows) / n:.2f}  "
          f"hit-free {sum(r['hit_free'] for r in rows) / n:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

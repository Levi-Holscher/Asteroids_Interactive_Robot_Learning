"""
Final comparison for the paper: every pilot on the same fields, one row per flown run.

    python final_test.py --n 5 --pilots 2 --jobs 6      # dry run on 5 VALIDATION fields
    python final_test.py --jobs 6                       # full run on the validation fields
    python final_test.py --final --jobs 6               # THE test run (100 TEST fields, once)
    python final_test.py --final --report               # print the table again

The test fields (config.TEST_SEEDS) are used ONCE. Settings are frozen below and in
config.py (all tuned on the validation fields). Do not change anything after seeing test
numbers. --final refuses to start if results/final_test.csv exists; an interrupted run
continues with --final --resume (it only fills in pilots that are missing).

Conditions (learned pilots: 10 pilots each = training seeds 0-9):
    sees_all        all 20 nearest asteroids, clean human demos (= DAgger round 0)
    focus_5         top 5 by the human-trained focus model (models/focus.pkl)
    min_approach_5  top 5 by smallest predicted miss distance
    closest_now_5   top 5 nearest right now
    random_5        5 random asteroids
    dagger          sees all, clean demos + every human correction, corrections counted 3x
    autopilot       flies straight up, ignores asteroids (no training)
    random_actions  random keys (no training)

Every pilot is trained exactly as in run_f7.py / train_dagger.py: easy wins with at most
DAGGER_BASE_MAX_HITS hits, mirrored, wall inputs, neural net.

Per run we keep: outcome, hits, crossing time, and the impact speed of every hit, so the
table can show the plain score (+1000 top, -1000 wall, -500 per hit) and the
impact-speed score (each hit costs 1000 * (speed / MAX_SPEED)^2).
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import config

# (rule, k, use corrections). Frozen for the final comparison.
CONDITIONS = {
    "sees_all":       ("all", None, False),
    "focus_5":        ("focus", 5, False),
    "min_approach_5": ("min_approach", 5, False),
    "closest_now_5":  ("closest_now", 5, False),
    "random_5":       ("random", 5, False),
    "dagger":         ("all", None, True),
    # Added Dec 10, AFTER the main test run (results/final_test.csv), settings fixed before
    # flying and nothing tuned: the DAgger training data (clean demos + corrections 3x),
    # pruned to the top 5 by each rule. Corrections were collected while the pilot saw all
    # asteroids, so this is "pruned pilots trained on the DAgger data", not DAgger per rule.
    # Run:  python final_test.py --final --out results/final_test_dagger_pruned.csv
    #         --conditions dagger_focus_5 dagger_min_approach_5 dagger_closest_now_5 dagger_random_5
    "dagger_focus_5":        ("focus", 5, True),
    "dagger_min_approach_5": ("min_approach", 5, True),
    "dagger_closest_now_5":  ("closest_now", 5, True),
    "dagger_random_5":       ("random", 5, True),
}
MAIN_CONDITIONS = ("sees_all", "focus_5", "min_approach_5", "closest_now_5", "random_5", "dagger")
BASELINES = ("autopilot", "random_actions")
DIFFICULTY = "easy"
FIELDS = ("condition", "train_seed", "field_seed", "outcome", "hits", "time", "impact_speeds")


def train_pilot(condition, train_seed, focus_model, files=None):
    """Train one pilot for a learned condition (same recipe as run_f7 / train_dagger)."""
    from evaluate import prune
    from game.demos import load_demos, with_mirrored
    from game.pilot import BCPilot
    from train_dagger import load_round_data
    rule, k, dagger = CONDITIONS[condition]
    rng = np.random.default_rng(1000 + train_seed)               # as run_f7 (only "random" uses it)
    pruner = None if rule == "all" else (lambda obs: prune(obs, rule, k, rng, focus_model))
    if dagger:
        data, _, _ = load_round_data(config.DAGGER_BASE_MAX_HITS, True, files, prune=pruner)
        weight = config.DAGGER_CORRECTION_WEIGHT
    else:
        data = load_demos(files, difficulty=DIFFICULTY, max_hits=config.DAGGER_BASE_MAX_HITS,
                          prune=pruner)
        weight = 1.0
    return BCPilot(seed=train_seed, wall_inputs=True, correction_weight=weight).fit(with_mirrored(data))


def run_job(condition, train_seed, seeds, focus_path, files=None):
    """Train (if needed) and fly one pilot on every field. Returns one row per run."""
    from evaluate import AutopilotBaseline, RandomBaseline, run_episode
    focus_model = None
    if condition in BASELINES:
        policy = AutopilotBaseline() if condition == "autopilot" else RandomBaseline()
        rule, k = "all", None
    else:
        rule, k, _ = CONDITIONS[condition]
        if rule == "focus":
            from game.focus import FocusModel
            focus_model = FocusModel.load(focus_path)
        policy = train_pilot(condition, train_seed, focus_model, files)
    fly_rng = np.random.default_rng(2000 + train_seed)
    rows = []
    for s in seeds:
        r = run_episode(policy, s, DIFFICULTY, rule, k, fly_rng, focus_model)
        rows.append(dict(condition=condition, train_seed=train_seed, field_seed=s,
                         outcome=r["outcome"], hits=r["hits"], time=round(r["time"], 2),
                         impact_speeds=json.dumps([round(v, 4) for v in r["impact_speeds"]])))
    return rows


# ---------------------------------------------------------------- results file

def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return [dict(condition=r["condition"], train_seed=int(r["train_seed"]),
                     field_seed=int(r["field_seed"]), outcome=r["outcome"], hits=int(r["hits"]),
                     time=float(r["time"]), impact_speeds=json.loads(r["impact_speeds"]))
                for r in csv.DictReader(f)]


def append_rows(path, rows):
    new = not os.path.exists(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(r[k]) if k == "impact_speeds" and not isinstance(r[k], str)
                            else r[k]) for k in FIELDS})


def run_score(r):
    end = 1000 if r["outcome"] == "win" else -1000 if r["outcome"] == "out_of_bounds" else 0
    return end + config.SCORE_HIT_PENALTY * r["hits"]


def impact_score(r):
    end = 1000 if r["outcome"] == "win" else -1000 if r["outcome"] == "out_of_bounds" else 0
    return end - sum(1000 * (v / config.MAX_SPEED) ** 2 for v in r["impact_speeds"])


def summarize(rows):
    """Per condition: means over all runs, and a 95% interval on the score over pilots
    (learned conditions: each pilot's mean score is one data point) or over fields
    (baselines: one 'pilot')."""
    out = {}
    for cond in list(CONDITIONS) + list(BASELINES):
        rs = [r for r in rows if r["condition"] == cond]
        if not rs:
            continue
        pilots = sorted({r["train_seed"] for r in rs})
        unit = ([np.mean([run_score(r) for r in rs if r["train_seed"] == p]) for p in pilots]
                if len(pilots) > 1 else [run_score(r) for r in rs])
        half = 1.96 * np.std(unit, ddof=1) / math.sqrt(len(unit)) if len(unit) > 1 else float("nan")
        wins = [r for r in rs if r["outcome"] == "win"]
        speeds = [v for r in rs for v in r["impact_speeds"]]
        out[cond] = dict(
            pilots=len(pilots), runs=len(rs),
            success=len(wins) / len(rs),
            wall=sum(r["outcome"] == "out_of_bounds" for r in rs) / len(rs),
            hits=np.mean([r["hits"] for r in rs]),
            hit_free=sum(r["hits"] == 0 for r in wins) / len(rs),
            win_time=np.mean([r["time"] for r in wins]) if wins else float("nan"),
            impact_speed=np.mean(speeds) if speeds else float("nan"),
            score=np.mean([run_score(r) for r in rs]), score_ci=half,
            impact_score=np.mean([impact_score(r) for r in rs]))
    return out


def report(rows, label):
    print(f"\n{label}")
    print(f"{'condition':15s} {'pilots':>6s} {'success':>7s} {'wall':>5s} {'hits':>5s} "
          f"{'hit-free':>8s} {'time s':>6s} {'impact v':>8s} {'score [95%]':>16s} {'impact score':>12s}")
    for cond, s in summarize(rows).items():
        print(f"{cond:15s} {s['pilots']:6d} {s['success']:7.0%} {s['wall']:5.0%} {s['hits']:5.2f} "
              f"{s['hit_free']:8.0%} {s['win_time']:6.1f} {s['impact_speed']:8.3f} "
              f"{s['score']:7.0f} +- {s['score_ci']:4.0f}  {s['impact_score']:12.0f}")


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--final", action="store_true",
                    help="use the 100 TEST fields (once!). Without it: validation fields")
    ap.add_argument("--resume", action="store_true", help="with --final: finish an interrupted run")
    ap.add_argument("--pilots", type=int, default=10, help="pilots (training seeds) per condition")
    ap.add_argument("--n", type=int, help="fly only the first n fields (dry runs; not with --final)")
    ap.add_argument("--conditions", nargs="+", choices=list(CONDITIONS) + list(BASELINES),
                    default=list(MAIN_CONDITIONS) + list(BASELINES))
    ap.add_argument("--focus-model", default="models/focus.pkl")
    ap.add_argument("--out", help="results file (default results/final_test.csv with --final, "
                                  "else results/final_validation.csv)")
    ap.add_argument("--jobs", type=int, default=1, help="CPU cores to use")
    ap.add_argument("--report", action="store_true", help="only print the table")
    args = ap.parse_args(argv)

    out = args.out or ("results/final_test.csv" if args.final else "results/final_validation.csv")
    label = ("TEST fields" if args.final else "validation fields") + f" ({out})"
    if args.report:
        report(read_rows(out), label)
        return 0
    if args.final and args.n:
        ap.error("--final always uses all 100 test fields")
    if args.final and os.path.exists(out) and not args.resume:
        print(f"{out} already exists: the test fields are used once. "
              f"Use --final --report to see it, or --final --resume to finish an interrupted run.")
        return 1
    if any(CONDITIONS.get(c, ("",))[0] == "focus" for c in args.conditions) \
            and not os.path.exists(args.focus_model):
        print(f"No focus model at {args.focus_model}; run  python train_focus.py  first.")
        return 1

    seeds = list(config.TEST_SEEDS if args.final else config.VALIDATION_SEEDS)
    seeds = seeds[: args.n] if args.n else seeds
    done = {(r["condition"], r["train_seed"]) for r in read_rows(out)}
    jobs = [(c, s) for c in args.conditions
            for s in ([0] if c in BASELINES else range(args.pilots)) if (c, s) not in done]
    print(f"{label}: {len(jobs)} pilots to fly ({len(done)} already done), "
          f"{len(seeds)} fields each, {args.jobs} core(s)")

    t0 = time.time()
    def finished(rows, i):
        append_rows(out, rows)
        r0 = rows[0]
        wins = sum(r["outcome"] == "win" for r in rows)
        print(f"[{i}/{len(jobs)}] {r0['condition']:15s} pilot {r0['train_seed']}: "
              f"{wins}/{len(rows)} top, {np.mean([r['hits'] for r in rows]):.2f} hits/run "
              f"({(time.time() - t0) / 60:.0f} min so far)", flush=True)

    if args.jobs <= 1:
        for i, (c, s) in enumerate(jobs, 1):
            finished(run_job(c, s, seeds, args.focus_model), i)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futs = [pool.submit(run_job, c, s, seeds, args.focus_model) for c, s in jobs]
            for i, fut in enumerate(as_completed(futs), 1):
                finished(fut.result(), i)
    report(read_rows(out), label)
    return 0


if __name__ == "__main__":
    sys.exit(main())

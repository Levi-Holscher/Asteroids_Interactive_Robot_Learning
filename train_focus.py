"""
Train the focus model on everyone's freeze-frame marks and check how well it agrees with
people on runs it never saw (tasks F5, F6).

    python train_focus.py                 # all data/marks_*.sqlite -> models/focus.pkl
    python train_focus.py --folds 5 --out models/focus.pkl

What it prints
--------------
1. Held-out agreement. Runs are split into --folds groups; the model is trained on all but
   one group and scored on the left-out group, for every group in turn (so every frame is
   scored by a model that never saw its run). For each rule and k:
     all marked in top k  share of frames where EVERY asteroid the person marked is among
                          the rule's top k. The headline number: if the pilot is shown only
                          those k, does it see everything the person said matters?
     marked rocks caught  share of all marked asteroids that are in the top k
   The rules: focus (this model), min_approach (smallest predicted miss distance d_min),
   closest_now (smallest gap right now), random.
2. Learning curve: held-out "all marked in top MAIN_K" (config.MAIN_K, the main pruning
   level) when training on 25/50/75/100% of the
   training runs. Still rising at 100% = more marks would help.
3. The model's weights (which inputs it relies on).
Then it trains one final model on ALL marks and saves it.
"""

import argparse
import sys

import numpy as np

import config
from game.focus import (RULES, FocusModel, agreement, frames_to_rows, load_mark_frames,
                        run_folds)

KS = (1, 2, 3, 5, 10)


def held_out_agreement(frames, n_folds, ks, C, seed=0, train_share=1.0):
    """{(rule, k): {"all_caught", "recall", "precision", "frames"}} pooled over all
    held-out folds."""
    totals = {}
    rng = np.random.default_rng(seed)
    for train, test in run_folds(frames, n_folds, seed):
        if train_share < 1.0:
            runs = sorted({f.run for f in train})
            keep = set(map(tuple, rng.permutation(np.array(runs, dtype=object))
                           [:max(1, round(train_share * len(runs)))].tolist()))
            train = [f for f in train if f.run in keep]
        X, y = frames_to_rows(train)
        if len(set(y.tolist())) < 2:
            continue
        model = FocusModel(C=C, seed=seed).fit(X, y)
        for rule in RULES:
            for k in ks:
                counts = agreement(test, rule, k, model=model, seed=seed)["counts"]
                t = totals.setdefault((rule, k), [0, 0, 0, 0, 0])
                for i, c in enumerate(counts):
                    t[i] += c
    nan = float("nan")
    return {key: {"all_caught": a / n if n else nan, "recall": c / m if m else nan,
                  "precision": c / p if p else nan, "frames": n}
            for key, (a, n, c, m, p) in totals.items()}


def print_table(res, ks, field):
    print("  rule          " + "".join(f"  k={k:<4d}" for k in ks))
    for rule in RULES:
        print(f"  {rule:13s}" + "".join(f"  {res[(rule, k)][field]:.2f}  " for k in ks))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--folds", type=int, default=config.FOCUS_FOLDS)
    ap.add_argument("--C", type=float, default=config.FOCUS_C,
                    help="logistic regression strength (smaller = simpler model)")
    ap.add_argument("--out", default="models/focus.pkl")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args(argv)

    frames, dropped = load_mark_frames(data_dir=args.data_dir)
    if not frames:
        print("No marks found (data/marks_*.sqlite). Mark some frames with mark.py first.")
        return 1
    X, y = frames_to_rows(frames)
    runs = {f.run for f in frames}
    markers = sorted({f.marker for f in frames})
    print(f"{len(frames)} marked frames from {len(runs)} runs, markers: {', '.join(markers)}")
    print(f"{len(y)} asteroid rows, {int(y.sum())} marked"
          + (f" ({dropped} marked asteroid(s) were outside the nearest {frames[0].obs.K} and lost)"
             if dropped else ""))

    res = held_out_agreement(frames, args.folds, KS, args.C)
    print(f"\nHeld-out agreement with the marks ({args.folds} folds, split by run; "
          f"{res[('focus', 1)]['frames']} frames with at least one mark)")
    print("\nAll marked rocks in the top k (share of frames)")
    print_table(res, KS, "all_caught")
    print("\nMarked rocks caught in the top k (share of marked rocks)")
    print_table(res, KS, "recall")

    k = config.MAIN_K
    print(f"\nLearning curve: held-out 'all marked in top {k}' vs share of training runs used")
    for share in (0.25, 0.5, 0.75, 1.0):
        r = held_out_agreement(frames, args.folds, (k,), args.C, train_share=share)
        print(f"  {share:4.0%} of runs: focus {r[('focus', k)]['all_caught']:.2f}"
              f"   (min_approach {r[('min_approach', k)]['all_caught']:.2f})")

    model = FocusModel(C=args.C).fit(X, y)
    print("\nWeights of the final model (inputs standardized; + = makes 'relevant' more likely)")
    for name, w in sorted(model.weights().items(), key=lambda kv: -abs(kv[1])):
        print(f"  {name:13s} {w:+.2f}")
    model.save(args.out)
    print(f"\nSaved {args.out} (trained on all {len(frames)} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

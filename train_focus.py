"""
Train the focus model on everyone's freeze-frame marks and check how well it agrees with
people on runs it never saw (tasks F5, F6).

    python train_focus.py                 # all data/marks_*.sqlite -> models/focus.pkl
    python train_focus.py --folds 5 --out models/focus.pkl

What it prints
--------------
1. Held-out agreement. Runs are split into --folds groups; the model is trained on all but
   one group and scored on the left-out group, for every group in turn (so every frame is
   scored by a model that never saw its run). Each rule's top-k picks are compared with the
   marks: precision = share of picks that were marked, recall = share of marks that were picked.
   The rules: focus (this model), min_approach (smallest predicted miss distance d_min),
   closest_now (smallest gap right now), random.
2. Learning curve: held-out precision at k=1 when training on 25/50/75/100% of the
   training runs. Still rising at 100% = more marks would help.
3. The model's weights (which inputs it relies on).
Then it trains one final model on ALL marks and saves it.
"""

import argparse
import sys

import numpy as np

import config
from game.focus import (FOCUS_INPUTS, RULES, FocusModel, agreement, frames_to_rows,
                        load_mark_frames, run_folds)


def held_out_agreement(frames, n_folds, ks, C, seed=0, train_share=1.0):
    """{(rule, k): {"precision", "recall", "frames"}} pooled over all held-out folds."""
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
                a = agreement(test, rule, k, model=model, seed=seed)
                t = totals.setdefault((rule, k), [0.0, 0.0, 0])
                # pool by frame count so small folds don't count as much as big ones
                t[0] += a["precision"] * a["frames"] if a["frames"] else 0
                t[1] += a["recall"] * a["frames"] if a["frames"] else 0
                t[2] += a["frames"]
    return {key: {"precision": p / n, "recall": r / n, "frames": n} if n else
            {"precision": float("nan"), "recall": float("nan"), "frames": 0}
            for key, (p, r, n) in totals.items()}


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

    ks = (1, 2, 3)
    print(f"\nHeld-out agreement with the marks ({args.folds} folds, split by run)")
    res = held_out_agreement(frames, args.folds, ks, args.C)
    print("  rule          " + "  ".join(f"k={k}: prec  rec " for k in ks))
    for rule in RULES:
        cells = "  ".join(f"     {res[(rule, k)]['precision']:.2f}  {res[(rule, k)]['recall']:.2f}"
                          for k in ks)
        print(f"  {rule:12s}{cells}")
    print(f"  ({res[('focus', 1)]['frames']} frames with at least one mark were scored)")

    print("\nLearning curve: held-out precision at k=1 vs share of training runs used")
    for share in (0.25, 0.5, 0.75, 1.0):
        r = held_out_agreement(frames, args.folds, (1,), args.C, train_share=share)
        print(f"  {share:4.0%} of runs: focus {r[('focus', 1)]['precision']:.2f}"
              f"   (min_approach {r[('min_approach', 1)]['precision']:.2f})")

    model = FocusModel(C=args.C).fit(X, y)
    print("\nWeights of the final model (inputs standardized; + = makes 'relevant' more likely)")
    for name, w in sorted(model.weights().items(), key=lambda kv: -abs(kv[1])):
        print(f"  {name:12s} {w:+.2f}")
    model.save(args.out)
    print(f"\nSaved {args.out} (trained on all {len(frames)} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

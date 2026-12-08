"""
Train a behavior cloning pilot on recorded human demos and save it.

    python train_bc.py                                  # easy, mirrored, -> models/bc_easy.pkl
    python train_bc.py --difficulty easy --no-mirror --out models/bc_plain.pkl
    python train_bc.py --seed 2                         # a different random start
    python train_bc.py --wall-inputs                    # + "seconds until each wall" inputs
                                                        #   -> models/bc_easy_wall.pkl

Then fly it:  python evaluate.py --pilot models/bc_easy.pkl
Watch it:     python viz_runs.py --pilot models/bc_easy.pkl --seeds 950000 950001

Settings that tested best on easy (Dec 7, 50 validation fields): one hidden layer of 64,
alpha 0.1, 15 passes, mirrored data, no memory of the last action (memory made the pilot
copy its previous action and stall: the "copycat" problem). With recovery demos
(play.py --random-start) in the data, --wall-inputs raised success from ~68% to ~79%
(3 training seeds); without recovery demos it made no difference.
"""

import argparse
import time

from game.demos import load_demos, with_mirrored
from game.pilot import BCPilot


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--difficulty", default="easy", help="train on runs of this difficulty ('all' = every run)")
    ap.add_argument("--no-mirror", action="store_true", help="don't add left-right mirrored copies")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random-starts", choices=["include", "exclude", "only"], default="include",
                    help="recovery runs from play.py --random-start (default: include)")
    ap.add_argument("--wall-inputs", action="store_true",
                    help="also give the pilot 'seconds until each wall' inputs (see game/pilot.py)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    data = load_demos(difficulty=None if args.difficulty == "all" else args.difficulty,
                      random_starts=args.random_starts)
    n_runs = len(data.run_info)
    n_rec = sum(r["random_start"] for r in data.run_info)
    if not args.no_mirror:
        data = with_mirrored(data)
    print(f"{n_runs} winning runs ({n_rec} recovery starts), {len(data.y):,} examples"
          f"{' (incl. mirrored)' if not args.no_mirror else ''}")
    pilot = BCPilot(seed=args.seed, wall_inputs=args.wall_inputs).fit(data)
    out = args.out or f"models/bc_{args.difficulty}{'_wall' if args.wall_inputs else ''}.pkl"
    pilot.save(out)
    print(f"saved {out}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

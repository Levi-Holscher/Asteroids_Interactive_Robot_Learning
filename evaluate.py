"""
Evaluation (P5): fly a pilot on held-out asteroid fields and report how it did.

    python evaluate.py --pilot models/bc_easy.pkl                      # validation seeds
    python evaluate.py --pilot models/bc_easy.pkl --prune closest_now --k 3
    python evaluate.py --baseline autopilot                            # simple baselines
    python evaluate.py --pilot models/bc_easy.pkl --seeds test         # final paper run (once!)

Seeds: tuning uses config.VALIDATION_SEEDS; the final comparison uses config.TEST_SEEDS,
once, at the end. Neither set was ever used for demos (the recorder refuses to record on them).

Reported per condition (95% confidence intervals from a normal approximation / bootstrap):
    success rate  share of runs that crossed the top
    hits          mean asteroid hits per run (all runs)
    hit-free wins share of runs that won with 0 hits
    time          mean seconds per winning run
    outcomes      counts of win / out_of_bounds / timeout
"""

import argparse
import math
import time

import numpy as np

import config
from game.observation import build_observation
from game.sim import Action, AsteroidGame

PRUNE_RULES = ("all", "closest_now", "min_approach", "random", "focus")


# ----------------------------------------------------------------------------
# Pruning: which asteroid slots the pilot is allowed to see
# ----------------------------------------------------------------------------
def prune(obs, rule="all", k=None, rng=None, focus_model=None):
    """Return obs with only k slots visible, chosen by `rule`. Slots are already
    nearest-first, so 'closest_now' = the first k real slots.

    Rules:
        closest_now   smallest gap right now
        min_approach  smallest predicted miss distance d_min over the look-ahead (straight-line
                      motion), ties by earlier t*. Not "soonest to hit": among rocks on a
                      collision course it prefers the most head-on one. (Was called "soonest".)
        random        k random visible slots
        focus         the k slots the focus model (game/focus.py) scores highest;
                      needs focus_model= (load with FocusModel.load("models/focus.pkl"))"""
    from game.observation import AST_COLUMNS, with_mask
    if rule == "all" or k is None:
        return obs
    real = np.flatnonzero(obs.mask)
    if len(real) <= k:
        return obs
    if rule == "closest_now":
        keep_idx = real[:k]
    elif rule == "min_approach":
        # smallest predicted miss distance first, ties by earlier t*
        d_min = obs.ast[real, AST_COLUMNS.index("d_min")]
        t_star = obs.ast[real, AST_COLUMNS.index("t_star")]
        keep_idx = real[np.lexsort((t_star, d_min))[:k]]
    elif rule == "random":
        keep_idx = (rng or np.random.default_rng()).choice(real, size=k, replace=False)
    elif rule == "focus":
        if focus_model is None:
            raise ValueError("rule 'focus' needs focus_model= (run train_focus.py first)")
        p = focus_model.probs(obs)
        keep_idx = real[np.argsort(-p[real], kind="stable")[:k]]
    else:
        raise ValueError(f"unknown prune rule {rule!r}; choose from {PRUNE_RULES}")
    keep = np.zeros_like(obs.mask, dtype=bool)
    keep[keep_idx] = True
    return with_mask(obs, keep)


# ----------------------------------------------------------------------------
# Simple baselines (no learning)
# ----------------------------------------------------------------------------
class AutopilotBaseline:
    """Points up, burns to cruise speed, coasts. Ignores asteroids entirely."""
    def act_game(self, game):
        h = game.ship.heading
        err = (math.pi / 2 - h + math.pi) % (2 * math.pi) - math.pi
        half_step = math.radians(game.s["ROTATE_STEP_DEG"]) / 2
        turn = 0 if abs(err) < half_step else (1 if err > 0 else -1)
        return Action(turn, turn == 0 and game.ship.vy < 0.3)


class RandomBaseline:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.current = Action()

    def act_game(self, game):
        if game.tick % 5 == 0:          # hold each random choice for 0.25 s
            from game.sim import ACTIONS
            self.current = ACTIONS[self.rng.integers(len(ACTIONS))]
        return self.current


# ----------------------------------------------------------------------------
# Running episodes
# ----------------------------------------------------------------------------
def run_episode(policy, seed, difficulty, rule="all", k=None, rng=None, focus_model=None):
    """Fly one run. `policy` is a pilot with .act(obs) or a baseline with .act_game(game)."""
    game = AsteroidGame(seed=seed, difficulty=difficulty)
    if hasattr(policy, "reset"):
        policy.reset()
    while not game.done:
        if hasattr(policy, "act_game"):
            action = policy.act_game(game)
        else:
            obs = build_observation(game.get_state(), game.s)
            action = policy.act(prune(obs, rule, k, rng, focus_model))
        game.step(action)
    return dict(seed=seed, outcome=game.outcome, hits=game.hits, time=game.t, fuel=game.fuel,
                impact_speeds=list(game.impact_speeds))


def summarize(results):
    n = len(results)
    wins = np.array([r["outcome"] == "win" for r in results], dtype=float)
    hits = np.array([r["hits"] for r in results], dtype=float)
    clean = np.array([r["outcome"] == "win" and r["hits"] == 0 for r in results], dtype=float)
    win_times = np.array([r["time"] for r in results if r["outcome"] == "win"])

    def prop_ci(x):            # proportion with a 95% normal-approximation interval
        p = x.mean()
        half = 1.96 * math.sqrt(max(p * (1 - p), 1e-12) / n)
        return p, max(0.0, p - half), min(1.0, p + half)

    def mean_ci(x):            # mean with a 95% bootstrap interval
        if len(x) == 0:
            return float("nan"), float("nan"), float("nan")
        boot = np.random.default_rng(0).choice(x, size=(2000, len(x))).mean(axis=1)
        return x.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)

    outcomes = {o: sum(r["outcome"] == o for r in results)
                for o in ("win", "out_of_bounds", "timeout")}
    return dict(n=n, success=prop_ci(wins), hits=mean_ci(hits), hit_free=prop_ci(clean),
                win_time=mean_ci(win_times), outcomes=outcomes)


def format_summary(name, s):
    f = lambda t, pct=False: (f"{100*t[0]:5.1f}% [{100*t[1]:.0f}-{100*t[2]:.0f}]" if pct
                              else f"{t[0]:5.2f} [{t[1]:.2f}-{t[2]:.2f}]")
    o = s["outcomes"]
    return (f"{name:<28} n={s['n']:3d}  success {f(s['success'], True)}  "
            f"hits {f(s['hits'])}  hit-free wins {f(s['hit_free'], True)}  "
            f"win time {f(s['win_time'])} s  "
            f"(win {o['win']} / out {o['out_of_bounds']} / timeout {o['timeout']})")


def evaluate(policy, seeds, difficulty, rule="all", k=None, seed=0, focus_model=None):
    rng = np.random.default_rng(seed)
    return summarize([run_episode(policy, s, difficulty, rule, k, rng, focus_model)
                      for s in seeds])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", help="saved pilot (.pkl) from train_bc.py")
    ap.add_argument("--baseline", choices=["autopilot", "random"])
    ap.add_argument("--difficulty", default="easy")
    ap.add_argument("--seeds", choices=["validation", "test"], default="validation")
    ap.add_argument("--n", type=int, help="use only the first n seeds (quick checks)")
    ap.add_argument("--prune", choices=PRUNE_RULES, default="all")
    ap.add_argument("--k", type=int, help="asteroids kept visible when pruning")
    ap.add_argument("--focus-model", default="models/focus.pkl",
                    help="focus model for --prune focus (from train_focus.py)")
    args = ap.parse_args(argv)

    seeds = config.TEST_SEEDS if args.seeds == "test" else config.VALIDATION_SEEDS
    seeds = seeds[: args.n] if args.n else seeds
    if args.pilot:
        from game.pilot import BCPilot
        policy, name = BCPilot.load(args.pilot), args.pilot
        if args.prune != "all":
            name += f" [{args.prune} k={args.k}]"
    elif args.baseline == "autopilot":
        policy, name = AutopilotBaseline(), "autopilot (ignores asteroids)"
    elif args.baseline == "random":
        policy, name = RandomBaseline(), "random actions"
    else:
        ap.error("give --pilot or --baseline")
    t0 = time.time()
    focus_model = None
    if args.prune == "focus":
        from game.focus import FocusModel
        focus_model = FocusModel.load(args.focus_model)
    s = evaluate(policy, seeds, args.difficulty, args.prune, args.k, focus_model=focus_model)
    print(format_summary(name, s))
    print(f"({args.seeds} seeds, {args.difficulty}, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

"""Side analysis (Dec 9). Run from the repo folder:  python impact_score.py

Rescore runs with damage = c * (relative impact speed)^2, c = 1000 / MAX_SPEED^2.
+1000 reach the top, -1000 wall, minus damage per hit. Impact speed = |v_ship - v_rock|
on the tick before the rock turned spent (same rule for live runs and recorded demos)."""
import glob, math, sys
import numpy as np
sys.path.insert(0, ".")
import config
from evaluate import AutopilotBaseline, RandomBaseline
from game.observation import build_observation, state_from_step
from game.pilot import BCPilot
from game.recorder import load_episode
from game.sim import AsteroidGame

C = 1000 / config.MAX_SPEED ** 2


def impacts(prev, cur):
    """Relative speeds of rocks that turned spent between two states."""
    was = {a["id"]: a for a in prev["asteroids"] if not a["spent"]}
    now = {a["id"] for a in cur["asteroids"] if a["spent"]}
    sv = prev["ship"]
    out = [math.hypot(sv["vx"] - was[i]["vx"], sv["vy"] - was[i]["vy"]) for i in now if i in was]
    return [max(out)] if out else []        # one hit event = the hardest of the rocks touched


def fly(policy, seed):
    g = AsteroidGame(seed=seed, difficulty="easy")
    if hasattr(policy, "reset"):
        policy.reset()
    prev, speeds = g.get_state(), []
    while not g.done:
        a = policy.act_game(g) if hasattr(policy, "act_game") else policy.act(build_observation(prev, g.s))
        g.step(a)
        cur = g.get_state()
        speeds += impacts(prev, cur)
        prev = cur
    return g.outcome, speeds, g.t


def summary(name, runs):
    n = len(runs)
    win = np.mean([o == "win" for o, _, _ in runs])
    wall = np.mean([o == "out_of_bounds" for o, _, _ in runs])
    hits = np.mean([len(s) for _, s, _ in runs])
    allv = np.concatenate([s for _, s, _ in runs if s] or [[np.nan]])
    dmg = np.array([C * sum(v * v for v in s) for _, s, _ in runs])
    score = np.array([(1000 if o == "win" else -1000 if o == "out_of_bounds" else 0) - d
                      for (o, _, _), d in zip(runs, dmg)])
    old = np.array([(1000 if o == "win" else -1000 if o == "out_of_bounds" else 0) - 500 * len(s)
                    for o, s, _ in runs])
    boot = np.random.default_rng(0).choice(score, (2000, n)).mean(1)
    t = np.mean([tt for o, _, tt in runs if o == "win"])
    print(f"{name:28s} n={n:3d} win {win:4.0%} wall {wall:4.0%} hits {hits:4.2f} "
          f"impact speed {np.nanmean(allv):.3f} (max {np.nanmax(allv):.2f}) dmg/hit {np.nanmean(C*allv**2):5.0f} "
          f"time {t:4.1f}s | old score {old.mean():6.0f} | NEW score {score.mean():6.0f} "
          f"[{np.percentile(boot, 2.5):.0f}, {np.percentile(boot, 97.5):.0f}]", flush=True)


seeds = list(config.VALIDATION_SEEDS)
print(f"c = {C:.0f}; full-speed impact ({config.MAX_SPEED} wu/s) = -1000\n")
summary("autopilot", [fly(AutopilotBaseline(), s) for s in seeds])
summary("random actions", [fly(RandomBaseline(), s) for s in seeds])
for m in ["dagger_round0", "dagger_round3"]:
    summary(m + " (1 pilot)", [fly(BCPilot.load(f"models/{m}.pkl"), s) for s in seeds])

# humans: Muktaka's ordinary easy runs (their own fields, not the validation fields)
import sqlite3
f = "data/demos_muktaka.sqlite"
ids = [r[0] for r in sqlite3.connect(f).execute(
    "select id from episodes where difficulty='easy' and outcome!='quit' and coalesce(notes,'')=''")]
runs = []
for i in ids:
    ep, steps = load_episode(f, i)
    states = [state_from_step(st) for st in steps]
    sp = []
    for a, b in zip(states, states[1:]):
        sp += impacts(a, b)
    runs.append((ep["outcome"], sp, ep["time_s"]))
summary("human (Muktaka, own fields)", runs)

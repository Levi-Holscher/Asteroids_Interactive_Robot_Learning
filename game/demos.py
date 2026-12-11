"""
Demo loader (P3): turns recorded human runs into training data for the pilot.

Every recorded tick is one example:
    X[i]  what the pilot would have seen at that moment (flatten(build_observation(...)))
    y[i]  which of the 6 actions the human pressed then (an index into game.sim.ACTIONS)

    from game.demos import load_demos
    data = load_demos(difficulty="easy")
    data.X.shape    # (n_examples, flat_size())
    data.y.shape    # (n_examples,)
    data.runs       # which run each example came from (so we can split by run, not by tick)

Why keep `runs`: ticks within one run are almost identical to their neighbours. If we
split train/validation by individual ticks, the validation set would contain near-copies
of training ticks and the accuracy would look far better than it really is. Splitting by
whole runs avoids that.
"""

import os
from typing import NamedTuple, Optional, Sequence

import numpy as np

import config
from game.observation import build_observation, flatten, flat_size, state_from_step
from game.recorder import find_demo_dbs, load_episode
from game.sim import ACTIONS
import sqlite3

# (turn, thrust) -> index in ACTIONS, e.g. (0, True) -> 4 = "straight ahead, thrust on"
ACTION_INDEX = {(a.turn, int(a.thrust)): i for i, a in enumerate(ACTIONS)}
ACTION_NAMES = [f"{ {-1: 'right', 0: 'straight', 1: 'left'}[a.turn] }{' + thrust' if a.thrust else ''}"
                for a in ACTIONS]


class DemoData(NamedTuple):
    X: np.ndarray        # (n, flat_size(K)) float32: what the pilot sees
    y: np.ndarray        # (n,) int64: action index the human chose
    runs: np.ndarray     # (n,) int64: a unique number per run (for splitting by run)
    prev: np.ndarray     # (n,) int64: action on the previous tick (-1 on a run's first tick)
    ticks: np.ndarray    # (n,) int64: tick number within the run (0 = start)
    run_info: list       # one dict per run: file, episode_id, player, difficulty, outcome, hits


def default_demo_files():
    """Every per-player demo file, plus the old shared demos.sqlite if it exists."""
    files = list(find_demo_dbs())
    legacy = os.path.join(config.DATA_DIR, "demos.sqlite")
    if os.path.exists(legacy):
        files.append(legacy)
    return files


def load_demos(files: Optional[Sequence[str]] = None, difficulty: Optional[str] = None,
               outcomes: Sequence[str] = ("win",), max_hits: Optional[int] = None,
               K: Optional[int] = None, random_starts: str = "include",
               prune=None, dagger: str = "exclude") -> DemoData:
    """Load (observation, action) pairs from demo files.

    files       demo .sqlite files (default: every player's file)
    difficulty  only runs on this difficulty ("easy", "medium", "hard"); None = all
    outcomes    only runs that ended this way (default: wins only, i.e. good demos)
    max_hits    only runs with at most this many hits (None = no limit)
    K           asteroid slots in the observation (default config.OBS_MAX_ASTEROIDS)
    random_starts  recovery runs recorded with play.py --random-start:
                   "include" (default), "exclude", or "only"
    prune       optional function obs -> obs applied before flattening, so a pilot can be
                trained on exactly the pruned view it will fly with (task F7)
    dagger      correction runs recorded with play_dagger.py (notes = "dagger"):
                "exclude" (default), "include", or "only". From these runs ONLY the ticks
                where the human held a key are used (the pilot's own ticks are not human
                demonstrations). outcomes / max_hits don't apply to them: a correction is
                useful even if the run went badly later. Runs abandoned with ESC
                (outcome "quit") are dropped: that is how a player throws a run away.
    """
    if random_starts not in ("include", "exclude", "only"):
        raise ValueError("random_starts must be 'include', 'exclude' or 'only'")
    if dagger not in ("include", "exclude", "only"):
        raise ValueError("dagger must be 'include', 'exclude' or 'only'")
    files = list(files) if files is not None else default_demo_files()
    X_parts, y_parts, run_parts, prev_parts, tick_parts, run_info = [], [], [], [], [], []

    for path in files:
        con = sqlite3.connect(f"file:{os.path.abspath(path)}?mode=ro", uri=True)
        rows = con.execute("SELECT id, player, difficulty, outcome, hits, notes FROM episodes").fetchall()
        con.close()
        for ep_id, player, diff, outcome, hits, notes in rows:
            is_recovery = notes == "random_start"
            is_dagger = notes == "dagger"
            if (random_starts == "exclude" and is_recovery) or (random_starts == "only" and not is_recovery):
                continue
            if (dagger == "exclude" and is_dagger) or (dagger == "only" and not is_dagger):
                continue
            if difficulty is not None and diff != difficulty:
                continue
            if is_dagger and outcome == "quit":    # ESC = "throw this run away"
                continue
            if not is_dagger:
                if outcome not in outcomes:
                    continue
                if max_hits is not None and (hits is None or hits > max_hits):
                    continue
            ep, steps = load_episode(path, ep_id)
            obs_rows, acts, human = [], [], []
            for st in steps:
                if st["action_turn"] is None:      # final row: state after the last action
                    continue
                # in a dagger run, a tick with saved keys = the human was flying
                is_human = (not is_dagger) or st.get("key_left") is not None
                acts.append(ACTION_INDEX[(int(st["action_turn"]), int(st["action_thrust"]))])
                human.append(is_human)
                if not is_human:
                    obs_rows.append(None)          # not used: the pilot's own action
                    continue
                obs = build_observation(state_from_step(st), ep["settings"], K=K)
                if prune is not None:
                    obs = prune(obs)
                obs_rows.append(flatten(obs))
            keep = np.flatnonzero(human)
            if len(keep) == 0:
                continue
            acts_arr = np.array(acts, dtype=np.int64)
            prev_all = np.concatenate([[-1], acts_arr[:-1]])   # whoever acted on the tick before
            run_id = len(run_info)
            run_info.append(dict(file=os.path.basename(path), episode_id=ep_id, player=player,
                                 difficulty=diff, outcome=outcome, hits=hits, ticks=len(keep),
                                 random_start=is_recovery, dagger=is_dagger))
            X_parts.append(np.stack([obs_rows[i] for i in keep]))
            y_parts.append(acts_arr[keep])
            run_parts.append(np.full(len(keep), run_id, dtype=np.int64))
            prev_parts.append(prev_all[keep])
            tick_parts.append(keep.astype(np.int64))

    if not X_parts:
        n = flat_size(K)
        e = np.zeros(0, np.int64)
        return DemoData(np.zeros((0, n), np.float32), e, e, e, e, [])
    return DemoData(np.concatenate(X_parts), np.concatenate(y_parts),
                    np.concatenate(run_parts), np.concatenate(prev_parts),
                    np.concatenate(tick_parts), run_info)


def split_by_run(data: DemoData, val_fraction=0.2, seed=0):
    """Split into train / validation by whole runs (see module docstring for why).
    Returns two DemoData (run_info is shared, not split)."""
    n_runs = len(data.run_info)
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_runs)
    n_val = max(1, int(round(n_runs * val_fraction))) if n_runs > 1 else 0
    val_runs = set(order[:n_val].tolist())
    is_val = np.array([r in val_runs for r in data.runs], dtype=bool)
    return _select(data, ~is_val), _select(data, is_val)


def take_runs(data: DemoData, n_runs: int, seed=0) -> DemoData:
    """Keep only n_runs whole runs, picked at random (same seed = same runs), for
    learning curves. run_info is kept whole, so run numbers still match it."""
    present = np.unique(data.runs)
    if n_runs >= len(present):
        return data
    keep = np.random.default_rng(seed).choice(present, n_runs, replace=False)
    return _select(data, np.isin(data.runs, keep))


def _select(data: DemoData, m) -> DemoData:
    """The examples where boolean mask m is True."""
    return data._replace(X=data.X[m], y=data.y[m], runs=data.runs[m],
                         prev=data.prev[m], ticks=data.ticks[m])


# ----------------------------------------------------------------------------
# Mirroring: the game is left-right symmetric, so every run flipped left<->right is
# another valid demonstration. Doubles the data for free (still plain behavior cloning).
# ----------------------------------------------------------------------------
MIRROR_ACTION = np.array([2, 1, 0, 5, 4, 3])   # ACTIONS order: swap left/right turns, keep thrust


def mirror_demos(data: DemoData) -> DemoData:
    """Left-right mirror image of every example: x-positions/velocities and the heading's
    x-part change sign, the left/right wall gaps swap, and left turns become right turns.
    Mirrored runs get new run numbers (offset by the number of runs)."""
    from game.observation import AST_COLUMNS, AST_DIM, SHIP_COLUMNS, SHIP_DIM
    X = data.X.copy()
    s = SHIP_COLUMNS.index
    X[:, s("vx")] *= -1
    X[:, s("cos_h")] *= -1
    X[:, [s("gap_left"), s("gap_right")]] = X[:, [s("gap_right"), s("gap_left")]]
    K = (X.shape[1] - SHIP_DIM) // (AST_DIM + 1)
    for k in range(K):
        base = SHIP_DIM + k * AST_DIM
        X[:, base + AST_COLUMNS.index("dx")] *= -1
        X[:, base + AST_COLUMNS.index("dvx")] *= -1
    prev = np.where(data.prev >= 0, MIRROR_ACTION[np.maximum(data.prev, 0)], -1)
    return data._replace(X=X, y=MIRROR_ACTION[data.y], prev=prev,
                         runs=data.runs + len(data.run_info))


def with_mirrored(data: DemoData) -> DemoData:
    """Original examples plus their mirror images."""
    m = mirror_demos(data)
    return data._replace(X=np.vstack([data.X, m.X]), y=np.concatenate([data.y, m.y]),
                         runs=np.concatenate([data.runs, m.runs]),
                         prev=np.concatenate([data.prev, m.prev]),
                         ticks=np.concatenate([data.ticks, m.ticks]),
                         run_info=data.run_info + data.run_info)

"""
Focus model (tasks F5/F6): predicts which asteroids a person would say "matter" right now.

It looks at one asteroid at a time and outputs a probability (0-1) that a person marking
this frame would have clicked it. The pilot can then be shown only the top-k asteroids by
that probability (task F7).

Inputs per asteroid (FOCUS_INPUTS)
----------------------------------
    the 8 observation values   dx, dy, dvx, dvy, r, t_star, d_min, gap (relative to the ship)
    ship_vx, ship_vy           how the ship itself is moving
    now_rank                   1 / (1 + rank by distance now):         closest = 1, 2nd = 0.5, 3rd = 0.33 ...
    approach_rank              1 / (1 + rank by predicted miss d_min):  smallest miss = 1, 2nd = 0.5 ...

The two rank inputs tell the model how an asteroid compares with the others in the same
frame: a 0.5 wu miss is alarming when everything else misses by 2 wu, and boring when three
rocks are on a collision course. 1/(1+rank) is used instead of the raw rank because the
difference between 1st and 2nd matters far more than between 12th and 13th.

Model
-----
Logistic regression: a weighted sum of the (standardized) inputs, squashed to 0-1.
Small, fast, and the weights can be read off for the paper (`FocusModel.weights()`).

Data
----
`load_mark_dataset()` joins every marks file with the demo frames the marks point at:
one row per asteroid per marked frame, label = 1 (clicked) or 0. Frames where nothing was
clicked are kept (all 0): they say "nothing matters right now". Each row also carries its
run (demo_file, episode_id) so we can hold out whole runs when checking agreement.

Ranking rules (for comparison)
------------------------------
`rank_slots(obs, rule)` orders the visible slots, best first, by
    "closest_now"   smallest gap right now (slots are already nearest first)
    "min_approach"  smallest predicted miss distance d_min over the look-ahead
                    (straight-line motion), ties by earlier t*. Not "soonest to hit":
                    among rocks on a collision course it prefers the most head-on one.
                    Same as the old "soonest" rule in evaluate.py.
    "random"   random order
    "focus"    this model's probability (pass model=...)
"""

import os
import pickle
from collections import defaultdict

import numpy as np

import config
from game.observation import AST_COLUMNS, build_observation, state_from_step

FOCUS_INPUTS = AST_COLUMNS + ("ship_vx", "ship_vy", "now_rank", "approach_rank")
RULES = ("focus", "closest_now", "min_approach", "random")

_D_MIN = AST_COLUMNS.index("d_min")
_T_STAR = AST_COLUMNS.index("t_star")


# ----------------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------------
def approach_order(obs):
    """Visible slot indices, smallest predicted miss (d_min) first, ties by earlier t*."""
    real = np.flatnonzero(obs.mask)
    return real[np.lexsort((obs.ast[real, _T_STAR], obs.ast[real, _D_MIN]))]


def focus_inputs(obs):
    """(K, len(FOCUS_INPUTS)) input rows, one per slot. Empty slots are all zeros
    (and should be ignored: use obs.mask)."""
    K = obs.K
    X = np.zeros((K, len(FOCUS_INPUTS)), dtype=np.float64)
    real = np.flatnonzero(obs.mask)
    if len(real) == 0:
        return X
    X[real, :len(AST_COLUMNS)] = obs.ast[real]
    X[real, len(AST_COLUMNS)] = obs.ship[0]        # ship vx
    X[real, len(AST_COLUMNS) + 1] = obs.ship[1]    # ship vy
    # slots are nearest first, so the n-th visible slot has distance rank n
    X[real, len(AST_COLUMNS) + 2] = 1.0 / (1.0 + np.arange(len(real)))
    order = approach_order(obs)
    X[order, len(AST_COLUMNS) + 3] = 1.0 / (1.0 + np.arange(len(order)))
    return X


# ----------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------
class FocusModel:
    """Logistic regression on focus_inputs() rows. fit(X, y), then probs(obs) per slot."""

    def __init__(self, C=1.0, seed=0):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.C = C
        self.model = make_pipeline(StandardScaler(),
                                   LogisticRegression(C=C, max_iter=1000, random_state=seed))

    def fit(self, X, y):
        y = np.asarray(y)
        if len(set(y.tolist())) < 2:
            raise ValueError("need both marked (1) and unmarked (0) asteroids to train")
        self.model.fit(X, y)
        return self

    def prob_rows(self, X):
        """Probability of 'relevant' for each input row."""
        return self.model.predict_proba(X)[:, 1]

    def probs(self, obs):
        """(K,) probability per slot; empty slots get -1 so they always sort last."""
        p = np.full(obs.K, -1.0)
        real = np.flatnonzero(obs.mask)
        if len(real):
            p[real] = self.prob_rows(focus_inputs(obs)[real])
        return p

    def weights(self):
        """{input name: weight} on standardized inputs. Bigger |weight| = matters more;
        positive = a larger value makes 'relevant' more likely."""
        lr = self.model[-1]
        return dict(zip(FOCUS_INPUTS, lr.coef_[0].tolist()))

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


def rank_slots(obs, rule, model=None, rng=None):
    """Visible slot indices ordered best first by `rule` (see module docstring)."""
    real = np.flatnonzero(obs.mask)
    if rule == "closest_now":
        return real
    if rule == "min_approach":
        return approach_order(obs)
    if rule == "random":
        return (rng or np.random.default_rng()).permutation(real)
    if rule == "focus":
        if model is None:
            raise ValueError("rule 'focus' needs model=FocusModel")
        p = model.probs(obs)
        return real[np.argsort(-p[real], kind="stable")]
    raise ValueError(f"unknown rule {rule!r}; choose from {RULES}")


# ----------------------------------------------------------------------------------
# Dataset: marks joined with demo frames
# ----------------------------------------------------------------------------------
class Frame:
    """One marked frame: its observation and which slots were clicked."""

    def __init__(self, run, tick, marker, obs, labels):
        self.run = run          # (demo_file, episode_id)
        self.tick = tick
        self.marker = marker
        self.obs = obs
        self.labels = labels    # (K,) int: 1 clicked, 0 not, -1 empty slot

    @property
    def n_marked(self):
        return int((self.labels == 1).sum())


def load_mark_frames(marks_paths=None, data_dir=None, K=None):
    """Every saved marked frame as a Frame. A marked asteroid that is not in the K nearest
    slots is lost (rare: 1 of 114 at the time of writing); `dropped` counts them.
    Returns (frames, dropped)."""
    from game.marks import find_marks_dbs, load_marks
    from game.recorder import load_episode

    data_dir = data_dir or config.DATA_DIR
    paths = find_marks_dbs(data_dir) if marks_paths is None else marks_paths
    grouped = defaultdict(dict)
    for path in paths:
        for r in load_marks(path):
            key = (r["demo_file"], r["episode_id"], r["tick"], r["marker"])
            grouped[key][r["asteroid_id"]] = r["relevant"]

    episodes, frames, dropped = {}, [], 0
    for (demo_file, ep_id, tick, marker), marks in sorted(grouped.items()):
        run = (demo_file, ep_id)
        if run not in episodes:
            ep, steps = load_episode(os.path.join(data_dir, demo_file), ep_id)
            episodes[run] = (ep["settings"], {s["tick"]: s for s in steps})
        settings, by_tick = episodes[run]
        obs = build_observation(state_from_step(by_tick[tick]), settings, K=K)
        labels = np.full(obs.K, -1, dtype=int)
        for i in np.flatnonzero(obs.mask):
            labels[i] = marks.get(int(obs.ids[i]), 0)
        dropped += sum(1 for aid, rel in marks.items() if rel and aid not in set(obs.ids.tolist()))
        frames.append(Frame(run, tick, marker, obs, labels))
    return frames, dropped


def frames_to_rows(frames):
    """Stack frames into training rows: X (N, len(FOCUS_INPUTS)), y (N,)."""
    Xs, ys = [], []
    for f in frames:
        real = np.flatnonzero(f.obs.mask)
        Xs.append(focus_inputs(f.obs)[real])
        ys.append(f.labels[real])
    if not Xs:
        return np.zeros((0, len(FOCUS_INPUTS))), np.zeros(0, dtype=int)
    return np.vstack(Xs), np.concatenate(ys)


# ----------------------------------------------------------------------------------
# Agreement with human marks (F6)
# ----------------------------------------------------------------------------------
def agreement(frames, rule, k, model=None, seed=0):
    """How well a rule's top-k picks match the marks, over frames with >= 1 mark.

    all_caught = share of frames where EVERY marked asteroid is in the top k.
                 The headline number for pruning: "if the pilot sees only these k,
                 does it see everything the person said matters?"
    recall     = share of the marked asteroids that are in the top k
    precision  = share of the k picks that the person marked (falls as k grows,
                 since people usually mark only 1-2 rocks)
    Returns {"all_caught", "recall", "precision", "frames", "counts"}; counts holds the raw
    tallies (frames_all_caught, frames, caught, marked, picked) for pooling over folds."""
    rng = np.random.default_rng(seed)
    picked_and_marked = n_picked = n_marked = n_frames = n_all = 0
    for f in frames:
        if f.n_marked == 0:
            continue
        top = rank_slots(f.obs, rule, model=model, rng=rng)[:k]
        hits = int((f.labels[top] == 1).sum())
        picked_and_marked += hits
        n_picked += len(top)
        n_marked += f.n_marked
        n_frames += 1
        n_all += hits == f.n_marked
    nan = float("nan")
    return {"all_caught": n_all / n_frames if n_frames else nan,
            "recall": picked_and_marked / n_marked if n_marked else nan,
            "precision": picked_and_marked / n_picked if n_picked else nan,
            "frames": n_frames,
            "counts": (n_all, n_frames, picked_and_marked, n_marked, n_picked)}


def run_folds(frames, n_folds=5, seed=0):
    """Split frames into n_folds groups by RUN (a run's frames never straddle train/test).
    Returns a list of (train_frames, test_frames)."""
    runs = sorted({f.run for f in frames})
    order = np.random.default_rng(seed).permutation(len(runs))
    n_folds = max(2, min(n_folds, len(runs)))
    fold_of = {runs[j]: i % n_folds for i, j in enumerate(order)}
    return [([f for f in frames if fold_of[f.run] != k], [f for f in frames if fold_of[f.run] == k])
            for k in range(n_folds)]

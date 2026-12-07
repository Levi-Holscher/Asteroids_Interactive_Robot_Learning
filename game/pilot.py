"""
Behavior cloning pilot (P4): a small neural network that copies the human's choices.

    from game.demos import load_demos
    from game.pilot import BCPilot
    data = load_demos(difficulty="easy")
    pilot = BCPilot(use_memory=True).fit(data)     # learn: observation (+ last action) -> action
    pilot.reset()                                  # call at the start of every run
    action = pilot.act(observation)                # an Action for game.step()
    pilot.save("models/bc_easy.pkl");  BCPilot.load("models/bc_easy.pkl")

It is still plain behavior cloning: the only training signal is "what did the human
press here". The options below change what the network sees and which examples count more.

How it works
------------
1. Inputs: flatten(observation) = 188 numbers. With wall_inputs=True, 5 more: seconds until
   the ship would touch the left / right / bottom wall at its current velocity, the smallest
   of those, and the upward speed (see wall_time_inputs). With use_memory=True, 6 more: a one-hot of
   the pilot's own previous action (all zeros on the first tick). Humans hold keys for
   several ticks; without memory the network re-decides from scratch every 1/20 s and
   tends to jitter between turning and not turning.
   Known risk ("copycat"): with memory, the network can lean on "repeat the last action"
   instead of looking at the asteroids. We check that by flying it, not by accuracy.
2. Scale: every input is shifted/stretched to mean 0, spread 1 (StandardScaler).
3. Network: inputs -> hidden layers -> 6 action scores (scikit-learn MLPClassifier, with
   L2 regularization `alpha` to stop it memorizing its training runs).
4. Example weights (all averaged to 1):
     balance_power  rare actions (turns, thrust) count more: weight ~ (1/count)^power
     start_weight   ticks in the first `start_seconds` of a run count this many times more
                    (the start is where the ship faces a random direction near the
                    bottom wall; it is a tiny share of the data but decides many crashes)
5. Acting: highest-scoring action (default) or sampled in proportion to the scores
   (stochastic=True).

Pruning is invisible to this class: it always receives the (possibly pruned) observation.
"""

import os
import pickle

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from game.observation import SHIP_COLUMNS, flatten
from game.sim import ACTIONS

N_ACTIONS = len(ACTIONS)
ACTION_TO_INDEX = {a: i for i, a in enumerate(ACTIONS)}


WALL_TIME_CAP = 5.0   # seconds; "not heading toward this wall" or "far away" both read as 5


def wall_time_inputs(X):
    """Extra inputs computed from the ship part of flatten(obs): how many seconds until the
    ship touches the left / right / bottom wall if it keeps its current velocity (capped at
    WALL_TIME_CAP), the smallest of those three, and the upward speed. The network could in
    principle work these out from vx, vy and the wall gaps itself, but a small network
    trained on a few hundred runs does that poorly, so we hand it the answer directly."""
    c = SHIP_COLUMNS.index
    vx, vy = X[:, c("vx")], X[:, c("vy")]
    eps = 1e-6
    t_left = np.where(vx < -eps, X[:, c("gap_left")] / np.maximum(-vx, eps), WALL_TIME_CAP)
    t_right = np.where(vx > eps, X[:, c("gap_right")] / np.maximum(vx, eps), WALL_TIME_CAP)
    t_bottom = np.where(vy < -eps, X[:, c("gap_bottom")] / np.maximum(-vy, eps), WALL_TIME_CAP)
    walls = np.clip(np.stack([t_left, t_right, t_bottom], axis=1), 0, WALL_TIME_CAP)
    return np.hstack([walls, walls.min(axis=1, keepdims=True), vy[:, None]]).astype(np.float32)


def one_hot_prev(prev):
    """(n,) previous-action indices (-1 = none) -> (n, 6) one-hot rows."""
    prev = np.asarray(prev)
    out = np.zeros((len(prev), N_ACTIONS), dtype=np.float32)
    has = prev >= 0
    out[np.flatnonzero(has), prev[has]] = 1.0
    return out


class BCPilot:
    def __init__(self, hidden=(64,), alpha=0.1, max_iter=15, use_memory=False, wall_inputs=False,
                 balance_power=0.0, start_weight=1.0, start_seconds=2.0, tick_hz=20,
                 stochastic=False, seed=0):
        self.hidden = tuple(hidden)
        self.alpha = alpha
        self.max_iter = max_iter
        self.use_memory = use_memory
        self.wall_inputs = wall_inputs
        self.balance_power = balance_power
        self.start_weight = start_weight
        self.start_seconds = start_seconds
        self.tick_hz = tick_hz
        self.stochastic = stochastic
        self.seed = seed
        self.scaler = None
        self.net = None
        self.reset()

    # -- inputs ---------------------------------------------------------------
    def _inputs(self, X, prev):
        parts = [X]
        if getattr(self, "wall_inputs", False):
            parts.append(wall_time_inputs(X))
        if self.use_memory:
            parts.append(one_hot_prev(prev))
        return np.hstack(parts) if len(parts) > 1 else X

    # -- training -------------------------------------------------------------
    def fit(self, data, verbose=False):
        """data: a DemoData from game.demos.load_demos (uses X, y, prev, ticks)."""
        X = self._inputs(data.X, data.prev)
        y = data.y
        w = np.ones(len(y))
        if self.balance_power:
            counts = np.bincount(y, minlength=N_ACTIONS).astype(float)
            w *= (1.0 / np.maximum(counts, 1))[y] ** self.balance_power
        if self.start_weight != 1.0:
            early = data.ticks < self.start_seconds * self.tick_hz
            w[early] *= self.start_weight
        w *= len(w) / w.sum()
        self.scaler = StandardScaler().fit(X)
        self.net = MLPClassifier(hidden_layer_sizes=self.hidden, alpha=self.alpha,
                                 max_iter=self.max_iter, random_state=self.seed,
                                 verbose=verbose)
        import warnings
        with warnings.catch_warnings():          # "didn't fully converge" is intended:
            warnings.simplefilter("ignore")      # few passes = less memorizing
            self.net.fit(self.scaler.transform(X), y, sample_weight=w)
        return self

    # -- using it -------------------------------------------------------------
    def action_probs(self, X, prev=None):
        """(n, 6) action probabilities. prev = previous action indices (for use_memory)."""
        if prev is None:
            prev = np.full(len(X), -1)
        probs = np.zeros((len(X), N_ACTIONS))
        probs[:, self.net.classes_] = self.net.predict_proba(
            self.scaler.transform(self._inputs(X, prev)))
        return probs

    def predict(self, X, prev=None):
        return self.action_probs(X, prev).argmax(axis=1)

    def reset(self):
        """Call at the start of every run (clears the memory of the last action)."""
        self._prev = -1
        self._rng = np.random.default_rng(self.seed)

    def act(self, obs):
        """Action for one Observation (from build_observation, possibly pruned)."""
        p = self.action_probs(flatten(obs)[None, :], np.array([self._prev]))[0]
        i = int(self._rng.choice(N_ACTIONS, p=p / p.sum())) if self.stochastic else int(p.argmax())
        self._prev = i
        return ACTIONS[i]

    # -- saving ---------------------------------------------------------------
    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)

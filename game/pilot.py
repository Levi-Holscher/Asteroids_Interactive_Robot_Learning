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

Other function types (side experiment, Dec 9; the neural net stays the main pilot):
     kind="knn"     nearest neighbors: find the n_neighbors most similar demo moments
                    (after scaling) and vote on their actions. No training randomness.
                    Ignores example weights.
     kind="logreg"  logistic regression: a linear model (no hidden layer).
     compact=True   move the visible asteroid rows to the first slots before anything
                    else, so after pruning "slot 1" always means "the first rock I can see"
                    (matters for knn, where every slot counts equally in the distance).

Pruning is invisible to this class: it always receives the (possibly pruned) observation.
"""

import os
import pickle

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from game.observation import AST_DIM, SHIP_COLUMNS, SHIP_DIM, flatten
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


def compact_slots(X):
    """Rows of flatten(obs) with the visible asteroid rows moved to the front (keeping
    their nearest-first order) and the mask moved to match. Hidden rows are zeros already."""
    X = np.asarray(X)
    K = (X.shape[1] - SHIP_DIM) // (AST_DIM + 1)
    ast = X[:, SHIP_DIM:SHIP_DIM + K * AST_DIM].reshape(len(X), K, AST_DIM)
    mask = X[:, SHIP_DIM + K * AST_DIM:]
    order = np.argsort(mask == 0, axis=1, kind="stable")        # visible (False) first
    ast = np.take_along_axis(ast, order[:, :, None], axis=1)
    mask = np.take_along_axis(mask, order, axis=1)
    return np.hstack([X[:, :SHIP_DIM], ast.reshape(len(X), -1), mask]).astype(np.float32)


class NearestNeighbors:
    """k-nearest-neighbor vote, written with plain numpy: one matrix-vector product per
    query (~2 ms against 70,000 stored moments). scikit-learn's KNeighborsClassifier was
    ~90 ms per single query here, too slow to fly 100 fields tick by tick."""

    def __init__(self, k=10):
        self.k = k

    def fit(self, X, y):
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y)
        self.sq = (self.X * self.X).sum(axis=1)
        self.classes_ = np.unique(self.y)
        return self

    def predict_proba(self, Q):
        Q = np.asarray(Q, dtype=np.float32)
        k = min(self.k, len(self.y))
        out = np.zeros((len(Q), len(self.classes_)))
        col = np.searchsorted(self.classes_, self.y)
        for i, q in enumerate(Q):
            d = self.sq - 2.0 * (self.X @ q)          # squared distance, minus |q|^2 (same for all)
            near = np.argpartition(d, k - 1)[:k]
            out[i] = np.bincount(col[near], minlength=len(self.classes_)) / k
        return out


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
                 stochastic=False, correction_weight=1.0, kind="mlp", n_neighbors=10,
                 compact=False, seed=0):
        if kind not in ("mlp", "knn", "logreg"):
            raise ValueError("kind must be 'mlp', 'knn' or 'logreg'")
        self.kind = kind
        self.n_neighbors = n_neighbors
        self.compact = compact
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
        self.correction_weight = correction_weight
        self.seed = seed
        self.scaler = None
        self.net = None
        self.reset()

    # -- inputs ---------------------------------------------------------------
    def _inputs(self, X, prev):
        if getattr(self, "compact", False):
            X = compact_slots(X)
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
        if self.correction_weight != 1.0:      # HG-DAgger: count correction ticks extra
            is_corr = np.array([bool(r.get("dagger")) for r in data.run_info])
            w[is_corr[data.runs]] *= self.correction_weight
        w *= len(w) / w.sum()
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        kind = getattr(self, "kind", "mlp")
        if kind == "knn":                        # just stores the examples
            self.net = NearestNeighbors(self.n_neighbors).fit(Xs, y)
            return self
        if kind == "logreg":
            from sklearn.linear_model import LogisticRegression
            self.net = LogisticRegression(max_iter=1000)
        else:
            self.net = MLPClassifier(hidden_layer_sizes=self.hidden, alpha=self.alpha,
                                     max_iter=self.max_iter, random_state=self.seed,
                                     verbose=verbose)
        import warnings
        with warnings.catch_warnings():          # "didn't fully converge" is intended:
            warnings.simplefilter("ignore")      # few passes = less memorizing
            self.net.fit(Xs, y, sample_weight=w)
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

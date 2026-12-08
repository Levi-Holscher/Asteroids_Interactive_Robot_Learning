"""Focus model (F5/F6): inputs, ranking rules, the marks dataset, and train_focus.py."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import train_focus
from game import Action, AsteroidGame
from game.focus import (FOCUS_INPUTS, FocusModel, agreement, focus_inputs, frames_to_rows,
                        load_mark_frames, rank_slots, run_folds, approach_order)
from game.marks import MarkStore, live_asteroid_ids
from game.observation import AST_COLUMNS, Observation, build_observation, state_from_step
from game.recorder import Recorder, load_episode
from game.sim import GAME_VERSION


def make_obs(rows, K=5):
    """Observation with the given asteroid rows (nearest first) and a still ship."""
    ast = np.zeros((K, len(AST_COLUMNS)), dtype=np.float32)
    mask = np.zeros(K, dtype=np.int8)
    ids = np.full(K, -1, dtype=np.int64)
    for i, row in enumerate(rows):
        ast[i] = row
        mask[i] = 1
        ids[i] = 100 + i
    return Observation(np.zeros(8, dtype=np.float32), ast, mask, ids)


def rock_row(d_min, t_star=1.0):
    #               dx   dy   dvx  dvy  r     t_star  d_min  gap
    return np.array([0.0, 0.5, 0.0, 0.0, 0.05, t_star, d_min, 0.5])


def test_inputs_and_ranks():
    # slot 0 nearest but a safe miss; slot 1 on a collision course; slot 2 a close miss
    obs = make_obs([rock_row(1.0), rock_row(-0.1), rock_row(0.2)])
    X = focus_inputs(obs)
    assert X.shape == (5, len(FOCUS_INPUTS))
    near = X[:, FOCUS_INPUTS.index("now_rank")]
    approach = X[:, FOCUS_INPUTS.index("approach_rank")]
    assert near[:3].tolist() == pytest.approx([1.0, 1 / 2, 1 / 3])
    assert approach[:3].tolist() == pytest.approx([1 / 3, 1.0, 1 / 2])
    assert not X[3:].any()                      # empty slots stay zero
    assert approach_order(obs).tolist() == [1, 2, 0]


def test_rank_slots_rules():
    obs = make_obs([rock_row(1.0), rock_row(-0.1), rock_row(0.2)])
    assert rank_slots(obs, "closest_now").tolist() == [0, 1, 2]
    assert rank_slots(obs, "min_approach").tolist() == [1, 2, 0]
    assert sorted(rank_slots(obs, "random", rng=np.random.default_rng(0)).tolist()) == [0, 1, 2]
    with pytest.raises(ValueError):
        rank_slots(obs, "focus")                # needs a model
    with pytest.raises(ValueError):
        rank_slots(obs, "nonsense")


def test_model_learns_threat_and_ranks_with_it():
    # synthetic marks: "relevant" = on a collision course (d_min < 0)
    rng = np.random.default_rng(0)
    X, y = [], []
    for _ in range(60):
        obs = make_obs([rock_row(d) for d in rng.uniform(-0.3, 1.5, size=5)], K=5)
        real = np.flatnonzero(obs.mask)
        X.append(focus_inputs(obs)[real])
        y.append((obs.ast[real, AST_COLUMNS.index("d_min")] < 0).astype(int))
    model = FocusModel().fit(np.vstack(X), np.concatenate(y))
    assert model.weights()["d_min"] < 0           # smaller miss distance -> more relevant
    obs = make_obs([rock_row(1.0), rock_row(-0.2), rock_row(0.8)])
    p = model.probs(obs)
    assert p[3] == -1 and p[4] == -1              # empty slots sort last
    assert rank_slots(obs, "focus", model=model)[0] == 1


def test_fit_needs_both_labels():
    with pytest.raises(ValueError):
        FocusModel().fit(np.zeros((4, len(FOCUS_INPUTS))), [0, 0, 0, 0])


# -- dataset from real files ---------------------------------------------------------

@pytest.fixture
def marked_data(tmp_path):
    """Two short recorded runs; each frame marks the smallest-miss asteroid (one frame
    marks nothing)."""
    demo = str(tmp_path / "demos_levi.sqlite")
    rec = Recorder(demo)
    for seed in (3, 7):          # both survive 25 ticks (seed 4 flies out at tick 24)
        g = AsteroidGame(seed=seed, difficulty="medium")
        rec.start_episode(g, "levi", GAME_VERSION)
        for i in range(25):
            rec.log_step(g.get_state(), Action(0, i % 2 == 0))
            g.step(Action(0, i % 2 == 0))
        rec.log_step(g.get_state(), None)
        rec.end_episode(g)
    rec.close()
    store = MarkStore(str(tmp_path / "marks_adrian.sqlite"))
    for ep_id in (1, 2):
        ep, steps = load_episode(demo, ep_id)
        for tick in (2, 8, 14, 20):
            st = steps[tick]
            obs = build_observation(state_from_step(st), ep["settings"])
            clicked = set() if (ep_id, tick) == (1, 2) else {int(obs.ids[approach_order(obs)[0]])}
            store.save_frame("demos_levi.sqlite", ep_id, tick,
                             live_asteroid_ids(st["asteroids"]), clicked, "adrian")
    store.close()
    return str(tmp_path)


def test_load_mark_frames(marked_data):
    frames, dropped = load_mark_frames(data_dir=marked_data)
    assert len(frames) == 8 and dropped == 0
    assert {f.run for f in frames} == {("demos_levi.sqlite", 1), ("demos_levi.sqlite", 2)}
    assert sum(f.n_marked for f in frames) == 7   # the empty frame is kept with no marks
    for f in frames:
        assert ((f.labels == -1) == (f.obs.mask == 0)).all()
    X, y = frames_to_rows(frames)
    assert X.shape[0] == len(y) == sum(int(f.obs.mask.sum()) for f in frames)
    assert y.sum() == 7


def test_agreement_and_folds(marked_data):
    frames, _ = load_mark_frames(data_dir=marked_data)
    a = agreement(frames, "min_approach", 1)       # the marks ARE the min_approach rule here
    assert a == {"all_caught": 1.0, "recall": 1.0, "precision": 1.0, "frames": 7,
                 "counts": (7, 7, 7, 7, 7)}
    b = agreement(frames, "min_approach", 2)       # 2 picks, 1 mark each: half the picks marked
    assert (b["all_caught"], b["recall"], b["precision"]) == (1.0, 1.0, 0.5)
    folds = run_folds(frames, n_folds=5)
    assert len(folds) == 2                         # can't have more folds than runs
    for train, test in folds:
        assert not ({f.run for f in train} & {f.run for f in test})
        assert len(train) + len(test) == len(frames)


def test_train_focus_main(marked_data, tmp_path, capsys):
    out = str(tmp_path / "focus.pkl")
    assert train_focus.main(["--data-dir", marked_data, "--out", out, "--folds", "2"]) == 0
    text = capsys.readouterr().out
    assert "Held-out agreement" in text and "min_approach" in text
    model = FocusModel.load(out)
    assert set(model.weights()) == set(FOCUS_INPUTS)


def test_train_focus_main_without_marks(tmp_path):
    assert train_focus.main(["--data-dir", str(tmp_path), "--out", str(tmp_path / "f.pkl")]) == 1

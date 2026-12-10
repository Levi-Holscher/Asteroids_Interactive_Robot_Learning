"""Tests for the demo loader, mirroring, the behavior cloning pilot and pruning."""

import numpy as np
import pytest

import config
from evaluate import AutopilotBaseline, prune, run_episode, summarize
from game.demos import (ACTION_INDEX, load_demos, mirror_demos, split_by_run, take_runs,
                        with_mirrored)
from game.observation import build_observation, flat_size
from game.pilot import BCPilot
from game.recorder import Recorder
from game.sim import ACTIONS, GAME_VERSION, AsteroidGame


def record_autopilot_runs(path, seeds=(1, 2, 3)):
    rec = Recorder(str(path))
    bot = AutopilotBaseline()
    for seed in seeds:
        game = AsteroidGame(seed=seed, difficulty="easy")
        rec.start_episode(game, "bot", GAME_VERSION)
        while not game.done:
            a = bot.act_game(game)
            rec.log_step(game.get_state(), a)
            game.step(a)
        rec.log_step(game.get_state(), None)
        rec.end_episode(game)
    rec.close()


def test_loader_shapes_and_actions(tmp_path):
    db = tmp_path / "demos_bot.sqlite"
    record_autopilot_runs(db)
    d = load_demos([str(db)], difficulty="easy")
    assert d.X.shape[1] == flat_size()
    assert len(d.y) == len(d.X) == len(d.runs) == len(d.prev) == len(d.ticks)
    assert set(d.y.tolist()) <= set(range(len(ACTIONS)))
    assert (d.prev[d.ticks == 0] == -1).all()           # no previous action at a run's start
    assert len(d.run_info) == 3
    train, val = split_by_run(d, val_fraction=0.34)
    assert set(train.runs.tolist()).isdisjoint(val.runs.tolist())   # split by whole runs



def test_take_runs_keeps_whole_runs(tmp_path):
    db = tmp_path / "demos_bot.sqlite"
    record_autopilot_runs(db)
    d = load_demos([str(db)], difficulty="easy")
    two = take_runs(d, 2, seed=5)
    kept = set(two.runs.tolist())
    assert len(kept) == 2
    for r in kept:                                   # every tick of a kept run is still there
        assert (two.runs == r).sum() == (d.runs == r).sum()
    assert set(take_runs(d, 2, seed=5).runs.tolist()) == kept     # same seed, same runs
    assert take_runs(d, 99) is d                     # asking for more than exist = everything
    assert len(with_mirrored(two).y) == 2 * len(two.y)          # still mirrors fine

def test_mirror_twice_is_identity(tmp_path):
    db = tmp_path / "demos_bot.sqlite"
    record_autopilot_runs(db, seeds=(4,))
    d = load_demos([str(db)])
    mm = mirror_demos(mirror_demos(d))
    assert np.allclose(mm.X, d.X) and (mm.y == d.y).all()
    m = mirror_demos(d)
    left = ACTION_INDEX[(1, 0)]
    right = ACTION_INDEX[(-1, 0)]
    assert ((d.y == left) == (m.y == right)).all()      # left turns become right turns
    assert len(with_mirrored(d).y) == 2 * len(d.y)


def test_pilot_trains_and_acts(tmp_path):
    db = tmp_path / "demos_bot.sqlite"
    record_autopilot_runs(db)
    d = load_demos([str(db)])
    pilot = BCPilot(max_iter=3).fit(d)
    game = AsteroidGame(seed=9, difficulty="easy")
    pilot.reset()
    a = pilot.act(build_observation(game.get_state(), game.s))
    assert a in ACTIONS
    pilot.save(str(tmp_path / "p.pkl"))
    assert BCPilot.load(str(tmp_path / "p.pkl")).act(build_observation(game.get_state(), game.s)) in ACTIONS


def test_train_bc_wall_inputs_flag(tmp_path, monkeypatch):
    import train_bc
    db = tmp_path / "demos_bot.sqlite"
    record_autopilot_runs(db)
    real_load = train_bc.load_demos           # train on the tiny bot file, not real demos
    monkeypatch.setattr(train_bc, "load_demos", lambda **kw: real_load([str(db)], **kw))
    out = tmp_path / "wall.pkl"
    train_bc.main(["--wall-inputs", "--out", str(out)])
    pilot = BCPilot.load(str(out))
    assert pilot.wall_inputs
    game = AsteroidGame(seed=9, difficulty="easy")
    assert pilot.act(build_observation(game.get_state(), game.s)) in ACTIONS


def test_prune_focus_rule_uses_the_model():
    game = AsteroidGame(seed=5, difficulty="medium")
    obs = build_observation(game.get_state(), game.s)

    class FavorLast:                        # stand-in model: likes the farthest slots
        def probs(self, o):
            return np.where(o.mask == 1, np.arange(o.K, dtype=float), -1.0)
    pruned = prune(obs, "focus", 2, focus_model=FavorLast())
    real = np.flatnonzero(obs.mask)
    assert np.flatnonzero(pruned.mask).tolist() == sorted(real[-2:].tolist())
    with pytest.raises(ValueError):
        prune(obs, "focus", 2)              # no model given


def test_load_demos_can_prune_while_loading(tmp_path):
    db = tmp_path / "demos_bot.sqlite"
    record_autopilot_runs(db, seeds=(1,))
    full = load_demos([str(db)])
    pruned = load_demos([str(db)], prune=lambda o: prune(o, "closest_now", 2))
    K = config.OBS_MAX_ASTEROIDS
    mask_full, mask_pruned = full.X[:, -K:], pruned.X[:, -K:]
    assert (mask_pruned.sum(axis=1) <= 2).all()
    assert (mask_pruned <= mask_full).all()
    assert (pruned.y == full.y).all()


def test_run_f7_tiny_sweep(tmp_path, monkeypatch, capsys):
    import run_f7
    db = tmp_path / "demos_bot.sqlite"
    record_autopilot_runs(db)
    real_run_one = run_f7.run_one
    monkeypatch.setattr(run_f7, "run_one", lambda *a, **kw: real_run_one(*a, demo_files=[str(db)], **kw))
    out = str(tmp_path / "f7.csv")
    args = ["--rules", "all", "closest_now", "random", "--ks", "1", "--train-seeds", "1",
            "--n", "2", "--out", out]
    assert run_f7.main(args) == 0
    rows = run_f7.read_rows(out)
    assert {(r["rule"], r["k"]) for r in rows} == {("all", 0), ("closest_now", 1), ("random", 1)}
    assert all(r["n"] == 2 for r in rows)
    assert run_f7.main(args) == 0               # rerun: everything already done, nothing added
    assert len(run_f7.read_rows(out)) == 3
    assert "closest_now" in capsys.readouterr().out
    curve = str(tmp_path / "curve.csv")             # learning-curve mode: --runs
    assert run_f7.main(["--rules", "all", "--train-seeds", "1", "--n", "1", "--runs", "1", "0",
                        "--out", curve]) == 0
    rows = run_f7.read_rows(curve)
    assert sorted(r["runs"] for r in rows) == [0, 1]
    small = [r for r in rows if r["runs"] == 1][0]
    full = [r for r in rows if r["runs"] == 0][0]
    assert small["train_examples"] < full["train_examples"]
    assert small["train_seconds"] >= 0


def test_prune_keeps_k_slots():
    game = AsteroidGame(seed=5, difficulty="medium")
    obs = build_observation(game.get_state(), game.s)
    assert obs.mask.sum() > 3
    for rule in ("closest_now", "min_approach", "random"):
        pruned = prune(obs, rule, 3, np.random.default_rng(0))
        assert pruned.mask.sum() == 3
        assert (pruned.mask <= obs.mask).all()          # only hides, never adds
    assert (prune(obs, "closest_now", 3).mask[:3] == 1).all()   # slots are nearest-first
    assert prune(obs, "all").mask.sum() == obs.mask.sum()


def test_evaluate_runs_on_validation_seeds():
    results = [run_episode(AutopilotBaseline(), s, "easy") for s in config.VALIDATION_SEEDS[:3]]
    s = summarize(results)
    assert s["n"] == 3 and 0 <= s["success"][0] <= 1


def test_random_start_near_wall_and_tagged(tmp_path):
    from game.start_states import RANDOM_START_NOTE, apply_random_start
    W = None
    for seed in range(20):
        g = AsteroidGame(seed=seed, difficulty="easy")
        label = apply_random_start(g)
        W, r = g.s["FIELD_WIDTH"], g.s["SHIP_RADIUS"]
        gaps = {"left wall": g.ship.x - r, "right wall": W - g.ship.x - r, "bottom wall": g.ship.y - r}
        assert gaps[label] <= config.RANDOM_START_WALL_GAP[1] + 1e-9   # starts near that wall
        assert g.invulnerable()
        # same seed -> same start
        g2 = AsteroidGame(seed=seed, difficulty="easy")
        apply_random_start(g2)
        assert (g.ship.x, g.ship.y, g.ship.heading) == (g2.ship.x, g2.ship.y, g2.ship.heading)
    # tagged runs can be included / excluded by the loader
    db = tmp_path / "demos_bot.sqlite"
    rec = Recorder(str(db))
    bot = AutopilotBaseline()
    for seed, rs in ((1, False), (2, True)):
        game = AsteroidGame(seed=seed, difficulty="easy")
        if rs:
            apply_random_start(game)
        rec.start_episode(game, "bot", GAME_VERSION, notes=RANDOM_START_NOTE if rs else None)
        for _ in range(40):
            if game.done:
                break
            a = bot.act_game(game)
            rec.log_step(game.get_state(), a)
            game.step(a)
        rec.log_step(game.get_state(), None)
        rec.end_episode(game, "win")
    rec.close()
    assert len(load_demos([str(db)]).run_info) == 2
    assert len(load_demos([str(db)], random_starts="exclude").run_info) == 1
    only = load_demos([str(db)], random_starts="only").run_info
    assert len(only) == 1 and only[0]["random_start"]


def test_compact_slots_moves_visible_rocks_first():
    from game.observation import flatten
    from game.pilot import compact_slots
    game = AsteroidGame(seed=5, difficulty="medium")
    obs = build_observation(game.get_state(), game.s)
    pruned = prune(obs, "min_approach", 3)
    x = compact_slots(flatten(pruned)[None, :])[0]
    K, ship = len(obs.mask), len(obs.ship)
    ast = x[ship:ship + K * 8].reshape(K, 8)
    mask = x[ship + K * 8:]
    assert (mask[:3] == 1).all() and mask[3:].sum() == 0
    visible = np.flatnonzero(pruned.mask)
    assert np.allclose(ast[:3], pruned.ast[visible])      # same rocks, nearest-first order
    assert np.allclose(x[:ship], flatten(pruned)[:ship])   # ship part untouched


@pytest.mark.parametrize("kind", ["knn", "logreg"])
def test_other_pilot_kinds_train_and_act(tmp_path, kind):
    db = tmp_path / "demos_bot.sqlite"
    record_autopilot_runs(db, seeds=(1, 2))
    pilot = BCPilot(kind=kind, compact=True, n_neighbors=3, wall_inputs=True).fit(load_demos([str(db)]))
    game = AsteroidGame(seed=9, difficulty="easy")
    pilot.reset()
    assert pilot.act(prune(build_observation(game.get_state(), game.s), "closest_now", 3)) in ACTIONS
    with pytest.raises(ValueError):
        BCPilot(kind="tree")


def test_nearest_neighbors_matches_sklearn():
    from sklearn.neighbors import KNeighborsClassifier
    from game.pilot import NearestNeighbors
    rng = np.random.default_rng(0)
    X, y, Q = rng.normal(size=(500, 12)), rng.integers(0, 6, 500), rng.normal(size=(20, 12))
    ours = NearestNeighbors(7).fit(X, y).predict_proba(Q)
    theirs = KNeighborsClassifier(7).fit(X, y).predict_proba(Q)
    assert np.allclose(ours, theirs)


def test_sim_records_one_impact_speed_per_hit():
    from evaluate import AutopilotBaseline
    total = 0
    for seed in (1, 2, 3, 4, 5):
        r = run_episode(AutopilotBaseline(), seed, "hard")
        assert len(r["impact_speeds"]) == r["hits"]
        assert all(v >= 0 for v in r["impact_speeds"])
        total += r["hits"]
    assert total > 0                                  # the autopilot does get hit on hard


def test_final_test_dry_run_and_one_shot_guard(tmp_path, monkeypatch, capsys):
    import final_test
    db = tmp_path / "demos_bot.sqlite"
    record_autopilot_runs(db)
    real = final_test.run_job
    monkeypatch.setattr(final_test, "run_job", lambda *a, **kw: real(*a, files=[str(db)], **kw))
    out = str(tmp_path / "final.csv")
    args = ["--n", "2", "--pilots", "2", "--out", out,
            "--conditions", "sees_all", "random_5", "dagger", "autopilot"]
    assert final_test.main(args) == 0
    rows = final_test.read_rows(out)
    assert len(rows) == (3 * 2 + 1) * 2             # 3 learned x 2 pilots + autopilot, 2 fields each
    assert all(len(r["impact_speeds"]) == r["hits"] for r in rows)
    s = final_test.summarize(rows)
    assert s["autopilot"]["success"] == 1.0 and s["sees_all"]["pilots"] == 2
    assert final_test.main(args) == 0               # rerun: nothing left to do
    assert len(final_test.read_rows(out)) == len(rows)
    # --final never overwrites an existing test results file
    assert final_test.main(["--final", "--out", out]) == 1
    assert "used once" in capsys.readouterr().out

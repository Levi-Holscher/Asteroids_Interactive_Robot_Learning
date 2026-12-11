"""HG-DAgger: who controls each tick, recording, loading only human ticks, retraining."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")     # no window needed for these tests

import config
import train_dagger
from evaluate import AutopilotBaseline
from game.demos import load_demos
from game.pilot import BCPilot
from game.recorder import Recorder
from game.sim import GAME_VERSION, Action, AsteroidGame
from play_dagger import DAGGER_NOTE, choose_control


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


def record_dagger_run(path, human_ticks, n_ticks=30, seed=4, outcome="timeout"):
    """A 'dagger' run: the human holds thrust on `human_ticks`, a bot flies the rest.
    It ends as a timeout (not a win) on purpose: corrections count even in lost runs."""
    rec = Recorder(str(path))
    game = AsteroidGame(seed=seed, difficulty="easy")
    rec.start_episode(game, "levi", GAME_VERSION, notes=DAGGER_NOTE)
    for t in range(n_ticks):
        if t in human_ticks:
            a, keys = Action(1, True), {"left": 1, "right": 0, "thrust": 1}
        else:
            a, keys = Action(0, False), None
        rec.log_step(game.get_state(), a, keys)
        game.step(a)
    rec.log_step(game.get_state(), None)
    rec.end_episode(game, outcome)
    rec.close()


def test_choose_control():
    assert choose_control((0, 0, 0), False) == "pilot"
    assert choose_control((1, 0, 0), False) == "human"
    assert choose_control((0, 0, 1), False) == "human"
    assert choose_control((0, 0, 0), True) == "human"     # a quick tap counts too


def test_loader_uses_only_human_ticks_of_dagger_runs(tmp_path):
    db = tmp_path / "demos_levi.sqlite"
    record_autopilot_runs(db, seeds=(1,))
    human = {5, 6, 7, 20}
    record_dagger_run(db, human)

    normal = load_demos([str(db)])                         # default: dagger runs excluded
    assert not any(r["dagger"] for r in normal.run_info)

    corr = load_demos([str(db)], dagger="only")
    assert len(corr.run_info) == 1 and corr.run_info[0]["dagger"]
    assert sorted(corr.ticks.tolist()) == sorted(human)    # only the human's ticks
    assert set(corr.y.tolist()) == {5}                     # left + thrust = ACTIONS index 5
    # previous action is whoever acted on the tick before: pilot (no thrust) before tick 5
    prev = dict(zip(corr.ticks.tolist(), corr.prev.tolist()))
    assert prev[5] == 1 and prev[6] == 5                   # 1 = straight, no thrust

    both = load_demos([str(db)], dagger="include")
    assert len(both.y) == len(normal.y) + len(human)
    with pytest.raises(ValueError):
        load_demos([str(db)], dagger="sometimes")


def test_loader_drops_abandoned_dagger_runs(tmp_path):
    db = tmp_path / "demos_levi.sqlite"
    record_dagger_run(db, {1, 2, 3}, outcome="quit")       # ESC: thrown away
    record_dagger_run(db, {5, 6})                           # kept
    corr = load_demos([str(db)], dagger="only")
    assert len(corr.run_info) == 1 and len(corr.y) == 2


def test_dagger_app_records_pilot_and_human_ticks(tmp_path):
    pytest.importorskip("pygame")
    from play_dagger import DaggerApp
    db = tmp_path / "demos_bot.sqlite"
    record_autopilot_runs(db, seeds=(1, 2))
    pilot = BCPilot(seed=0).fit(load_demos([str(db)]))
    pilot_path = tmp_path / "pilot.pkl"
    pilot.save(str(pilot_path))

    class Args:
        player = "levi"
        pilot = str(pilot_path)
        speed = 1.0
        difficulty = "easy"
        seed = 5
        db = str(tmp_path / "demos_levi.sqlite")
        no_record = False
        random_start = False

    app = DaggerApp(Args())
    app.start_run()
    for t in range(12):
        if t in (3, 4):
            app.thrust_tap = True                          # simulate the human tapping SPACE
        app.tick()
        assert app.control == ("human" if t in (3, 4) else "pilot")
    app.end_run("timeout")                                  # ("quit" = thrown away)
    app.recorder.close()

    corr = load_demos([Args.db], dagger="only")
    assert sorted(corr.ticks.tolist()) == [3, 4]
    assert app.human_ticks == 2


def test_train_dagger_round_with_corrections(tmp_path):
    db = tmp_path / "demos_levi.sqlite"
    record_autopilot_runs(db)
    record_dagger_run(db, {2, 3, 4})
    seeds = list(config.VALIDATION_SEEDS)[:2]
    model = str(tmp_path / "round1.pkl")
    row = train_dagger.train_and_score(1, 0, seeds, 1, -500, model, files=[str(db)])
    assert row["dagger_ticks"] == 3 and row["dagger_runs"] == 1
    assert row["n"] == 2 and os.path.exists(model)
    row0 = train_dagger.train_and_score(0, 1, seeds, 1, -500, model + "x", files=[str(db)])
    assert row0["dagger_ticks"] == 0
    assert not os.path.exists(model + "x")                 # only seed 0 is saved


def test_correction_weight_pulls_pilot_toward_corrections(tmp_path):
    db = tmp_path / "demos_levi.sqlite"
    record_autopilot_runs(db)
    record_dagger_run(db, set(range(5, 25)))               # 20 ticks of "left + thrust"
    data, n_corr, _ = train_dagger.load_round_data(1, True, files=[str(db)])
    assert n_corr == 20
    corr = data._replace(X=data.X[-n_corr:], prev=data.prev[-n_corr:])
    taken = data.y[-1]                                     # the action the human held

    def p_taken(weight):
        pilot = BCPilot(seed=0, correction_weight=weight).fit(data)
        return pilot.action_probs(corr.X, corr.prev)[:, taken].mean()

    assert p_taken(20.0) > p_taken(1.0)


def test_round_data_pruned_keeps_corrections(tmp_path):
    """final_test.py's pruned DAgger conditions: pruning applies to base demos AND
    corrections, and changes no row counts."""
    from evaluate import prune
    db = tmp_path / "demos_levi.sqlite"
    record_autopilot_runs(db)
    record_dagger_run(db, set(range(5, 25)))
    full, n_full, _ = train_dagger.load_round_data(1, True, files=[str(db)])
    rng = np.random.default_rng(0)
    pruned, n_pruned, _ = train_dagger.load_round_data(
        1, True, files=[str(db)], prune=lambda obs: prune(obs, "closest_now", 2, rng))
    assert n_pruned == n_full == 20
    assert pruned.X.shape == full.X.shape
    assert not np.array_equal(pruned.X[-n_pruned:], full.X[-n_full:])   # corrections pruned too


def test_read_rows_without_weight_column(tmp_path):
    path = tmp_path / "old.csv"
    path.write_text("round,train_seed,base_ticks,dagger_ticks,dagger_runs,n,top,wall,timeout,"
                    "hits,hit_free,score\n0,0,10,0,0,100,81,19,0,251,8,-635.0\n")
    rows = train_dagger.read_rows(str(path))
    assert rows[0]["weight"] == 1.0
    train_dagger.report(rows)                              # prints without crashing


def test_score_runs():
    runs = [dict(outcome="win", hits=0), dict(outcome="win", hits=2),
            dict(outcome="out_of_bounds", hits=1), dict(outcome="timeout", hits=0)]
    s = train_dagger.score_runs(runs, -500)
    assert (s["top"], s["wall"], s["timeout"], s["hits"], s["hit_free"]) == (2, 1, 1, 3, 1)
    assert s["score"] == pytest.approx((2000 - 1000 - 1500) / 4)


def test_control_select_runs_renumbers(tmp_path):
    import dagger_control
    db = tmp_path / "demos_bot.sqlite"
    record_autopilot_runs(db, seeds=(1, 2, 3))
    data = load_demos([str(db)], outcomes=("win", "out_of_bounds", "timeout"))
    sub = dagger_control.select_runs(data, np.array([True, False, True]))
    assert len(sub.run_info) == 2 and set(sub.runs.tolist()) == {0, 1}
    assert len(sub.y) == data.run_info[0]["ticks"] + data.run_info[2]["ticks"]

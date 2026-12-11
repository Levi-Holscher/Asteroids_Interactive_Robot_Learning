# CLAUDE.md: project context for Claude Code

CS 7648 Interactive Robot Learning (Georgia Tech, Fall 2026) team project.
Team: Levi Holscher, Muktaka Joshipura, Adrian Kalisz. Final deadline: Dec 14, 2026.
Budget: ~10 hours/person/week, including paper and presentation, so keep solutions simple.

## Team and lanes

Work is split into three lanes so all three people can work at once. Lanes not yet claimed
(as of Nov 9, 2026); update this table when they are.

| Lane | Owner | Owns |
|---|---|---|
| Data & humans | TBD | game tweaks, held-out test seeds, demo recording, freeze-frame marking tool, marking sessions |
| Pilot | TBD | Gym environment wrapper, behavior cloning warm-start pilot, GAIL/AIRL if time allows, evaluation script |
| Focus | TBD | observation builder, focus model, pruning rules (focus / closest_now / min_approach / random) |

- Levi is newer to CS and git: explain commands and changes step by step, with diagrams
  where helpful, before doing them.
- To avoid waiting on each other: agree on the observation builder's output format first, then
  use stand-ins until real data exists (bot demos for the pilot, rule-based fake marks for
  the focus model).
- Git workflow: never commit straight to `main`. One branch per piece of work, named
  `<name>/<topic>` (e.g. `levi/marking-tool`), merged through a pull request that a
  teammate looks at.

### Subtasks (ID: task — waits on)

"Waits on" = must finish first. "(later: X)" = a stand-in is used until X delivers real data.

Data & humans
- D1: per-person demo files `data/demos_<name>.sqlite` — nothing (done; how to share the
  files between laptops is still open, see Environment)
- D2: held-out test seed list in `config.py`; `play.py` refuses to record on them — nothing
  (done: seeds ≥ 900,000 reserved; `TEST_SEEDS` and `VALIDATION_SEEDS`, 100 each)
- D3: game tweaks the team agrees on — nothing. Proposed (not built yet, needs team OK):
  (a) field thins from ~43 to ~30 asteroids in the first 10 s (start is denser than the
  spawn rate sustains; side spawns skip the bottom 25%): fix with a ~10 s warm-up before
  t = 0, a configurable side-spawn height (~5%), then tune spawn_per_sec;
  (b) remove asteroid acceleration (barely visible; makes t*/d_min exact): accel_max = 0
  in every difficulty, no code change. Do these before recording real demos.
- D4: written recording plan (difficulty, runs per person, practice runs discarded) — nothing
- D5: marking tool v1: pause replay, click asteroids, save
  (episode_id, tick, asteroid_id, relevant) to `data/marks_<name>.sqlite` — nothing
  (done: `mark.py`. Each row also stores `demo_file`, since every demo file numbers its
  episodes from 1, and `marker`. A saved frame stores every live asteroid, relevant 1/0)
- D6: marking tool v2: auto-jump to frames worth marking, keyboard next/skip — D5
- D7: collect 100 demo runs + 300 marked frames (everyone) — D1, D5 (Dec 7: 142 runs
  (Muktaka 126 easy, Levi 16 medium/hard); 10 marked frames. Record on easy. Recovery demos:
  `play.py --random-start` starts near a wall; tagged notes='random_start')
- D8: ~30 frames marked by 2+ people to measure human agreement — D5
  (10 so far, Dec 8: Levi re-marked Muktaka's 10 frames in run 2. Same rocks 4/10, at least
  one in common 7/10. Details in `docs/focus_experiments.md`. Still want ~20 from another run)

Pilot
- P1: Gym environment wrapper (reset(seed), step(action) → observation, reward, done) — F1
- P2: bot demo generator → `data/demos_bot.sqlite` — nothing
- P3: demo loader: all demo files → (observation, action) arrays — F1 (done Dec 7: `game/demos.py`,
  `load_demos()`, `split_by_run()`, `with_mirrored()` left-right mirroring)
- P4: behavior cloning pilot on masked observations — P2, P3 (later: D7) (done Dec 7:
  `game/pilot.py` `BCPilot`, `train_bc.py`. Easy, 118 runs + mirroring: ~70% success, ~2.8 hits
  on validation seeds, varies 56-82% by training seed, so train 3+ seeds per condition.
  Memory of the last action made it worse (copycat: 12-14%). Wall-time inputs didn't help:
  humans are within 1 s of a wall on 0.1% of ticks vs the pilot's 0.9%, so the demos hold no
  recovery examples. Learning curve: 15/30/60/118 runs -> 15/40/53/68% success.
  Recovery demos + wall-time inputs together DO help (Dec 7, Levi's 48 winning --random-start
  runs in demos_levi.sqlite, 3 training seeds x first 50 validation seeds each):
  standard inputs 68% without / 69% with recovery; wall inputs 68% without / 79% with,
  wall losses 45 -> 28 of 150. Neither alone helped. Confirm on more seeds before the paper)
- P5: evaluation script on the held-out seeds, 95% CIs — P1, D2 (done Dec 7: `evaluate.py`,
  baselines `--baseline autopilot|random`; autopilot = 100% success, 2.1 hits on easy;
  `viz_runs.py` records/renders pilot runs)
- P6: learning curves vs number of demos / training time — P4, P5
- P7 (reach): GAIL / AIRL via the `imitation` library — P1, P4 (not planned: needs RL
  training; HG-DAgger chosen instead, see P8)
- P8: HG-DAgger, a human takes over a flying pilot and the corrections retrain it — P4
  (built Dec 8: `play_dagger.py`, `train_dagger.py`, `load_demos(dagger=...)`; walkthrough
  in `docs/hg_dagger.md`. Dec 9, Levi: score round 0 −695 → round 1 −600 → round 2 −488
  (walls 16% → 8%, hits flat); counting corrections 3× (`DAGGER_CORRECTION_WEIGHT`) → −260,
  hits 2.7 → 2.2; round 3 (3×, 6,898 correction ticks) −237, walls 6%: leveled off, so
  rounds stop here. Equal-ticks control (`dagger_control.py`, ~6,900 ordinary demo ticks at
  3×) −738, no better than round 0: the gain is from the corrections, not more data.
  ESC-abandoned dagger runs are dropped from training)

Focus
- F1: observation contract: function signature, array shapes, docstring, shape-correct stub.
  Do first; the pilot lane codes against it — nothing (done: `game/observation.py`)
- F2: real observation values (t*, d_min, wall gaps) + tests. Also measure how often a
  would-hit asteroid (d_min ≤ 0 within the horizon) is dropped because it isn't in the K
  nearest; if not near 0%, change the slot order (e.g. would-hit asteroids first) — F1
  (done, Nov 25. Dropped would-hit rocks with K = 20, random-flying bot, 60 seeds: easy 0.7%,
  medium 10%, hard 12%; nearly all have t* ≥ 1.5 s, median 2.2 s, so they get a slot as
  they approach. Slot order still nearest-first; the team decides whether to change it)
- F3: rule-based fake marks (e.g. relevant if d_min < threshold) — F2
- F4: pruning rules (all / closest_now / min_approach / random) that set the mask — F1 (done
  Dec 7: `prune()` in `evaluate.py`, `--prune RULE --k N`).
  closest_now = smallest gap right now; min_approach = smallest predicted miss distance
  d_min over the look-ahead (was called "soonest"; it is not soonest-to-hit: among rocks on
  a collision course it prefers the most head-on one, not the earliest)
- F5: focus model (logistic regression first) — F2, F3 (later: D7)
  (done Dec 8, trained on real marks, so F3 fake marks were skipped: `game/focus.py`,
  `train_focus.py`. Inputs: 8 asteroid values + ship vx, vy + 1/(1+rank) by closest_now and
  by min_approach. Biggest weights: dy (rocks above the ship), gap, d_min)
- F6: agreement of focus model with held-out human marks — F5, D7
  (first pass Dec 8: 93 frames / 9 runs, 5 folds split by run. Headline = share of frames
  where ALL marked rocks are in the rule's top k, k = 1/2/3/5/10: focus .51/.75/.84/.97/1.00,
  min_approach .50/.71/.82/.93/.99, closest_now .34/.49/.65/.81/.97, random ~.05-.45.
  Focus vs min_approach gap is within noise at this data size; learning curve flat. Also
  tried "inflated ship" rules (rocks passing within 0.01-0.15 wu ranked by soonest t*), alone
  and as model inputs, plus per-margin impact inputs (hits_m flag + t_hit_m time to first
  come within m; tried m = 0.01/0.03/0.07 and 0.05/0.15/0.30, the larger set covering 98 of
  113 marked rocks): no better than the 12-input model, so not kept. The impact inputs
  repeat what d_min already says. Rerun with more marks. Full write-up with every table:
  `docs/focus_experiments.md`)
- F7: focus model plugged into the pruner, sweep k = 1, 2, 3, 5 — F4, F5
  (Dec 9, 10 pilots, clean demos, k = 5, validation: all −772 ± 59; focus −1023 best of the
  pruning rules but within noise of min_approach −1112 / closest_now −1118 / random −1157.
  Side experiment: nearest-neighbor pilot 36% success, logistic regression 0%; the neural net
  stays. Learning curve (15/30/60/all runs): sees-all has the best score at every size; pruned pilots reach the top more often but take ~1 more hit; training time the same for every rule. Details: docs/focus_experiments.md, last three sections)
  FINAL TEST (Dec 10, 100 test fields, final_test.py): sees all −745, focus −1073, min_approach −1196, closest_now −1106, random −1220, DAgger −340, autopilot −55. DAgger − sees all +406 ± 90 (10/10 seeds). Table: docs/focus_experiments.md, last section
  ADDED after the main test run (Dec 10, settings fixed beforehand; results/final_test_dagger_pruned.csv):
  DAgger data pruned to top 5: focus −273, min_approach −371, closest_now −425, random −620
  (DAgger sees all −340). Focus beats every rule and sees-all (+66 ± 41, 9/10 seeds)

Final: X: comparison runs for the paper — P4, P5, F7

### Observation contract (F1, full details in the `game/observation.py` docstring)

Called "observation" (not "features") to avoid confusion with the hand-made reward features
of inverse RL methods. `build_observation(state, settings, K=20, horizon=2.5)` returns an
`Observation` with `ship` (8,): vx, vy, cos_h, sin_h, gap_left/right/bottom/top; `ast`
(K, 8) sorted nearest first: dx, dy, dvx, dvy, r, t_star, d_min, gap (relative to the ship;
gaps/d_min are edge-to-edge, ≤ 0 = touching/will hit); `mask` (K,) int8, 1 = visible; `ids` (K,)
-1 = empty slot. Spent asteroids are excluded. Pruning only zeroes `mask` via `with_mask()`;
`flatten()` gives the pilot one vector. K and horizon live in `config.py` (OBS_*), not in the
recorded game settings.

## The research question (from the revised proposal)

Teach a computer to fly a spaceship through an asteroid field from human demonstrations,
and let humans teach it **what to pay attention to**. People pause ("freeze-frame") recorded
runs and mark which asteroids matter for the next move. A **focus model** (saliency predictor)
learns from those marks, and the **pilot** only sees the asteroids the focus model picks.
Claim to test: human-guided focus makes learning faster and better than seeing everything.

Related work we build on: AGIL (Zhang et al. 2018, human gaze → attention → imitation),
Atari-HEAD dataset, ViSaRL (Liang et al. 2024, human saliency for RL), COACH (Celemin &
Ruiz-del-Solar 2015, corrective human feedback), LIFI (Hedlund-Botti et al., features from
interventions).

### Checkpoints
- **Midterm:** game + freeze-frame marking tool complete; 100 human demo runs; 300
  human-marked frames; a first warm-start pilot and a first focus model trained.
- **Final:** pilots trained on human-pruned inputs compared against (1) unpruned (all
  asteroids), (2) randomly pruned, (3) closest-asteroid rule, on 100 held-out test fields
  each. Metrics: hits, success rate, training time. Paper + presentation.

### Planned pipeline (build in this order)
1. **Observation builder**: per-asteroid values relative to the ship (relative position,
   relative velocity, radius, time of closest approach t* and miss distance d_min over a
   short horizon ~2-3 s) + ship state (velocity, heading, wall/goal distances).
   Pad to a fixed K slots with an "is real" flag when fewer asteroids exist.
2. **Demo loader**: read `data/demos.sqlite` → (state, action) pairs. Each `steps` row is
   the state BEFORE the action plus the action taken; the final row has NULL action.
3. **Warm-start pilot**: behavior cloning (AGIL-style) on all asteroids = the "sees
   everything" baseline. The proposal also mentions a GAIL-style objective; the team still
   needs to pick ONE name/method and use it consistently.
4. **Freeze-frame marking tool**: reuse `replay.py`; pause, click asteroids → store
   (episode_id, tick, asteroid_id, relevant 0/1) in a new table/database.
5. **Focus model**: predicts per-asteroid relevance from the observation rows, trained on the marks.
   Check agreement with held-out human marks.
6. **Pruned pilots**: pilot sees only the top-k asteroids (k = 1, 2, 3, maybe 5) chosen by:
   focus model / closest_now / min_approach / random, plus the see-everything baseline.
7. **Evaluation**: 100 held-out seeds (never used for demos), 95% confidence intervals.
Optional/reach: human-in-the-loop corrections during training; recovering a reward function.

## Code layout

- `config.py`: all settings for the main game (field 1.6 × 3.0 world units, 20 Hz ticks,
  speed cap, rotation mode, scoring, difficulty presets, visible margin around walls).
- `game/sim.py`: headless main game. `AsteroidGame(seed, difficulty, settings)`,
  `.step(Action(turn, thrust))`, `.get_state()`, `.done`, `.outcome`. `ACTIONS` = 6 discrete
  actions. `turn`: +1 = rotate left (CCW), -1 = right, 0 = none. No pygame here.
- `game/settings.py`: `default_settings(**overrides)` snapshot of config.py.
- `game/recorder.py`: SQLite recording (`episodes`, `steps` tables) + `load_episode()`.
  One file per player: `demo_db_path(player)` → `data/demos_<player>.sqlite`;
  `find_demo_dbs()` lists them all (the old shared `data/demos.sqlite` = early test runs).
  Always read recordings through `load_episode()`, which decodes both storage formats.
  Refuses to record on held-out seeds (`held_out_seeds=False` turns that off; Dodge Run does).
- `game/seeds.py`: held-out seeds. Every seed ≥ `config.RESERVED_SEED_START` (900,000) is
  for evaluation only; `random_demo_seed()` picks a safe one. Tune on `VALIDATION_SEEDS`;
  use `TEST_SEEDS` once, for the final comparison.
- `game/observation.py`: `build_observation()`, `with_mask()`, `flatten()`: what the
  learning pilot sees (contract above). `state_from_step(step)` turns a recorded step
  from `load_episode()` into the same state dict, so demos and live games share one path.
- `game/render.py`: shared pygame drawing (Renderer); `play.py` / `replay.py` use it.
- `play.py --player <name>`: keyboard play + recording (arrows rotate, SPACE thrust).
  `replay.py --player <name> --list` / `--episode N` (or `--db <file>`). `export_csv.py` dumps the DB to CSV. `bot_example.py`: headless loop.
- `play_dagger.py --player <you> --pilot models/dagger_roundN.pkl [--speed 0.5]`: the pilot
  flies, hold a key to take over; runs saved with notes "dagger", only human ticks (saved
  keys) are training data. `train_dagger.py --round N` retrains on base demos + all
  corrections and scores 3 pilots (results/dagger_rounds.csv). See `docs/hg_dagger.md`.
  `dagger_control.py --ticks N`: same training with N ordinary demo ticks instead of
  corrections (the "is it just more data?" control, results/dagger_control.csv).
- `run_f7.py`: F7 sweep, trains and flies a pilot per (pruning rule, k, training seed),
  results/f7_sweep.csv, `--report` for the table. `config.MAIN_K = 5` is the main k.
- `make_paper_figures.py` / `make_talk_clips.py`: the paper's game figure and the talk's video clips, written into the paper repo (`figures/`, `slides/media/`; clips need ffmpeg).
- `final_test.py`: the final comparison (8 conditions, 10 pilots each, one row per run with
  impact speeds). Default = validation fields (rehearsal Dec 9 reproduced every earlier
  number, 7 min). `--final` = the 100 TEST fields, run ONCE; refuses if
  results/final_test.csv exists (`--resume` finishes an interrupted run). Uses
  `models/focus.pkl`, which is committed (forced past .gitignore) so every machine uses the
  same focus model. `impact_score.py`: impact-speed side analysis.
- `mark.py --marker <you> --player <whose demos> --episode N`: freeze-frame marking. Pause,
  click asteroids that matter, ENTER saves the frame (clicked = 1, every other live
  asteroid = 0); unsaved clicks are dropped when you change tick. Logic lives in
  `MarkSession` (no pygame, tested). Storage: `game/marks.py` (`MarkStore`,
  `marks_db_path()`, `find_marks_dbs()`, `load_marks()`), one file per marker.
- `train_focus.py`: trains the focus model on all marks files, prints held-out agreement
  (focus / min_approach / closest_now / random, top-k precision and recall), a learning curve and the
  weights, saves `models/focus.pkl`. Code in `game/focus.py`: `FocusModel`, `focus_inputs()`,
  `rank_slots(obs, rule, model)` (best-first slot order, for F7 pruning), `load_mark_frames()`.
- Second game **Dodge Run**: `dodge_config.py`, `game/dodge.py` (`DodgeGame`, 3 actions,
  same `Action` type: turn +1 = slide left), `play_dodge.py`, DB `data/dodge_demos.sqlite`.
  Score = hits only; movement is tracked but not scored.
- Third game **Lattice Gate** (grid, turn-based): `grid_config.py`, `game/grid.py`
  (`GridGame`, actions STAY/UP/DOWN/LEFT/RIGHT = 0-4, `shortest_safe_path()` oracle,
  `GridRecorder`), `play_grid.py` (`--list`, `--replay N`), DB `data/grid_demos.sqlite`.
- Current project focus is the **main asteroid game**; Dodge Run and Lattice Gate are kept
  but not part of the current proposal.
- `tests/`: `python -m pytest -q` (126 tests at last count). Keep them passing; add tests
  for new code.

## Important behaviors / invariants

- **Same seed = same asteroid field regardless of player actions.** Asteroids are physics
  objects that bounce off each other; an asteroid that hits the ship becomes "spent"
  (harmless, drawn dim) but stays in the physics, so the field never depends on the player.
  Don't break this. It's what makes humans and bots comparable on identical fields.
- Hits don't end a run (1 s invulnerability). Out of bounds (side/bottom walls) or a timeout
  are losses; crossing the top (or a gate) is a win.
- Recorded runs store their full settings JSON, so replays stay valid after code changes.
- Observations are computed from recorded raw states (asteroid x, y, vx, vy, ax, ay, r,
  spent), so old demos can be reprocessed when the observation builder changes.
- The headless sim runs roughly 300-1000× real time, so CPU is enough; no GPU needed.

## Environment

- Windows + PyCharm; Python 3.10-3.12 recommended (3.14 can't install Box2D and may need
  `pygame-ce` instead of `pygame`). `pip install -r requirements.txt`.
- Teammates work on different machines and sync through GitHub
  (Levi-Holscher/Asteroids_Interactive_Robot_Learning). Run `git pull` before starting.
- Demo files use a compact recording format (positions rounded to 3 decimals, compressed,
  radius/acceleration stored once per asteroid): ~0.20 MB per 10 s run, ~10x smaller than
  the old format, which `load_episode()` still reads. They are binary, so git can't merge
  them; per-player files avoid that. GitHub rejects files over 100 MB.
- PowerShell 5 doesn't support `&&`; give commands one per line.

## Working style for this repo

- Keep tunable numbers in config files, not hard-coded.
- Prefer small, readable code over clever frameworks; the team is newer to CS
  (mechanical engineering background).
- When writing math in docs or messages, use Unicode subscripts (t*, d_min is OK in code)
  and plain names for methods rather than piles of acronyms.

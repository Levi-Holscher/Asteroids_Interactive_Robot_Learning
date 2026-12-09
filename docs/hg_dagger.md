# HG-DAgger: how it works, under the hood

Human-gated DAgger: a trained pilot flies, you take over when it gets into trouble, and
the pilot is retrained on your corrections. Built Dec 8, 2026, on branch `levi/hg-dagger`.

## The idea in one picture

```
 Behavior cloning (what we had)          HG-DAgger (new)

 human flies ──► demos ──► pilot          pilot flies ──► gets in trouble
                                              │
 The pilot only ever saw situations           ▼
 a GOOD human got into. When it drifts    you hold a key = you fly ("takeover")
 somewhere no human went (near a wall,        │
 a rock incoming), it has no idea what        ▼
 to do. Small mistakes snowball.          your ticks saved as new demos
                                              │
                                              ▼
                                          retrain on old demos + corrections
                                              │
                                              ▼
                                          new pilot ──► repeat (rounds)
```

The point: behavior cloning learns from the situations *humans* get into. The pilot gets into
different, worse situations. DAgger collects human answers for exactly those situations.
(Ross et al. 2011 is DAgger; Kelly et al. 2019 is the "human-gated" version, where the
human decides when to take over instead of labeling everything.)

## The three pieces

| File | What it does |
|---|---|
| `play_dagger.py` | The game window, but the pilot presses the keys unless you hold one |
| `game/demos.py` (`dagger=` option) | Loads only YOUR ticks from correction runs |
| `train_dagger.py` | Each round: retrain on demos + all corrections so far, score it, save it |

### 1. `play_dagger.py`: the takeover

It reuses the normal game (`App` from `play.py`) and changes only who decides the action
each tick:

```python
def current_action(self):
    human_action, raw = super().current_action()        # what your keys say
    held = (raw["left"], raw["right"], raw["thrust"])
    self.control = choose_control(held, tapped)         # any key held -> "human"
    if self.control == "human":
        return human_action, raw        # keys saved   -> this tick is YOURS
    obs = build_observation(self.game.get_state(), self.game.s)
    return self.pilot.act(obs), None    # no keys saved -> this tick is the PILOT's
```

The trick for telling ticks apart later: the recorder already has `key_left / key_right /
key_thrust` columns. On your ticks they hold your keys; on pilot ticks they are empty
(NULL). The run is saved with `notes = "dagger"` in your normal demo file.

`--speed 0.5` shows the game at half speed. Physics is unchanged (a tick is still 1/20 s
of game time); it's just drawn more slowly so you have time to react.

### 2. The loader: only your ticks count

In `load_demos(..., dagger="include")`, for a dagger run:

```python
is_human = (not is_dagger) or st.get("key_left") is not None
```

Pilot ticks are skipped: the pilot's own choices are not demonstrations. Your ticks become
normal (observation → action) examples. Two details:
- "previous action" for your first takeover tick is the *pilot's* last action (that is what
  really happened just before), in case a pilot with memory is used.
- the "wins only / max hits" filters don't apply to dagger runs: a good correction is
  useful even if the run went badly later.

By default (`dagger="exclude"`) nothing changes for `train_bc.py`, `run_f7.py` etc.

### 3. `train_dagger.py`: a round

1. Data = base demos (easy wins with ≤ 1 hit: the best data from our tests) + every
   correction tick so far. Round 0 = no corrections.
2. Train 3 pilots (training seeds 0, 1, 2) with the usual setup: sees all 20 asteroids,
   mirrored data, wall inputs. Seed 0 is saved as `models/dagger_round<N>.pkl` (the one you
   fly next). Three pilots because pilots differ a lot by training seed.
3. Fly each on the 100 validation fields. Score: +1000 top, −1000 wall, 0 timeout,
   −500 per hit; plus hit-free success.
4. Save to `results/dagger_rounds.csv`, print every round.

## How to run a round (morning)

```powershell
python play_dagger.py --player levi --pilot models/dagger_round0.pkl
```

- Watch the pilot. When it's about to hit a rock or drift toward a wall, hold the keys and
  fly it out of trouble, then let go. Aim for short, clear corrections, not flying whole runs.
- About 20 runs (~5 minutes). Close the window when done.
- Messed up a run (pressed the wrong key, wasn't paying attention)? Press ESC to abandon
  it: abandoned runs (outcome "quit") are not used for training. Don't use ESC just
  because the run went badly; corrections in a lost run are still good data.
- Try `--speed 0.5` if normal speed is too fast to react.

```powershell
python train_dagger.py --round 1
```

Retrains with your corrections (~1 minute) and prints the table. Then fly
`models/dagger_round1.pkl` the same way, `--round 2`, and so on (3 rounds is plenty).
Correction ticks count `DAGGER_CORRECTION_WEIGHT` (3) times; `--weight W` tries another
weight and saves it as `models/dagger_round<N>_w<W>.pkl`.

## Results so far (Dec 9, Levi correcting, half speed, 100 validation fields × 3 pilots)

| Round | Weight | Corrections | Score (3 pilots) | Reach top | Wall | Hits/run | Hit-free |
|---|---|---|---|---|---|---|---|
| 0 | – | 0 ticks | −695 (−635 / −780 / −670) | 83% | 16% | 2.74 | 5.7% |
| 1 | 1× | 1,794 ticks / 19 runs | −600 (−605 / −520 / −675) | 87% | 12% | 2.71 | 4.3% |
| 2 | 1× | 3,643 ticks / 36 runs | −488 (−535 / −450 / −480) | 92% | 8% | 2.67 | 6.3% |
| 2 | **3×** | same | **−260** (−215 / −405 / −160) | 92% | 8% | **2.21** | 9.7% |
| 2 | 5× | same | −338 (−440 / −390 / −185) | 91% | 9% | 2.33 | 8.3% |
| 2 | 10× | same | −280 (−235 / −315 / −290) | 91% | 9% | 2.21 | 8.7% |
| 3 | 3× | 6,898 ticks / 60 runs | −237 (−285 / −255 / −170) | 94% | 6% | 2.24 | 7.3% |

Round 3 corrected the weighted round-2 pilot (`dagger_round2_w3.pkl`), 26 runs (2 abandoned).
It is within noise of round 2 at 3× (−237 vs −260): **the gains have leveled off**. Walls kept
falling a little (8% → 6%); hits stayed at ~2.2.

### With 10 pilots each (Dec 9)

`train_dagger.py --pilots 10 --out results/dagger_rounds_10p.csv`, `dagger_control.py
--pilots 10 --out results/dagger_control_10p.csv`. 95% interval over the 10 pilots:

| | Score [95%] | Reach top | Wall | Hits/run | Hit-free |
|---|---|---|---|---|---|
| Round 0 (base demos) | −772 [−830, −713] | 80% | 19% | 2.76 | 4.1% |
| Control (+~6,900 ordinary ticks, 3×) | −798 [−876, −719] | 80% | 19% | 2.82 | 3.1% |
| Round 3 (+6,898 correction ticks, 3×) | **−273 [−333, −213]** | 96% | 4% | 2.37 | 8.2% |

### Equal-ticks control: is it the corrections, or just more data?

`python dagger_control.py --ticks 6898`: same training as round 3 (base demos + extra ticks
counted 3×), but the extra ~6,900 ticks are **ordinary demos** instead of corrections
(whole easy runs that reached the top with 2+ hits, the only easy demos not already in the
base data; 15-17 runs sampled per pilot).

| Extra data (3×) | Score (3 pilots) | Reach top | Wall | Hits/run | Hit-free |
|---|---|---|---|---|---|
| none (round 0) | −695 | 83% | 16% | 2.74 | 5.7% |
| ~6,900 ordinary demo ticks | −738 (−770 / −560 / −885) | 83% | 16% | 2.81 | 3.3% |
| 6,898 correction ticks (round 3) | **−237** (−285 / −255 / −170) | 94% | 6% | 2.24 | 7.3% |

Ordinary extra data did nothing; the same amount of correction data gained ~460 points. So the
gain comes from *what* the corrections show (how to get out of the pilot's own mistakes),
not from having more data. Caveat: the ordinary extra runs had more hits than the base
runs, so they're somewhat worse demos; freshly flown ordinary demos would be the cleanest
control. `results/dagger_control.csv`.

For reference: straight-up autopilot (ignores asteroids) +90, humans about +250 on this score.

What we learned:
- With equal weight (1×), corrections fixed **walls** (16% → 8%) but not **rocks** (hits flat
  at ~2.7). A wall save is one simple pattern that repeats; a rock dodge is ~0.3 s, depends on
  exact geometry, and was only a few % of the training ticks.
- Counting each correction tick 3× (`--weight`, `config.DAGGER_CORRECTION_WEIGHT`, now the
  default) brought hits down to 2.2 and the score up by ~230 points. 3×, 5× and 10× all land
  within the pilot-to-pilot spread of each other, so the exact number doesn't matter much.
  The weight was picked on validation fields, so confirm it on the test fields.
- Round 2 had 7 runs abandoned with ESC (all right after a hit while the human flew); those
  ticks are not in the 3,643.
- Weighting also partly answers the "is it just more data?" caveat below: the same extra
  ticks help much more when they count more, so it's the corrections that matter, not just the
  amount. An equal-ticks comparison against ordinary demos is still the cleanest test.

## What would count as "it worked"

- Hits per run and wall crashes go down round over round, and score goes up by clearly more
  than the pilot-to-pilot spread (~150 points).
- Honest caveat: any extra human data could help. A fair test would compare against the
  same number of ordinary demo ticks; with ~15 minutes of corrections we can at least report
  how many ticks each round added (the table does).
- Worst case, the corrections are still useful recovery data for plain behavior cloning.

## If you had to rebuild it

1. Copy `play.py`'s game loop. Each tick: if a key is held, use the keys and save them;
   otherwise ask the pilot for an action and save no keys.
2. Mark the run (`notes = "dagger"`).
3. In the loader, from those runs keep only ticks that have saved keys.
4. Retrain on old demos + kept ticks; fly it on held-out fields; repeat.

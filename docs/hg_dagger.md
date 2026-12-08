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
- Try `--speed 0.5` if normal speed is too fast to react.

```powershell
python train_dagger.py --round 1
```

Retrains with your corrections (~1 minute) and prints the table. Then fly
`models/dagger_round1.pkl` the same way, `--round 2`, and so on (3 rounds is plenty).

## Round 0 (before any corrections)

| Round | Corrections | Score | Reach top | Wall | Hits/run | Hit-free |
|---|---|---|---|---|---|---|
| 0 | 0 ticks | −695 (pilots −635 / −780 / −670) | 83% | 16% | 2.74 | 5.7% |

For reference: straight-up autopilot (ignores asteroids) +90, humans about +250 on this score.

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

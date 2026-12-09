"""
All tunable game settings live here.

Units: the field is measured in "world units" (wu). Default field is 1.6 wide x 3.0 tall,
(0, 0) is the bottom-left corner, +y is up. Time is in seconds. Angles are in degrees
in this file (0 deg = pointing right, 90 deg = pointing up, counter-clockwise positive).

Change a value here and restart the game; nothing else needs to be edited.
"""

# ----------------------------------------------------------------------------
# Timing
# ----------------------------------------------------------------------------
TICK_HZ = 20                 # game logic / decision / recording rate (ticks per second)
RENDER_FPS = 60              # screen refresh rate; positions are interpolated between ticks
MAX_EPISODE_TIME = 60.0      # seconds before the run ends as a timeout (loss)

# ----------------------------------------------------------------------------
# Field
# ----------------------------------------------------------------------------
FIELD_WIDTH = 1.6
FIELD_HEIGHT = 3.0
START_POS = (0.8, 0.15)      # ship always starts here (x, y)
START_HEADING_RANDOM = True  # random 0-360 deg start heading
START_HEADING_DEG = 90.0     # used when START_HEADING_RANDOM is False

# Goal at the top edge.
#   None            -> the whole top edge is the goal
#   (center_x, w)   -> only a gate of width w centered at center_x is the goal;
#                      touching the top edge outside the gate counts as out of bounds
GOAL_GATE = None
# GOAL_GATE = (0.8, 0.5)     # example: centered gate, 0.5 wu wide
# GOAL_GATE = (1.15, 0.4)    # example: offset gate

# Visible area outside the walls on every side, as a fraction of FIELD_WIDTH.
# Asteroids spawn beyond this margin, so you can see them coming before they enter.
VIEW_MARGIN_FRAC = 0.20

# Edges that end the run as "out of bounds" when touched
BOTTOM_IS_WALL = True        # left and right are always walls

# ----------------------------------------------------------------------------
# Ship
# ----------------------------------------------------------------------------
SHIP_RADIUS = 0.030          # collision radius (wu)
THRUST_ACCEL = 0.35          # wu/s^2 while thrust is held
SPEED_CAP_ENABLED = True     # toggle in-game with M (between runs)
MAX_SPEED = 0.42             # wu/s; ~7.3 s straight shot bottom->top at full speed
LINEAR_DRAG = 0.0            # per-second velocity damping (0 = none, 0.3 = noticeable)

# Rotation mode:
#   "step"       - each tap rotates a fixed angle using a two-burst impulse (start spin,
#                  stop spin), so there is no leftover rotational momentum. Holding the
#                  key repeats steps.
#   "continuous" - rotates at a constant rate while held, stops instantly on release
#   "momentum"   - angular acceleration while held, keeps spinning after release
#                  (needs counter-thrust to stop; hard!)
ROTATION_MODE = "step"
ROTATE_STEP_DEG = 22.5       # step mode: degrees per tap (22.5 -> 16 headings)
ROTATE_STEP_TICKS = 2        # step mode: ticks a step takes to complete (the two bursts)
ROTATE_REPEAT_TICKS = 2      # step mode: when held, a new step every N ticks
ROTATE_RATE_DEG = 180.0      # continuous mode: deg/s
ROTATE_ACCEL_DEG = 360.0     # momentum mode: deg/s^2
ROTATE_MAX_RATE_DEG = 360.0  # momentum mode: spin-rate cap

# ----------------------------------------------------------------------------
# Fuel (measured in "seconds of main-thruster burn")
# ----------------------------------------------------------------------------
FUEL_PER_THRUST_SECOND = 1.0
FUEL_PER_ROTATE_STEP = 0.05  # step mode: cost of the two-burst impulse
FUEL_PER_ROTATE_SECOND = 0.25  # continuous / momentum modes: cost while a rotate key is held

# ----------------------------------------------------------------------------
# Hits and scoring
# ----------------------------------------------------------------------------
INVULN_TIME = 1.0            # seconds of invulnerability after an asteroid hit
# An asteroid that hits the ship becomes "spent": harmless and drawn dim, but it keeps
# moving and bouncing so the field plays out the same for everyone on a seed.

# Ranking: successful runs always beat failed runs. Among successes, fewer hits is always
# better (hit "tiers"). Within a tier, lower score is better:
#   score = W_TIME * time / REF_TIME + W_FUEL * fuel / REF_FUEL
# REF_* are "typical" values so the two terms are about the same size; tune later.
# Note: with the speed cap on, a fuel-efficient run is "burn to cruise speed, then coast",
# so typical fuel is ~1-3 while typical time is ~8-12 s.
W_TIME = 0.5
W_FUEL = 0.5
REF_TIME = 10.0
REF_FUEL = 2.0

# ----------------------------------------------------------------------------
# Asteroids / difficulty
# ----------------------------------------------------------------------------
# Each asteroid moves with constant acceleration: p(t) = p0 + v0*t + 0.5*a*t^2.
# They spawn from the left/right edges (crossing traffic) and some from the top.
# The field depends only on the seed - never on what the player does - so the same
# seed always produces the same asteroids.
DIFFICULTIES = {
    "easy": dict(
        n_start=26, spawn_per_sec=2.1,
        speed_min=0.08, speed_max=0.20, accel_max=0.02,
        radius_min=0.025, radius_max=0.050, top_spawn_frac=0.15,
    ),
    "medium": dict(
        n_start=42, spawn_per_sec=3.6,
        speed_min=0.10, speed_max=0.28, accel_max=0.03,
        radius_min=0.022, radius_max=0.055, top_spawn_frac=0.2,
    ),
    "hard": dict(
        n_start=62, spawn_per_sec=5.9,
        speed_min=0.12, speed_max=0.36, accel_max=0.04,
        radius_min=0.020, radius_max=0.060, top_spawn_frac=0.25,
    ),
}
DEFAULT_DIFFICULTY = "medium"
# n_start is how many asteroids start INSIDE the walls; the visible margin outside the
# walls is filled at the same density so nothing pops in next to you.
START_SAFE_RADIUS = 0.35     # no asteroid starts within this distance of START_POS
VERTICAL_SPEED_FRAC = 0.35   # side spawns: max vertical speed as a fraction of horizontal
ASTEROID_DESPAWN_MARGIN = 0.15  # removed once this far beyond the visible margin
ASTEROID_COLLISIONS = True   # asteroids bounce off each other
ASTEROID_RESTITUTION = 1.0   # 1.0 = perfectly elastic bounce, 0.5 = loses energy

# ----------------------------------------------------------------------------
# Held-out seeds (never used for human or bot demos; see game/seeds.py)
# ----------------------------------------------------------------------------
# Every seed >= RESERVED_SEED_START is off limits for recording, so no pilot is ever
# evaluated on a field it learned from. Demos use seeds 0 .. RESERVED_SEED_START - 1.
RESERVED_SEED_START = 900_000
# Tuning (choosing k, training length, network size, ...) uses VALIDATION_SEEDS only.
VALIDATION_SEEDS = list(range(950_000, 950_100))
# The final comparison for the paper uses TEST_SEEDS, once, at the end.
# 100 seeds -> about +/- 10 percentage points on a success rate (95% confidence).
TEST_SEEDS = list(range(900_000, 900_100))

# ----------------------------------------------------------------------------
# Observation (what the learning pilot sees; see game/observation.py)
# ----------------------------------------------------------------------------
# These are NOT game settings and are not saved with recorded runs, so old demos can be
# re-processed with different values.
OBS_MAX_ASTEROIDS = 20       # K: asteroid slots, nearest first; extra asteroids are dropped.
                             # 20 covers ~0.85 wu around the ship on medium (~9 rocks/wu^2)
OBS_HORIZON = 2.5            # seconds of look-ahead for time of closest approach / miss distance

# ----------------------------------------------------------------------------
# Focus model (game/focus.py, train_focus.py)
# ----------------------------------------------------------------------------
FOCUS_C = 1.0                # logistic regression strength; smaller = simpler, less overfitting
FOCUS_FOLDS = 5              # held-out check: runs split into this many groups

# ----------------------------------------------------------------------------
# F7 sweep (run_f7.py): pilots that see only k asteroids picked by a rule
# ----------------------------------------------------------------------------
SCORE_HIT_PENALTY = -500     # run score: +1000 reach the top, -1000 wall, 0 timeout, this per hit
F7_KS = (1, 2, 3, 5, 10)     # asteroids kept visible
PILOT_KNN_NEIGHBORS = 10     # kind="knn" pilots vote among this many most similar demo moments
MAIN_K = 5                   # the main pruning level for comparisons and reports

# ----------------------------------------------------------------------------
# HG-DAgger (play_dagger.py, train_dagger.py): a pilot flies, a human takes over
# ----------------------------------------------------------------------------
DAGGER_SPEED = 1.0           # game speed while correcting (0.5 = half speed)
DAGGER_BASE_MAX_HITS = 1     # base demos for retraining: easy wins with at most this many hits
DAGGER_HIT_PENALTY = -500    # score per hit (+1000 reach the top, -1000 wall, 0 timeout)
DAGGER_CORRECTION_WEIGHT = 3.0  # each correction tick counts this many times when retraining
                                # (Dec 9, round 2: 3x/5x/10x all ~200 points better than 1x)
DAGGER_EVAL_PILOTS = 3      # pilots (training seeds) scored per round; seed 0 is the one you fly
F7_TRAIN_SEEDS = 3           # pilots per setting (pilots differ a lot by training seed)

# ----------------------------------------------------------------------------
# Display
# ----------------------------------------------------------------------------
PIXELS_PER_UNIT = 210        # window size = (FIELD + 2*margin) * this (lower it if the window is too tall)
HUD_WIDTH = 260              # px panel on the right
SHOW_ASTEROID_IDS = False
SHOW_VELOCITY_VECTOR = True
MARK_CLICK_PAD_PX = 6        # mark.py: a click this many pixels outside an asteroid still hits it
MARK_AUTO_ADVANCE_S = 1.0    # mark.py: after ENTER saves a frame, jump this many seconds ahead (0 = stay)

# ----------------------------------------------------------------------------
# Recording
# ----------------------------------------------------------------------------
import os as _os
DATA_DIR = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "data")
# Each player records into their own file, data/demos_<player>.sqlite (see game/recorder.py),
# so teammates never edit the same file. DB_PATH is the old shared file (early test runs).
DB_PATH = _os.path.join(DATA_DIR, "demos.sqlite")
RECORD_BY_DEFAULT = True
# Recorded asteroid positions/velocities are rounded to this many decimals and compressed.
# 3 -> at most 0.0005 wu error (0.1 pixel, 1/60 of the ship radius); ~0.20 MB per 10 s run,
# ~10x smaller than full precision. 2 would put errors at ~1 pixel; don't go below 3.
RECORD_DECIMALS = 3

# ----------------------------------------------------------------------------
# Recovery demos: random start states (python play.py --random-start)
# ----------------------------------------------------------------------------
# The ship starts near a random wall (left, right or bottom), drifting toward it, facing a
# random direction, so the whole recorded run is "getting out of trouble". These runs are
# tagged notes='random_start' so training can include, exclude or compare them.
# The asteroid field is unchanged (same seed = same asteroids); only the ship's start moves.
RANDOM_START_WALL_GAP = (0.05, 0.25)    # start this far (wu) from the chosen wall
RANDOM_START_TOWARD_WALL = (0.08, 0.25) # speed toward that wall (wu/s)
RANDOM_START_SIDEWAYS = 0.15            # plus up to this much speed along the wall (wu/s)
RANDOM_START_INVULN = 1.5               # seconds of invulnerability at the start (fair start)
RANDOM_START_CLEARANCE = 0.12           # no live asteroid this close (wu, edge to edge)

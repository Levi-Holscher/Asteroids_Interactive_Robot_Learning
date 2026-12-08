"""
Random start states for recovery demos (see config.RANDOM_START_*).

    game = AsteroidGame(seed, "easy")
    apply_random_start(game)          # ship now near a wall, drifting toward it

The start is chosen from the seed, so the same seed always gives the same random start.
Only the ship moves; the asteroid field is untouched.
"""

import math
import random

import config

RANDOM_START_NOTE = "random_start"


def apply_random_start(game, rng=None):
    """Move the ship to a random spot near the left, right or bottom wall, moving toward it,
    with a random heading. Returns a short description (e.g. 'left wall')."""
    rng = rng or random.Random(f"random-start-{game.seed}")
    s = game.s
    W, H, r = s["FIELD_WIDTH"], s["FIELD_HEIGHT"], s["SHIP_RADIUS"]
    wall = rng.choice(["left", "right", "bottom"])     # each wall 1/3 of the time
    for _ in range(200):                               # retry the spot, not the wall
        gap = rng.uniform(*config.RANDOM_START_WALL_GAP)
        toward = rng.uniform(*config.RANDOM_START_TOWARD_WALL)
        side = rng.uniform(-1, 1) * config.RANDOM_START_SIDEWAYS
        if wall == "left":
            x, y, vx, vy = r + gap, rng.uniform(0.3, 0.75 * H), -toward, side
        elif wall == "right":
            x, y, vx, vy = W - r - gap, rng.uniform(0.3, 0.75 * H), toward, side
        else:
            x, y, vx, vy = rng.uniform(0.25, W - 0.25), r + gap, side, -toward
        clear = all(math.hypot(a.x - x, a.y - y) - a.r - r > config.RANDOM_START_CLEARANCE
                    for a in game.field.active() if not a.spent)
        if clear:
            break
    speed = math.hypot(vx, vy)
    if s["SPEED_CAP_ENABLED"] and speed > s["MAX_SPEED"]:
        vx, vy = vx * s["MAX_SPEED"] / speed, vy * s["MAX_SPEED"] / speed
    sh = game.ship
    sh.x, sh.y, sh.vx, sh.vy = x, y, vx, vy
    sh.heading = rng.uniform(0, 2 * math.pi)
    game.invuln_until = config.RANDOM_START_INVULN
    return f"{wall} wall"

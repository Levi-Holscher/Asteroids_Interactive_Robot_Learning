"""
Render the paper's game figure from a real human demo frame (no window opens).

    python make_paper_figures.py                       # -> ../Interactive-Robot-Learning-Final-Paper/figures
    python make_paper_figures.py --episode 12 --y 1.0  # another run / ship height
    python make_paper_figures.py --out some/folder

Writes two PNGs:
    game_full.png      the whole field at one moment: ship, its trail, asteroids, walls, goal;
                       a dashed orange box marks the area shown in the second picture
    game_pruned.png    close-up of that box (same dashed orange border): the 5 asteroids the focus model keeps are drawn
                       solid and ringed in green; asteroids the pilot does NOT see are faint
                       outlines
Default frame: Muktaka's easy run 4, tick 207 (t = 10.4 s), picked because the ship is
mid-field with a cluster of asteroids ahead. --tick -1 picks the first tick where the ship
is at least --y world units up instead.
"""

import argparse
import os
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")      # draw off-screen
import pygame

import config
from game.focus import FocusModel, rank_slots
from game.observation import build_observation, state_from_step
from game.recorder import demo_db_path, load_episode
from game.render import GOOD, Renderer

HIDDEN = (70, 74, 95)                    # outline colour of asteroids the pilot does not see
CROP_BELOW, CROP_ABOVE = 0.55, 1.45      # close-up: world units below / above the ship
CROP_HALF_W = 0.5                        # close-up: at least this far left / right of the ship,
CROP_PAD = 0.08                          # ... widened so every kept asteroid fits, plus this
CLOSE_SCALE = 2                          # close-up saved at 2x pixels so it prints sharper
SHADE = 60                               # darkening outside the box (0-255)
BOX = (255, 140, 0)                      # orange dashed outline on the box and the close-up
DASH, GAP, LINE = 10, 6, 3               # dash length, gap, line width in pixels


def dashed_rect(surf, color, rect, dash=DASH, gap=GAP, width=LINE):
    """Draw a dashed rectangle just inside rect (pygame has no dashed lines)."""
    rect = rect.inflate(-2 * width, -2 * width)        # keep the whole line inside rect
    corners = [rect.topleft, rect.topright, rect.bottomright, rect.bottomleft]
    for (x0, y0), (x1, y1) in zip(corners, corners[1:] + corners[:1]):
        length = max(abs(x1 - x0), abs(y1 - y0))
        for d in range(0, length, dash + gap):
            e = min(d + dash, length)
            a = (x0 + (x1 - x0) * d / length, y0 + (y1 - y0) * d / length)
            b = (x0 + (x1 - x0) * e / length, y0 + (y1 - y0) * e / length)
            pygame.draw.line(surf, color, a, b, width)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Render the paper's game figure")
    ap.add_argument("--player", default="muktaka")
    ap.add_argument("--episode", type=int, default=4)
    ap.add_argument("--y", type=float, default=1.1, help="ship height of the chosen frame")
    ap.add_argument("--tick", type=int, default=207, help="use exactly this tick instead of --y")
    ap.add_argument("--k", type=int, default=config.MAIN_K)
    ap.add_argument("--focus-model", default="models/focus.pkl")
    ap.add_argument("--out", default=os.path.join("..", "Interactive-Robot-Learning-Final-Paper",
                                                  "figures"))
    args = ap.parse_args(argv)

    ep, steps = load_episode(demo_db_path(args.player), args.episode)
    settings = ep["settings"]
    i = args.tick if args.tick >= 0 else next(
        (j for j, s in enumerate(steps) if s["ship_y"] >= args.y), len(steps) // 2)
    state = state_from_step(steps[i])
    trail = [(s["ship_x"], s["ship_y"]) for s in steps[: i + 1]]

    obs = build_observation(state, settings)
    picked = rank_slots(obs, "focus", FocusModel.load(args.focus_model))[: args.k]
    keep_ids = {int(obs.ids[j]) for j in picked}

    pygame.init()
    r = Renderer(settings, caption="paper figure")
    ship = state["ship"]
    thrust = bool(steps[i].get("action_thrust"))

    # (a) the whole field
    r.draw_field()
    r.draw_trail(trail)
    r.draw_asteroids(state["asteroids"])
    r.draw_walls()
    r.draw_ship(ship, thrusting=thrust)
    y0, y1 = ship["y"] - CROP_BELOW, ship["y"] + CROP_ABOVE
    kept = [a for a in state["asteroids"] if a["id"] in keep_ids]
    x0 = min([ship["x"] - CROP_HALF_W] + [a["x"] - a["r"] - CROP_PAD for a in kept])
    x1 = max([ship["x"] + CROP_HALF_W] + [a["x"] + a["r"] + CROP_PAD for a in kept])
    left, top = r.to_px(x0, y1)
    right, bottom = r.to_px(x1, y0)
    crop = pygame.Rect(left, top, right - left, bottom - top).clip(r.view_rect)
    shade = pygame.Surface(r.view_rect.size, pygame.SRCALPHA)    # darken outside the box
    shade.fill((0, 0, 0, SHADE))
    shade.fill((0, 0, 0, 0), crop.move(-r.view_rect.x, -r.view_rect.y))
    r.screen.blit(shade, r.view_rect.topleft)
    dashed_rect(r.screen, BOX, crop)
    os.makedirs(args.out, exist_ok=True)
    pygame.image.save(r.screen.subsurface(r.view_rect), os.path.join(args.out, "game_full.png"))

    # (b) close-up: what the pruned pilot sees
    shown = [a for a in state["asteroids"] if not a.get("spent")]
    r.draw_field()
    r.draw_trail(trail)
    r.screen.set_clip(r.view_rect)
    for a in shown:                                  # hidden from the pilot: faint outline only
        if a["id"] not in keep_ids:
            pygame.draw.circle(r.screen, HIDDEN, r.to_px(a["x"], a["y"]),
                               max(2, int(a["r"] * r.ppu)), 1)
    r.screen.set_clip(None)
    r.draw_asteroids([a for a in shown if a["id"] in keep_ids])
    r.draw_walls()
    r.draw_rings(shown, keep_ids, GOOD, width=3)
    r.draw_ship(ship, thrusting=thrust)
    close = r.screen.subsurface(crop)
    close = pygame.transform.smoothscale(close, (crop.w * CLOSE_SCALE, crop.h * CLOSE_SCALE))
    zoom = CLOSE_SCALE        # dashes scaled like the picture, so they look zoomed in too
    dashed_rect(close, BOX, close.get_rect(), DASH * zoom, GAP * zoom, round(LINE * zoom))
    pygame.image.save(close, os.path.join(args.out, "game_pruned.png"))

    n_live = sum(not a.get("spent") for a in state["asteroids"])
    print(f"{args.player} episode {args.episode}, tick {i} (t = {state['t']:.1f} s, ship y = "
          f"{ship['y']:.2f}): {n_live} live asteroids, focus keeps ids {sorted(keep_ids)}")
    print(f"saved game_full.png and game_pruned.png in {args.out}")
    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())

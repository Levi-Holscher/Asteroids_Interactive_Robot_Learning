"""
Watch pilots fly: records runs so you can replay them, and (optionally) renders videos.

    python viz_runs.py --pilot models/bc_easy.pkl --seeds 950000 950001 950002
        -> runs the autopilot and the pilot on each seed (same seed = same asteroids),
           records them to data/viz_runs.sqlite. Watch with:
           python replay.py --db data/viz_runs.sqlite --list
           python replay.py --db data/viz_runs.sqlite --episode 1

    python viz_runs.py ... --video out/        (needs ffmpeg) also writes one MP4 per seed,
                                               autopilot on the left, pilot on the right

The rings show which asteroids the pilot could see (its K observation slots, or the
pruned set with --prune/--k).
"""

import argparse
import os
import shutil
import subprocess
import tempfile

import numpy as np

import config
from evaluate import AutopilotBaseline, prune
from game.observation import build_observation
from game.recorder import Recorder
from game.sim import GAME_VERSION, AsteroidGame


def fly(policy, name, seed, difficulty, recorder=None, rule="all", k=None, focus_model=None):
    """Fly one run; returns a list of (state, action, visible_ids) per tick."""
    rng = np.random.default_rng(0)
    game = AsteroidGame(seed=seed, difficulty=difficulty)
    if hasattr(policy, "reset"):
        policy.reset()
    if recorder:
        recorder.start_episode(game, name, GAME_VERSION, notes=f"viz_runs {name}")
    frames = []
    while not game.done:
        state = game.get_state()
        obs = prune(build_observation(state, game.s), rule, k, rng, focus_model)
        if hasattr(policy, "act_game"):
            action = policy.act_game(game)
        else:
            action = policy.act(obs)
        visible = [int(i) for i, m in zip(obs.ids, obs.mask) if m]
        frames.append((state, action, visible))
        if recorder:
            recorder.log_step(state, action)
        game.step(action)
    frames.append((game.get_state(), None, []))
    if recorder:
        recorder.log_step(game.get_state(), None)
        recorder.end_episode(game)
    return frames, game


def render_video(frames, game, title, settings, out_png_dir):
    """Write one PNG per tick using the game's own renderer (headless)."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import pygame
    from game.render import BAD, GOOD, TEXT, Renderer
    pygame.init()
    r = Renderer(settings, caption=title)
    trail = []
    for i, (state, action, visible) in enumerate(frames):
        trail.append((state["ship"]["x"], state["ship"]["y"]))
        r.draw_field()
        r.draw_trail(trail)
        r.draw_asteroids(state["asteroids"])
        r.draw_rings(state["asteroids"], visible, (90, 200, 255), 2)
        r.draw_walls()
        r.draw_ship(state["ship"], thrusting=bool(action and action.thrust),
                    invulnerable=state["invulnerable"], t=state["t"])
        last = i == len(frames) - 1
        result = [(f"Result: {game.outcome}", GOOD if game.outcome == "win" else BAD)] if last else []
        r.hud([(title, TEXT), (f"seed {game.seed}", TEXT), None,
               (f"time {state['t']:5.1f} s", TEXT), (f"hits {state['hits']}", TEXT),
               (f"sees {len(visible)} asteroids (rings)", TEXT), None] + result)
        pygame.image.save(r.screen, os.path.join(out_png_dir, f"{i:05d}.png"))
    pygame.quit()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=config.VALIDATION_SEEDS[:3])
    ap.add_argument("--difficulty", default="easy")
    ap.add_argument("--prune", default="all")
    ap.add_argument("--k", type=int)
    ap.add_argument("--db", default=os.path.join(config.DATA_DIR, "viz_runs.sqlite"))
    ap.add_argument("--video", help="folder for MP4s (needs ffmpeg on PATH)")
    args = ap.parse_args(argv)

    from game.pilot import BCPilot
    pilot = BCPilot.load(args.pilot)
    rec = Recorder(args.db, held_out_seeds=False)      # evaluation seeds are fine here
    for seed in args.seeds:
        runs = [fly(AutopilotBaseline(), "autopilot", seed, args.difficulty, rec),
                fly(pilot, "pilot", seed, args.difficulty, rec, args.prune, args.k)]
        print(f"seed {seed}: autopilot {runs[0][1].outcome} ({runs[0][1].hits} hits), "
              f"pilot {runs[1][1].outcome} ({runs[1][1].hits} hits)")
        if args.video:
            os.makedirs(args.video, exist_ok=True)
            tmp = tempfile.mkdtemp()
            parts = []
            for (frames, game), title in zip(runs, ["AUTOPILOT", "BC PILOT"]):
                d = os.path.join(tmp, title)
                os.makedirs(d)
                render_video(frames, game, title, game.s, d)
                parts.append(d)
            out = os.path.join(args.video, f"seed_{seed}.mp4")
            fps = config.TICK_HZ
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error",
                 "-framerate", str(fps), "-i", os.path.join(parts[0], "%05d.png"),
                 "-framerate", str(fps), "-i", os.path.join(parts[1], "%05d.png"),
                 "-filter_complex",
                 "[0:v]tpad=stop_mode=clone:stop_duration=40[a];"
                 "[1:v]tpad=stop_mode=clone:stop_duration=40[b];"
                 "[a][b]hstack=inputs=2:shortest=1,scale=trunc(iw/2)*2:trunc(ih/2)*2",
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                 "-pix_fmt", "yuv420p", out], check=True)
            shutil.rmtree(tmp)
            print("  wrote", out)
    rec.close()
    print("recorded to", args.db)


if __name__ == "__main__":
    main()

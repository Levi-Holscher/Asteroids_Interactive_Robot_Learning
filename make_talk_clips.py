"""
Film the short clips for the final talk (no window opens; needs ffmpeg on PATH).

    python make_talk_clips.py                  # -> ../Interactive-Robot-Learning-Final-Paper/slides/media
    python make_talk_clips.py --only pilots    # just one clip (human / marking / pilots)

Writes, each with a matching .png poster frame:
    human_demo.mp4     a human demonstration (Muktaka's easy run 4, the run in the paper figure)
    marking_tool.mp4   the freeze-frame marking tool on that run: play, pause, click the
                       asteroids that matter, ENTER saves. Uses Levi's real marks for those
                       frames, saved to a throwaway file (data/ is not touched)
    pilots.mp4         the same field flown by two pilots side by side: behavior cloning that
                       sees all 20 asteroids vs HG-DAgger that sees the focus model's top 5
                       (rings = what each pilot sees). Validation field, training seed 0;
                       --field picks it, otherwise the first of the first 40 validation fields
                       where the HG-DAgger pilot wins with at most 2 hits and the behavior-cloning
                       pilot crashes or takes 3+ hits. One example, not an average.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")      # draw off-screen
import pygame

import config
from game.marks import MarkStore, load_marks
from game.recorder import demo_db_path, load_episode
from game.render import BAD, DIM, GOOD, TEXT, Renderer

FPS = 20                      # one video frame per game tick = real time
PLAYER, EPISODE = "muktaka", 4
MARK_FRAMES = (213, 230)      # ticks of that run Levi marked (1 and 2 relevant asteroids)
MARK_FROM = 175               # the marking clip starts playing here
HOLD = {"pause": 15, "glide": 14, "after_click": 10, "after_save": 30, "end": 40}


def encode(png_dir, out, fps=FPS):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                    "-i", os.path.join(png_dir, "%05d.png"),
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], check=True)


class Frames:
    """Numbered PNGs in a temp folder; poster() keeps one as the clip's still image."""

    def __init__(self):
        self.dir, self.n, self.poster_surf = tempfile.mkdtemp(), 0, None

    def add(self, surf, repeat=1, poster=False):
        for _ in range(repeat):
            pygame.image.save(surf, os.path.join(self.dir, f"{self.n:05d}.png"))
            self.n += 1
        if poster:
            self.poster_surf = surf.copy()

    def finish(self, out_mp4):
        encode(self.dir, out_mp4)
        if self.poster_surf is not None:
            pygame.image.save(self.poster_surf, out_mp4[:-4] + ".png")
        shutil.rmtree(self.dir)
        print("wrote", out_mp4)


# ------------------------------------------------------------------ human demo

def human_clip(out_dir):
    from replay import to_state
    ep, steps = load_episode(demo_db_path(PLAYER), EPISODE)
    r = Renderer(ep["settings"], caption="human demo")
    f, trail = Frames(), []
    for i, step in enumerate(steps):
        st = to_state(step)
        trail.append((st["ship"]["x"], st["ship"]["y"]))
        r.draw_field()
        r.draw_trail(trail)
        r.draw_asteroids(st["asteroids"])
        r.draw_walls()
        r.draw_ship(st["ship"], thrusting=bool(step["action_thrust"]),
                    invulnerable=st["invulnerable"], t=st["t"])
        last = i == len(steps) - 1
        r.hud([("HUMAN DEMONSTRATION", TEXT), (f"{ep['difficulty']} field", DIM), None,
               (f"time {st['t']:5.1f} s", TEXT), (f"hits {st['hits']}", TEXT), None,
               ("arrows rotate, SPACE thrust", DIM)]
              + ([None, (f"Result: {ep['outcome']}", GOOD if ep["outcome"] == "win" else BAD)]
                 if last else []))
        f.add(r.screen, repeat=HOLD["end"] if last else 1, poster=i == 207)
    f.finish(os.path.join(out_dir, "human_demo.mp4"))


# ------------------------------------------------------------------ marking tool

def draw_cursor(surf, pos):
    x, y = pos
    pts = [(x, y), (x, y + 22), (x + 6, y + 17), (x + 10, y + 26), (x + 14, y + 24),
           (x + 10, y + 15), (x + 17, y + 15)]
    pygame.draw.polygon(surf, (255, 255, 255), pts)
    pygame.draw.polygon(surf, (0, 0, 0), pts, 2)


def marking_clip(out_dir):
    from mark import MarkSession, draw_screen
    from replay import to_state
    db = demo_db_path(PLAYER)
    ep, steps = load_episode(db, EPISODE)
    demo_file = os.path.basename(db)
    real = {}                                     # tick -> asteroid ids Levi marked relevant
    for m in load_marks(os.path.join(config.DATA_DIR, "marks_levi.sqlite")):
        if (m["demo_file"], m["episode_id"]) == (demo_file, EPISODE) and m["relevant"]:
            real.setdefault(m["tick"], []).append(m["asteroid_id"])

    tmp = tempfile.mkdtemp()
    store = MarkStore(os.path.join(tmp, "marks_clip.sqlite"))
    session = MarkSession(store, demo_file, ep, steps, "levi", advance_ticks=0)
    states = [to_state(s) for s in steps]
    r = Renderer(ep["settings"], caption="marking tool")
    f = Frames()
    cursor = list(r.view_rect.center)

    def show(paused, repeat=1, poster=False, mouse=True):
        draw_screen(r, session, states, 1.0, paused)
        if mouse:
            draw_cursor(r.screen, cursor)
        f.add(r.screen, repeat, poster)

    session.go_to(MARK_FROM)
    for n, tick in enumerate(MARK_FRAMES):
        target = next(j for j, s in enumerate(steps) if s["tick"] == tick)
        while session.i < target:                         # play at real speed
            session.go_to(session.i + 1)
            show(paused=False)
        session.status = "Paused - click the asteroids that matter"
        show(paused=True, repeat=HOLD["pause"])
        for aid in sorted(real[tick]):
            a = next(a for a in states[session.i]["asteroids"] if a["id"] == aid)
            goal = r.to_px(a["x"], a["y"])
            start = tuple(cursor)
            for k in range(1, HOLD["glide"] + 1):          # glide the mouse to the rock
                t = k / HOLD["glide"]
                cursor[:] = [start[0] + (goal[0] - start[0]) * t,
                             start[1] + (goal[1] - start[1]) * t]
                show(paused=True)
            session.toggle(aid)
            show(paused=True, repeat=HOLD["after_click"])
        session.status = "ENTER - frame saved"
        session.save()
        last = n == len(MARK_FRAMES) - 1
        show(paused=True, repeat=HOLD["end"] if last else HOLD["after_save"], poster=last)
        session.status = ""
    store.close()
    shutil.rmtree(tmp, ignore_errors=True)
    f.finish(os.path.join(out_dir, "marking_tool.mp4"))


# ------------------------------------------------------------------ two pilots

def pilots_clip(out_dir, field=None, n_search=40):
    from final_test import train_pilot
    from game.focus import FocusModel
    from viz_runs import fly, render_video
    focus = FocusModel.load(os.path.join("models", "focus.pkl"))
    bc = train_pilot("sees_all", 0, None)
    dg = train_pilot("dagger_focus_5", 0, focus)
    seeds = [field] if field is not None else config.VALIDATION_SEEDS[:n_search]
    for seed in seeds:
        a = fly(bc, "bc", seed, "easy", rule="all")
        b = fly(dg, "dagger_focus", seed, "easy", rule="focus", k=config.MAIN_K, focus_model=focus)
        bc_bad = a[1].outcome != "win" or a[1].hits >= 3
        dg_good = b[1].outcome == "win" and b[1].hits <= 2
        print(f"field {seed}: behavior cloning {a[1].outcome} {a[1].hits} hits, "
              f"HG-DAgger+focus {b[1].outcome} {b[1].hits} hits")
        if field is not None or (bc_bad and dg_good):
            break
    parts = []
    for (frames, game), title in [(a, "BEHAVIOR CLONING"),
                                  (b, "HG-DAGGER + FOCUS")]:
        d = tempfile.mkdtemp()
        render_video(frames, game, title, game.s, d)
        parts.append(d)
    out = os.path.join(out_dir, "pilots.mp4")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-framerate", str(FPS), "-i", os.path.join(parts[0], "%05d.png"),
         "-framerate", str(FPS), "-i", os.path.join(parts[1], "%05d.png"),
         "-filter_complex",
         "[0:v]tpad=stop_mode=clone:stop_duration=60[a];"
         "[1:v]tpad=stop_mode=clone:stop_duration=60[b];"
         "[a][b]hstack=inputs=2:shortest=1,scale=trunc(iw/2)*2:trunc(ih/2)*2,"
         f"trim=duration={max(len(a[0]), len(b[0])) / FPS + 2}",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], check=True)
    poster = os.path.join(out_dir, "pilots.png")      # a mid-run frame of both, side by side
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "6", "-i", out,
                    "-frames:v", "1", poster], check=True)
    for d in parts:
        shutil.rmtree(d)
    print("wrote", out, f"(field {seed})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join("..", "Interactive-Robot-Learning-Final-Paper",
                                                  "slides", "media"))
    ap.add_argument("--only", choices=["human", "marking", "pilots"])
    ap.add_argument("--field", type=int, help="validation field for the pilots clip")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    pygame.init()
    if args.only in (None, "human"):
        human_clip(args.out)
    if args.only in (None, "marking"):
        marking_clip(args.out)
    if args.only in (None, "pilots"):
        pilots_clip(args.out, args.field)
    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())

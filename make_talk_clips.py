"""
Film the short clips for the final talk (no window opens; needs ffmpeg on PATH).

    python make_talk_clips.py                  # -> ../Interactive-Robot-Learning-Final-Paper/slides/media
    python make_talk_clips.py --only pilots    # just one clip (human / marking / pilots / compare / autopilot)

Writes, each with a matching .png poster frame:
    human_demo.mp4     a human demonstration: Muktaka's easy run 87, a win with no hits that
                       zigzags around asteroids (picked from his 41 hit-free wins for the most
                       side-to-side dodging, so it isn't just a sprint up the middle)
    marking_tool.mp4   the freeze-frame marking tool on that run: play, pause, click the
                       asteroids that matter, ENTER saves. Uses Levi's real marks for those
                       frames, saved to a throwaway file (data/ is not touched)
    pilots.mp4         the same field flown by two pilots side by side: behavior cloning that
                       sees all 20 asteroids vs HG-DAgger that sees the focus model's top 5
                       (rings = what each pilot sees). Validation field, training seed 0;
                       --field picks it, otherwise the first of the first 40 validation fields
                       where the HG-DAgger pilot wins with at most 2 hits and the behavior-cloning
                       pilot crashes or takes 3+ hits. One example, not an average.
    autopilot.mp4      the scripted autopilot (ignores asteroids, flies straight up) next to
                       behavior cloning and HG-DAgger that both see all 20, played at 1.5x, on a
                       validation field where the autopilot takes at most 1 hit and both learned
                       pilots take 2+. One example, not an average.
    cmp_*.mp4          three more side-by-side comparisons (see COMPARISONS), played at 1.5x:
                       behavior cloning vs HG-DAgger (both see the focus top 5), and focus top 5
                       vs all 20 for each learner. Fields were picked from the first 60
                       validation fields (training seed 0) to show each pair's typical
                       difference; one example each, not an average.

In the pilot clips, asteroids the pilot sees are solid with a green ring and the ones it
does not see are faint outlines (the paper figure's style). "All 20" = the 20 nearest.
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
PLAYER, EPISODE = "muktaka", 4                # the marking clip's run (the paper figure's run)
HUMAN_EPISODE = 87                            # the human demo clip's run (no hits, lots of dodging)
HIDDEN = (70, 78, 100)                        # outline of an asteroid the pilot does not see
RESULT = {"win": "Reached the goal", "out_of_bounds": "Hit a wall", "timeout": "Ran out of time"}
CMP_SPEED = 1.5                               # playback speed of the cmp_* clips
# name: (left pilot, right pilot, field). A pilot = (final_test condition, title, view label).
COMPARISONS = {
    # typical: BC with focus is slow and hesitant with more hits; HG-DAgger goes straight up
    "cmp_bc_vs_dagger": (("focus_5", "BEHAVIOR CLONING", "focus top 5"),
                         ("dagger_focus_5", "HG-DAGGER", "focus top 5"), 950045),
    # typical for BC: hiding asteroids costs about one hit and ~10 s
    "cmp_bc_all_vs_focus": (("sees_all", "BEHAVIOR CLONING", "all 20"),
                            ("focus_5", "BEHAVIOR CLONING", "focus top 5"), 950018),
    # HG-DAgger seeing all 20 is fast but sometimes flies into a wall; with focus it never did
    "cmp_dagger_all_vs_focus": (("dagger", "HG-DAGGER", "all 20"),
                                ("dagger_focus_5", "HG-DAGGER", "focus top 5"), 950031),
}
MARK_FRAMES = (213, 230)      # ticks of that run Levi marked (1 and 2 relevant asteroids)
MARK_FROM = 175               # the marking clip starts playing here
# Extra clicks shown in the clip only (marks_levi.sqlite is unchanged, so the focus model's
# training data stays as it was): asteroid 34 hits the ship 0.6 s after the first pause.
CLIP_EXTRA_MARKS = {213: [34]}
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
    ep, steps = load_episode(demo_db_path(PLAYER), HUMAN_EPISODE)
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
        f.add(r.screen, repeat=HOLD["end"] if last else 1, poster=i == len(steps) // 2)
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
    for tick, ids in CLIP_EXTRA_MARKS.items():
        real.setdefault(tick, []).extend(i for i in ids if i not in real.get(tick, []))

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


# ------------------------------------------------------------------ pilots side by side

def render_run(frames, game, title, view, out_dir, speed=1.0):
    """One PNG per tick. Seen asteroids solid + green ring, unseen ones a faint outline.
    view=None (the autopilot, which looks at nothing): every asteroid solid, no rings."""
    r = Renderer(game.s, caption=title)
    trail, seen = [], set()
    for i, (state, action, visible) in enumerate(frames):
        trail.append((state["ship"]["x"], state["ship"]["y"]))
        if view is None:
            seen = {a["id"] for a in state["asteroids"]}
        elif visible:                    # the final frame has no view: keep the last one
            seen = set(visible)
        r.draw_field()
        r.draw_trail(trail)
        r.screen.set_clip(r.view_rect)
        for a in state["asteroids"]:
            if a["id"] not in seen and not a.get("spent"):
                pygame.draw.circle(r.screen, HIDDEN, r.to_px(a["x"], a["y"]),
                                   max(2, int(a["r"] * r.ppu)), 1)
        r.screen.set_clip(None)
        r.draw_asteroids([a for a in state["asteroids"] if a["id"] in seen or a.get("spent")])
        if view is not None:
            r.draw_rings(state["asteroids"], seen, GOOD, width=3)
        r.draw_walls()
        r.draw_ship(state["ship"], thrusting=bool(action and action.thrust),
                    invulnerable=state["invulnerable"], t=state["t"])
        last = i == len(frames) - 1
        result = ([None, (RESULT.get(game.outcome, game.outcome),
                          GOOD if game.outcome == "win" else BAD)] if last else [])
        r.hud([(title, TEXT), (f"sees: {view}", GOOD) if view else ("ignores asteroids", DIM), None,
               (f"time {state['t']:5.1f} s", TEXT), (f"hits {state['hits']}", TEXT)]
              + ([None, (f"{speed:g}x speed", DIM)] if speed != 1 else []) + result)
        pygame.image.save(r.screen, os.path.join(out_dir, f"{i:05d}.png"))


def side_by_side(runs, out, speed=1.0, poster_at=6.0):
    """runs: [(frames, game, title, view), …] (2 or more) -> one hstacked mp4 (+ .png poster)."""
    parts = []
    for frames, game, title, view in runs:
        d = tempfile.mkdtemp()
        render_run(frames, game, title, view, d, speed)
        parts.append(d)
    fps = FPS * speed
    longest = max(len(r[0]) for r in runs) / fps
    inputs, pads = [], ""
    for i, d in enumerate(parts):
        inputs += ["-framerate", f"{fps:g}", "-i", os.path.join(d, "%05d.png")]
        pads += f"[{i}:v]tpad=stop_mode=clone:stop_duration=60[p{i}];"
    stack = "".join(f"[p{i}]" for i in range(len(parts)))
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", *inputs,
         "-filter_complex",
         pads + f"{stack}hstack=inputs={len(parts)}:shortest=1,scale=trunc(iw/2)*2:trunc(ih/2)*2,"
         f"trim=duration={longest + 2:.2f}",
         "-r", "30", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{poster_at:g}", "-i", out,
                    "-frames:v", "1", out[:-4] + ".png"], check=True)
    for d in parts:
        shutil.rmtree(d)
    print("wrote", out)


def fly_condition(pilot, condition, seed, focus):
    from final_test import CONDITIONS
    from viz_runs import fly
    rule, k, _ = CONDITIONS[condition]
    return fly(pilot, condition, seed, "easy", rule=rule, k=k,
               focus_model=focus if rule == "focus" else None)


def pilots_clip(out_dir, field=None, n_search=40):
    from final_test import train_pilot
    from game.focus import FocusModel
    focus = FocusModel.load(os.path.join("models", "focus.pkl"))
    bc = train_pilot("sees_all", 0, None)
    dg = train_pilot("dagger_focus_5", 0, focus)
    seeds = [field] if field is not None else config.VALIDATION_SEEDS[:n_search]
    for seed in seeds:
        a = fly_condition(bc, "sees_all", seed, focus)
        b = fly_condition(dg, "dagger_focus_5", seed, focus)
        bc_bad = a[1].outcome != "win" or a[1].hits >= 3
        dg_good = b[1].outcome == "win" and b[1].hits <= 2
        print(f"field {seed}: behavior cloning {a[1].outcome} {a[1].hits} hits, "
              f"HG-DAgger+focus {b[1].outcome} {b[1].hits} hits")
        if field is not None or (bc_bad and dg_good):
            break
    side_by_side([(*a, "BEHAVIOR CLONING", "all 20"), (*b, "HG-DAGGER", "focus top 5")],
                 os.path.join(out_dir, "pilots.mp4"))
    print(f"(field {seed})")


def compare_clips(out_dir, only=None):
    from final_test import train_pilot
    from game.focus import FocusModel
    focus = FocusModel.load(os.path.join("models", "focus.pkl"))
    pilots = {}
    for name, (left, right, seed) in COMPARISONS.items():
        if only and name != only:
            continue
        runs = []
        for cond, title, view in (left, right):
            if cond not in pilots:
                pilots[cond] = train_pilot(cond, 0, focus)
            frames, game = fly_condition(pilots[cond], cond, seed, focus)
            print(f"{name} field {seed}: {cond} {game.outcome}, {game.hits} hits, "
                  f"{game.t:.1f} s")
            runs.append((frames, game, title, view))
        side_by_side(runs, os.path.join(out_dir, name + ".mp4"), CMP_SPEED, poster_at=4)


def autopilot_clip(out_dir, field=None, n_search=60):
    """autopilot.mp4: the scripted autopilot next to the two learned pilots that see all 20,
    on one validation field where the autopilot takes at most 1 hit and both learned pilots
    take 2+ (prefers a field where all three reach the goal). One example, not an average."""
    from evaluate import AutopilotBaseline
    from final_test import train_pilot
    from viz_runs import fly
    bc = train_pilot("sees_all", 0, None)
    dg = train_pilot("dagger", 0, None)
    seeds = [field] if field is not None else config.VALIDATION_SEEDS[:n_search]
    fallback = None
    for seed in seeds:
        ap = fly(AutopilotBaseline(), "autopilot", seed, "easy")
        a = fly_condition(bc, "sees_all", seed, None)
        b = fly_condition(dg, "dagger", seed, None)
        games = (ap[1], a[1], b[1])
        print(f"field {seed}: " + ", ".join(f"{g.outcome} {g.hits} hits" for g in games))
        fits = ap[1].hits <= 1 and a[1].hits >= 2 and b[1].hits >= 2
        if field is not None or (fits and all(g.outcome == "win" for g in games)):
            break
        if fits and fallback is None:
            fallback = (seed, ap, a, b)
    else:
        seed, ap, a, b = fallback
    side_by_side([(*ap, "AUTOPILOT", None), (*a, "BEHAVIOR CLONING", "all 20"),
                  (*b, "HG-DAGGER", "all 20")],
                 os.path.join(out_dir, "autopilot.mp4"), CMP_SPEED, poster_at=4)
    print(f"(field {seed})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join("..", "Interactive-Robot-Learning-Final-Paper",
                                                  "slides", "media"))
    ap.add_argument("--only", choices=["human", "marking", "pilots", "compare", "autopilot"])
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
    if args.only in (None, "compare"):
        compare_clips(args.out)
    if args.only in (None, "autopilot"):
        autopilot_clip(args.out, args.field)
    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())

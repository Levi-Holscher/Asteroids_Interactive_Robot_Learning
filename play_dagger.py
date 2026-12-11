"""
Human-gated DAgger ("HG-DAgger"): a trained pilot flies, and you take over when it messes up.

    python play_dagger.py --player levi --pilot models/dagger_round0.pkl
    python play_dagger.py --player levi --pilot models/dagger_round0.pkl --speed 0.5

How it works
------------
- The pilot flies by itself. Hold any control key (LEFT / RIGHT / SPACE) and YOU fly;
  let go and the pilot takes back over. The HUD shows who is in control.
- Every run is saved to your normal demo file (data/demos_<player>.sqlite) marked
  notes = "dagger". Each tick also stores the keys you held, or nothing when the pilot
  was flying, so the loader can tell your ticks from the pilot's.
- Only YOUR ticks become training data (game/demos.py, dagger="include"): "in this
  situation, the human did this". The pilot's own ticks are kept for replays only.
- Then: python train_dagger.py --round 1   (retrain on demos + your corrections, score it)

--speed slows the game down (0.5 = half speed) so you have time to react. It does not
change the physics: a tick is still 1/20 s of game time, it is just shown more slowly.

Keys are the same as play.py: P pause, ESC abandon run, R retry field, N new field.
"""

import argparse
import sys

import pygame

import config
from game.observation import build_observation
from game.recorder import demo_db_path
from game.render import BAD, GOOD
from game.sim import GAME_VERSION
from play import App

DAGGER_NOTE = "dagger"


def choose_control(keys_held, tapped):
    """Who flies this tick: 'human' if any control key is held or was just tapped,
    else 'pilot'. keys_held = (left, right, thrust) as 0/1."""
    return "human" if any(keys_held) or tapped else "pilot"


class DaggerApp(App):
    def __init__(self, args):
        from game.pilot import BCPilot
        self.pilot = BCPilot.load(args.pilot)
        self.speed = args.speed
        self.control = "pilot"
        self.human_ticks = 0
        args.random_start = False
        super().__init__(args)
        hud = self.renderer.hud                     # add a "who is flying" line on top
        self.renderer.hud = lambda lines: hud(self._control_lines() + lines)

    def _control_lines(self):
        if self.mode != "playing":
            return [("DAgger: pilot flies, hold a key to take over", GOOD), None]
        who = ("YOU are flying", BAD) if self.control == "human" else ("PILOT is flying", GOOD)
        return [who, (f"your ticks this run: {self.human_ticks}", GOOD), None]

    def start_run(self):
        self.pilot.reset()
        self.human_ticks = 0
        self.mode = "playing"
        self.acc = 0.0
        if self.recorder:
            self.recorder.start_episode(self.game, self.player, GAME_VERSION, notes=DAGGER_NOTE)

    def current_action(self):
        human_action, raw = super().current_action()
        held = (raw["left"], raw["right"], raw["thrust"])
        tapped = bool(self.taps) or self.thrust_tap
        self.control = choose_control(held, tapped)
        if self.control == "human":
            self.human_ticks += 1
            return human_action, raw              # raw keys saved -> "a human tick"
        obs = build_observation(self.game.get_state(), self.game.s)
        return self.pilot.act(obs), None          # no keys saved -> "a pilot tick"

    def run(self):
        dt = 1.0 / self.game.s["TICK_HZ"]
        running = True
        while running:
            frame = self.clock.tick(config.RENDER_FPS) / 1000.0
            running = self.handle_events()
            if not running:
                break
            if self.mode == "playing":
                self.acc += min(frame, 0.25) * self.speed
                while self.acc >= dt and self.mode == "playing":
                    self.acc -= dt
                    self.tick()
            alpha = self.acc / dt if self.mode == "playing" else 1.0
            self.draw(alpha)
        if self.mode in ("playing", "paused"):
            self.end_run("quit")
        if self.recorder:
            self.recorder.close()
        pygame.quit()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--player", required=True, help="your name (corrections go to your demo file)")
    ap.add_argument("--pilot", required=True, help="pilot to correct, e.g. models/dagger_round0.pkl")
    ap.add_argument("--speed", type=float, default=config.DAGGER_SPEED,
                    help="game speed (0.5 = half speed, easier to react)")
    ap.add_argument("--difficulty", choices=["easy", "medium", "hard"], default="easy")
    ap.add_argument("--seed", type=int, help="field seed")
    ap.add_argument("--db", help="database file (default: data/demos_<player>.sqlite)")
    args = ap.parse_args(argv)
    args.no_record = False
    args.db = args.db or demo_db_path(args.player)
    print(f"Pilot {args.pilot} flying; corrections recorded to {args.db}")
    DaggerApp(args).run()


if __name__ == "__main__":
    sys.exit(main())

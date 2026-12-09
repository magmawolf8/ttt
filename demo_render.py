"""Render the demo video from recordings made by demo_record.py.

Replays recorded simulator states (no physics, no policy) and renders each at video resolution:
one wide view, the three camera views the policy receives as insets, and the instruction as a
caption. The two edits are lists below: --edit demo (DEMO_SECTIONS) and --edit bloopers (BLOOPER_CLIPS,
the wide view alone with timed deadpan captions). Every recorded state is shown once at 40 frames
per second, which is 2x real time (control runs at 20 Hz); the speed is labelled on screen.

    python demo_render.py --recordings runs/demo_video/recordings --output runs/demo_video/demo.mp4
    python demo_render.py --recordings runs/demo_video/recordings --output runs/demo_video/bloopers.mp4 --edit bloopers
"""
import argparse
import json
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from board_env import CAMERAS, BoardEnv
from probes import PROBES
from rollout import begin

WIDTH, HEIGHT, FPS = 1280, 720, 40
INSET, INSET_SHOWN = 224, 168            # the policy's views are rendered at its 224 px, shown smaller
VIEW = {"lookat": (.45, 0., .11), "distance": 1.08, "azimuth": 135, "elevation": -30}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf"
INK, MUTED, GOOD, BAD, PANEL = (255, 255, 255), (176, 182, 190), (110, 215, 130), (240, 120, 110), (14, 16, 20)
TAG = "2× speed"
INSET_LABELS = ("external", "wrist", "pad")

# An edit is a list of (heading, recording name or names, note or None, options). Headings are numbered on screen.
DEMO_SECTIONS = [
    ("Pick up a card", "single_pick_card_40001", "With the suction pad"),
    ("Place the card", "single_place_card_40001", None),
    ("Pick up a pawn", "single_pick_piece_40002", "With the jaws"),
    ("Move a pawn to a named square", "single_move_piece_40000", None),
    ("Choosing a pawn with natural language", ("language_pick_piece_50001_blue", "language_pick_piece_50001_green",
                                               "language_pick_piece_50001_red"), None),
    ("Three instructions in a row", "triple_move_piece+place_card+move_piece_40004",
     "Without resetting the simulation"),
    ("Starting from a random tool pose", "random_start_place_card_40002", "The tool starts facing the wrong way for this task"),
    ("A pawn colour it was not trained on", "novel_color_move_piece_40000", None),
    ("An instruction worded differently", "paraphrase_move_piece_40002", "It was trained on “move the red pawn to the bottom right square”"),
    ("It still fails sometimes", "single_move_piece_40003", "Moving a pawn works in 92 of 100 new scenes",
     {"first": 8.5, "failure": "failed: dropped the pawn"}),
]



# The blooper reel: failures, most common first by the evaluator's failure label over the probe suite,
# told in short, plain captions over the full frame, the way someone narrating would say them.
# Each window (first and last recorded frame) and each caption's recorded frame was chosen from the
# pawns' tracked positions in the recording. The first caption is the instruction; the closing line
# replaces the last caption on the final freeze.
BLOOPER_CLIPS = [
    {"name": "pair_move_piece+move_piece_40002", "segment": 0, "window": (105, 345),
     "captions": [(140, "It drops the pawn"), (160, "So it pushes it along instead"),
                  (270, "Then picks it up again…"), (302, "…and puts it on the right square")],
     "closing": "Lying on its side."},
    {"name": "random_start_move_piece_40001", "window": (70, 262),
     "captions": [(98, "It reaches for the pawn…"), (125, "…and misses"), (150, "It carries on to the square anyway")],
     "closing": "Without the pawn."},
    {"name": "single_move_piece_40003", "window": (55, 175),
     "captions": [(88, "Got it"), (110, "Not for long"), (140, "The pawn rolls off the board")],
     "closing": "That's not the bottom left square."},
    {"name": "pair_move_piece+move_piece_40003", "segment": 1, "window": (200, 470),
     "captions": [(214, "It picks up the blue pawn instead…"), (250, "…and puts it on the top left square"),
                  (300, "Then it goes for the green one"), (420, "The square's already taken"),
                  (432, "It puts it down anyway")],
     "closing": "Well, the green pawn is on the top left square."},
    # Recorded separately (demo_record.py --set bloopers); "folder" is a sibling of --recordings.
    {"name": "grab_paraphrase_try3_pick_piece_60009", "folder": "recordings_bloopers", "window": (0, 400),
     "captions": [(30, "It was trained on “pick up the red pawn”"), (78, "It grabs the pawn…"),
                  (90, "…and lets go"), (108, "Tries again"), (145, "And again"), (175, "And again"),
                  (230, "It keeps this up for the full 20 seconds")],
     "closing": "To be fair, nobody said to pick it up."},
    # demo_record.py --set off_table. The pawn rolls off the table at frame 212 and across the floor
    # to 4.5 m from its square; the robot picks up the green pawn at frame 585.
    {"name": "off_table_pawn_outside_try5_move_piece_60016", "folder": "recordings_off_table",
     "shots": [(70, 196, None), (196, 300, {"follow": "blue", "distance": .5, "azimuth": 180, "elevation": -15}),
               (300, 350, None), (545, 600, None)],
     "captions": [(98, "Got it"), (114, "Oops"), (140, "It keeps rolling"), (206, "Right off the edge of the table"),
                  (232, "And across the floor"), (300, "Meanwhile, the robot is still looking for it"),
                  (545, "With a few seconds left, it picks up the green pawn instead")],
     "closing": "The blue pawn ended up four and a half metres away."},
]


def font(size, bold=False):
    return ImageFont.truetype(FONT.format("-Bold" if bold else ""), size)


def card(lines, seconds):
    """A full-screen text card: [(text, size, bold, colour), ...], centred."""
    image = Image.new("RGB", (WIDTH, HEIGHT), PANEL)
    draw = ImageDraw.Draw(image)
    heights = [size * 1.55 for _, size, _, _ in lines]
    y = (HEIGHT - sum(heights)) / 2
    for (text, size, bold, colour), height in zip(lines, heights):
        if "\t" in text:   # a table row: label right-aligned, value left-aligned, around one column
            label, value = text.split("\t")
            draw.text((WIDTH / 2 + 90, y + height / 2), label, font=font(size, bold), fill=MUTED, anchor="rm")
            draw.text((WIDTH / 2 + 130, y + height / 2), value, font=font(size, True), fill=colour, anchor="lm")
        else:
            draw.text((WIDTH / 2, y + height / 2), text, font=font(size, bold), fill=colour, anchor="mm")
        y += height
    yield from [np.asarray(image)] * round(seconds * FPS)


class Scene:
    """One recording, replayed state by state."""

    def __init__(self, recordings, entry, view=None):
        self.entry = entry
        self.states = np.load(recordings / f"{entry['name']}.npz")["states"]
        probe = PROBES[entry["probe"]]
        self.env = BoardEnv(0, **probe.env_kwargs)
        begin(self.env, entry["seed"], entry["tasks"][0], probe)   # same scene, colours and lighting
        self.model, self.data = self.env.sim.model._model, self.env.sim.data._data
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = WIDTH, HEIGHT
        self.wide = mujoco.Renderer(self.model, HEIGHT, WIDTH)
        self.small = mujoco.Renderer(self.model, INSET, INSET)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[0] = 0   # visual meshes only, as the policy's cameras show
        self.camera = mujoco.MjvCamera()
        self.aim(view)

    def aim(self, view=None):
        """Point the wide camera: VIEW with any keys of `view` replaced. With "follow": a pawn colour,
        the camera looks at that pawn in every frame."""
        view = {**VIEW, **(view or {})}
        self.follow = view.get("follow")
        self.camera.lookat[:] = view["lookat"]
        self.camera.distance, self.camera.azimuth, self.camera.elevation = view["distance"], view["azimuth"], view["elevation"]

    def image(self, index, insets=True):
        self.env.sim.set_state_from_flattened(self.states[index])
        self.env.sim.forward()
        if self.follow:
            self.camera.lookat[:] = self.data.xpos[self.env.pawn_ids[self.follow]]
        self.wide.update_scene(self.data, self.camera, self.options)
        frame = Image.fromarray(self.wide.render())
        if not insets:
            return frame
        x, y = WIDTH - INSET_SHOWN - 16, 16
        draw = ImageDraw.Draw(frame)
        for name, label in zip(CAMERAS, INSET_LABELS):
            self.small.update_scene(self.data, name, self.options)
            inset = Image.fromarray(self.small.render()).resize((INSET_SHOWN, INSET_SHOWN), Image.LANCZOS)
            draw.rectangle((x - 2, y - 2, x + INSET_SHOWN + 1, y + INSET_SHOWN + 1), fill=(60, 64, 72))
            frame.paste(inset, (x, y))
            draw.rectangle((x, y, x + draw.textlength(label, font=font(13)) + 12, y + 21), fill=PANEL)
            draw.text((x + 6, y + 3), label, font=font(13), fill=INK)
            y += INSET_SHOWN + 10
        return frame

    def close(self):
        self.wide.close()
        self.small.close()
        self.env.close()


def overlay(frame, heading, note, instruction, counter, status):
    """Heading top left, instruction bottom left, persistent tag bottom right."""
    frame = frame.convert("RGBA")
    layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    draw.rectangle((0, HEIGHT - 112, WIDTH, HEIGHT), fill=(*PANEL, 215))
    width = max(draw.textlength(heading, font=font(30, True)), draw.textlength(note or "", font=font(19)))
    draw.rounded_rectangle((16, 16, 36 + width + 22, 104 if note else 74), radius=8, fill=(*PANEL, 215))
    draw.text((36, 26), heading, font=font(30, True), fill=INK)
    if note:
        draw.text((36, 68), note, font=font(19), fill=MUTED)
    draw.text((36, HEIGHT - 98), "INSTRUCTION" + (f"  {counter}" if counter else ""), font=font(14, True), fill=MUTED)
    draw.text((36, HEIGHT - 74), f"“{instruction}”", font=font(32), fill=INK)
    if status:
        text, colour = status
        left = 36 + draw.textlength(f"“{instruction}”", font=font(32)) + 24
        draw.text((left, HEIGHT - 68), text, font=font(24, True), fill=colour)
    draw.text((WIDTH - 24, HEIGHT - 22), TAG, font=font(14), fill=MUTED, anchor="rs")
    return np.asarray(Image.alpha_composite(frame, layer).convert("RGB"))


def section(recordings, entries, number, heading, names, note, lead=.9, hold=.8, first=None, failure=None,
            segment=None, window=None):
    """Frames for one heading: for each recording and each instruction in it, hold the first
    frame so the instruction can be read, play the segment, and hold on the outcome.

    `names` is one recording or several shown one after another. `segment` shows only that
    instruction of a recording and `window` only those recorded frames (first, last) of it.
    `first` trims a failed segment to its first seconds (of real time) and `failure` replaces
    the evaluator's failure label.
    """
    names = (names,) if isinstance(names, str) else names
    heading = f"{number}  {heading}"
    total = 1 if segment is not None else sum(len(entries[name]["segments"]) for name in names)
    index = 0
    for name in names:
        scene = Scene(recordings, entries[name])
        try:
            for position, part in enumerate(scene.entry["segments"]):
                if segment is not None and position != segment:
                    continue
                index += 1
                counter = f"{index} of {total}" if total > 1 else ""
                start, end = window or (part["start"], part["end"])
                if first is not None and not part["success"]:
                    end = min(end, start + round(first * 20))
                opening = overlay(scene.image(start), heading, note, part["instruction"], counter, None)
                yield from [opening] * round(lead * FPS)
                for state in range(start, end):
                    yield overlay(scene.image(state), heading, note, part["instruction"], counter, None)
                status = ("✓ done", GOOD) if part["success"] else (
                    "✗ " + (failure or f"failed ({part['failure'].replace('_', ' ')})"), BAD)
                final = overlay(scene.image(end - 1), heading, note, part["instruction"], counter, status)
                yield from [final] * round((hold if part["success"] else 2 * hold) * FPS)
        finally:
            scene.close()


def subtitle(frame, text, slate):
    """The reel's look: the full frame, a plain white caption centred low, a small slate top left."""
    draw = ImageDraw.Draw(frame)
    draw.text((WIDTH / 2, HEIGHT - 64), text, font=font(34), fill=INK, anchor="mm", stroke_width=3, stroke_fill=(0, 0, 0))
    draw.text((28, 24), slate, font=font(15), fill=MUTED, stroke_width=2, stroke_fill=(0, 0, 0))
    draw.text((WIDTH - 24, HEIGHT - 22), TAG, font=font(14), fill=MUTED, anchor="rs", stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(frame)


def reel_clip(recordings, entries, number, name, captions, closing, window=None, shots=None, segment=0, lead=1.6,
              hold=2.6, gap=.35, view=None):
    """Frames for one blooper: the instruction over the opening frame, the recording played with each
    caption from its recorded frame on, then a freeze on the outcome under the closing line.

    `window` (first, last recorded frame) plays one stretch with `view` overriding parts of the wide
    camera (VIEW). `shots` instead cuts between stretches: [(first, last, view or None), ...]."""
    shots = shots or [(*window, view)]
    scene = Scene(recordings, entries[name])
    try:
        instruction = f"“{scene.entry['segments'][segment]['instruction']}”"
        slate = f"Test run {number}  ·  held-out scene {scene.entry['seed']}"
        yield from [np.zeros((HEIGHT, WIDTH, 3), np.uint8)] * round(gap * FPS)
        scene.aim(shots[0][2])
        yield from [subtitle(scene.image(shots[0][0], insets=False), instruction, slate)] * round(lead * FPS)
        for start, end, shot_view in shots:
            scene.aim(shot_view)
            for state in range(start, end):
                text = next((line for frame, line in reversed(captions) if frame <= state), instruction)
                yield subtitle(scene.image(state, insets=False), text, slate)
        yield from [subtitle(scene.image(shots[-1][1] - 1, insets=False), closing, slate)] * round(hold * FPS)
    finally:
        scene.close()


def write(frames, path):
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE)
    count = 0
    for frame in frames:
        encoder.stdin.write(np.ascontiguousarray(frame).tobytes())
        count += 1
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg failed")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--edit", choices=("demo", "bloopers"), default="demo")
    parser.add_argument("--only", type=int, nargs="*", help="render only these section numbers (for checking framing)")
    args = parser.parse_args()
    manifest = json.loads((args.recordings / "manifest.json").read_text())
    entries = {entry["name"]: entry for entry in manifest["episodes"]}

    edit = EDITS[args.edit]

    def frames():   # streamed to the encoder; a whole video does not fit in memory
        if not args.only:
            yield from card(edit["title"], edit["title_seconds"])
        for number, clip in enumerate(edit.get("clips", ()), start=1):
            if not args.only or number in args.only:
                print(f"clip {number}: {clip['name']}", flush=True)
                clip = dict(clip)
                folder = args.recordings.parent / clip.pop("folder") if "folder" in clip else args.recordings
                found = {entry["name"]: entry for entry in json.loads((folder / "manifest.json").read_text())["episodes"]}
                yield from reel_clip(folder, found, number, **clip)
        for number, (heading, name, note, *options) in enumerate(edit.get("sections", ()), start=1):
            if args.only and number not in args.only:
                continue
            print(f"section {number}: {name}", flush=True)
            yield from section(args.recordings, entries, number, heading, name, note, **(options[0] if options else {}))
        if not args.only:
            yield from card(edit["end"], edit["end_seconds"])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(f"{args.output}: {write(frames(), args.output) / FPS:.1f} s")


TITLE_CARD = [
    ("TTT: fine-tuning pi0.5", 54, True, INK),
    ("", 14, False, INK),
    ("Board-game tasks for a robot arm, in simulation", 25, False, MUTED),
]
END_CARD = [
    ("Success on held-out scenes", 40, True, INK),
    ("", 14, False, INK),
    ("Single tasks\t389 / 400", 30, False, INK),
    ("Two tasks back to back\t64 / 75", 30, False, INK),
    ("From a random tool pose\t93 / 100", 30, False, INK),
    ("", 22, False, INK),
    ("Simulation only. Scored automatically from the simulator state.", 20, False, MUTED),
]

BLOOPER_TITLE = [("Failure modes of the fine-tuned pi0.5 policy", 44, True, INK)]
BLOOPER_END = [("44 failures in 925 test runs", 40, True, INK)]
EDITS = {
    "demo": {"sections": DEMO_SECTIONS, "title": TITLE_CARD, "end": END_CARD, "title_seconds": 3.5, "end_seconds": 6},
    "bloopers": {"clips": BLOOPER_CLIPS, "title": BLOOPER_TITLE, "end": BLOOPER_END, "title_seconds": 3, "end_seconds": 5},
}

if __name__ == "__main__":
    main()

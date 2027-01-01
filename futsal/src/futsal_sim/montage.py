"""Assemble a video from a storyboard of replay clips and cards."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

from . import render, sound
from .render import FPS, PAPER, YELLOW


def clip(replay, teams, start, end, tag, lines, kind="clip", **options):
    """lines: [(match time, caption)], or None to caption the match from its events."""
    return dict(kind=kind, replay=replay, teams=teams, start=start, end=end, tag=tag, lines=lines,
                **{"hold": 1.4, "speed": 1.0, "zoom": None, "after": 0.0, "bpm": 112.0, "player": 2, **options})


def compare(replays, labels, teams, start, end, title, **options):
    """The same start played by several checkpoints, side by side: two above, one below."""
    return dict(kind="compare", replays=replays, labels=labels, teams=teams, start=start, end=end, title=title,
                **{"bpm": 112.0, "hold": 0.0, "speed": 1.0, **options})


def moment(replay, teams, pick, tag, **options):
    """A slow-motion replay of a moment found in the replay, not chosen by hand.

    pick: "burst" (fresh legs past a tired rival), "gassed" (a player near the ball runs
    out of sprint) or "late_goal" (the last goal). The clip starts a little before it.
    """
    return dict(kind="moment", replay=replay, teams=teams, pick=pick, tag=tag,
                **{"hold": 1.4, "speed": 0.35, "zoom": 1.35, "after": 0.0, "bpm": 112.0, "player": 2,
                   "before": 2.5, "then": 1.5, **options})


def find_moment(header, ticks, pick):
    """Match time of the first moment of this kind, or None."""
    found = first_moment(header, ticks, pick)
    return None if found is None else found["time"]


def first_moment(header, ticks, pick):
    """The first moment of this kind as found by render.stamina_moments, or the last goal."""
    if pick == "late_goal":
        goals = [b["time"] for a, b in zip(ticks, ticks[1:]) if b["score"] != a["score"]]
        return {"time": goals[-1], "kind": "late_goal"} if goals else None
    found = [m for m in render.stamina_moments(header, ticks) if m["kind"] == pick]
    return found[0] if found else None


def moment_caption(found, teams):
    """What a replay of a stamina moment says, in the commentary's words; None for a goal."""
    names, clubs = render.names_of(teams), [render.TEAMS[t][0].title() for t in teams]
    called = lambda i: f"{clubs[i // 3]} number {i % 3 + 1}" if names[i].startswith("NO.") else names[i].title()
    if found["kind"] == "burst":
        return f"Fresh legs! {called(found['player'])} burns past {called(found['rival'])}"
    if found["kind"] == "gassed":
        return f"{called(found['player'])} is out of gas"
    return None


def card(seconds, accent, *lines):
    """A title card, held at least long enough to read every line."""
    return dict(kind="card", seconds=max(seconds, render.card_seconds(list(lines))), accent=accent, lines=lines, bpm=112.0)


FADE = 8  # frames of each cut spent dipping to dark and back, so scenes do not crash into each other
BEAT = 0.6  # seconds a clip's last frame holds before the cut: a breath after the action
DARK = np.array((24, 20, 34), np.float32)


def breathe(frames, count: int, beat: int):
    """Hold the last frame for `beat` frames and fade the scene in and out."""
    total, last = count + beat, None

    def shade(frame, i):
        k = min(1.0, (i + 1) / FADE, (total - i) / FADE)
        return frame if k >= 1 else (frame * k + DARK * (1 - k)).astype(np.uint8)

    for i, frame in enumerate(frames):
        last = frame
        yield shade(frame, i)
    for j in range(beat):
        yield shade(last, count + j)


def scenes(root: Path, story: list[dict]):
    """Yield (name, frame generator, sound events, frame count, music tempo) for each scene."""
    for index, scene in enumerate(story):
        name, kind = f"{index:02d}", scene["kind"]
        if kind in ("card", "rewards", "cast"):
            seconds = {"rewards": render.reward_seconds(), "cast": render.cast_seconds()}.get(kind, 0.0)
            count = int(max(scene["seconds"], seconds) * FPS)
            if kind == "rewards":
                frames = (render.reward_card(i / FPS) for i in range(count))
            elif kind == "cast":
                frames = (render.cast_card(scene["teams"], scene["notes"], i / FPS) for i in range(count))
            else:
                frames = (render.title_card(scene["lines"], scene["accent"], i / FPS) for i in range(count))
            yield name, breathe(frames, count, 0), [], count, scene["bpm"]
            continue
        if kind == "compare":
            frames, count, events = side_by_side(root, scene)
            yield name, breathe(frames, count, int(BEAT * FPS)), events, count + int(BEAT * FPS), scene["bpm"]
            continue
        header, ticks = render.load_replay(root / scene["replay"])
        if kind == "moment":
            found = first_moment(header, ticks, scene["pick"])
            if found is None:
                print(f"scene {name}: no {scene['pick']} moment in {scene['replay']}; skipped")
                continue
            at, text = found["time"], moment_caption(found, scene["teams"])
            scene = {**scene, "kind": "clip", "start": max(0.0, at - scene["before"]), "end": at + scene["then"],
                     "lines": None if text is None else [(at - 0.6, text)]}
        lines = render.commentate(header, ticks, scene["teams"]) if scene["lines"] is None else scene["lines"]
        states = render.timeline(header, ticks, scene["start"], scene["end"], scene["speed"], scene["hold"])
        episodes = " v ".join(str(team["episode"]) for team in header["teams"])
        painter = render.MatchRenderer(header, scene["teams"], "", scene["tag"], f"checkpoints {episodes}, seed {header['seed']}",
                                       commentary=lines, zoom=scene["zoom"])
        if kind == "senses":
            # A true freeze: no velocity, so legs do not run in place and the ball does not spin.
            still = {**states[0], "kicker": -1, "player_velocities": np.zeros((6, 2)), "ball_velocity": np.zeros(3)}
            states = [still] * int(render.senses_seconds() * FPS)
        if scene["after"]:
            last = {**states[-1], "time": header["config"]["match_seconds"], "player_velocities": np.zeros((6, 2)),
                    "ball_velocity": np.zeros(3), "kicker": -1}
            states += [last] * int(scene["after"] * FPS)
        beat = int(BEAT * FPS)
        yield name, breathe(paint(scene, painter, states), len(states), beat), sounds(scene, header, states, lines), len(states) + beat, scene["bpm"]


PANELS = ((0, 0), (960, 0), (480, 540))  # top-left corners of the three half-size panels


def side_by_side(root: Path, scene: dict):
    """Frames, frame count and sound events for a comparison scene."""
    runs = []
    for replay, label in zip(scene["replays"], scene["labels"]):
        header, ticks = render.load_replay(root / replay)
        states = render.timeline(header, ticks, scene["start"], scene["end"], scene["speed"], scene["hold"])
        painter = render.MatchRenderer(header, scene["teams"], "", label, "", commentary=None)
        runs.append((header, states, painter))
    count = min(len(states) for _, states, _ in runs)
    header, states, _ = runs[-1]  # the crowd follows the most trained players

    def frames():
        for i in range(count):
            frame = np.empty((render.H, render.W, 3), np.uint8)
            frame[:] = DARK.astype(np.uint8)
            for (x, y), (_, states, painter) in zip(PANELS, runs):
                small = render.cv2.resize(painter.draw(states[i], i), (960, 540), interpolation=render.cv2.INTER_AREA)
                frame[y:y + 540, x:x + 960] = small
            render.panel(frame, 0, 540, 480, 1080, render.INK)
            render.panel(frame, 1440, 540, 1920, 1080, render.INK)
            render.text_block(frame, scene["title"], 240, 810, 42, PAPER, width=380)
            render.text_block(frame, "Same start, same seed", 1680, 810, 42, YELLOW, width=380)
            yield frame

    return frames(), count, sounds({**scene, "after": 0.0}, header, states[:count])


def paint(scene, painter, states):
    controls, player = None, scene["player"]
    name = render.names_of(scene["teams"])[player]
    for i, state in enumerate(states):
        frame = painter.draw(state, i)
        if scene["kind"] == "senses":
            render.draw_senses(frame, painter, state, player, i / FPS)
            if not scene.get("headline", True):  # the card before the scene already said it
                yield frame
                continue
            headline = f"{render.observation_count(painter.config)} exact numbers, 10 times a second. No camera. No talking."
            sprite = render.text_sprite(headline, 58, PAPER)
            render.panel(frame, render.W / 2 - sprite.shape[1] / 2 - 30, 124, render.W / 2 + sprite.shape[1] / 2 + 30, 200, render.INK, 0.85)
            render.paste(frame, sprite, render.W / 2, 162)
        elif scene["kind"] == "controls":
            controls = state["actions"][player] if state.get("actions") else controls
            render.draw_controls(frame, controls, name)
        yield frame


def excitement(state: dict, half: float) -> float:
    """How loud the crowd gets: the nearer the ball to either goal, and the faster it is going there."""
    x, y, _ = state["ball_position"]
    gap = max(0.0, half - abs(float(x))) + 0.3 * abs(float(y))
    towards = float(state["ball_velocity"][0]) * np.sign(x)
    return float(np.clip(np.exp(-gap / 5.0) * (1.0 + 0.04 * max(0.0, towards)), 0.0, 1.0))


def sounds(scene, header, states, lines=None):
    half = header["config"]["pitch_length"] / 2
    events = [(i / FPS, "kick", float(np.linalg.norm(s["ball_velocity"])) / 16) for i, s in enumerate(states) if s["kicker"] >= 0]
    events += [(i / FPS, "crowd", 1.0 if "goal" in s else excitement(s, half)) for i, s in enumerate(states) if i % 3 == 0]
    times = np.array([s["time"] for s in states])
    for at, text in lines or []:  # a gasp at each save
        if "saves" in text and times[0] <= at <= times[-1]:
            events.append((int(np.searchsorted(times, at)) / FPS, "ooh", 1.0))
    events += [(i / FPS, "goal", 1.0) for i, s in enumerate(states) if s.get("goal_age") == 0]
    if scene["start"] == 0:
        events.append((0.05, "whistle", 1.0))
    if scene["after"]:
        events += [(len(states) / FPS - scene["after"] + k * 0.45, "whistle", 1.0) for k in range(3)]
    return events


def main(story: list[dict]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="directory with cup/ and clips/ replays")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preview", action="store_true", help="save one still per scene instead of the video")
    parser.add_argument("--only", nargs="+", metavar="NN", help="redraw these scenes and reuse the rest")
    args = parser.parse_args()
    work = args.out.parent / "scenes"
    work.mkdir(parents=True, exist_ok=True)
    offset, events, files, music = 0.0, [], [], []
    for name, frames, scene_events, count, bpm in scenes(args.data, story):
        length = count / FPS
        if music and music[-1][2] == bpm:
            music[-1] = (music[-1][0], offset + length, bpm, 1.0)
        else:
            music.append((offset, offset + length, bpm, 1.0))
        if args.preview:
            wanted = max(0, count - 12)
            for i, frame in enumerate(frames):
                if i == wanted:
                    render.cv2.imwrite(str(work / f"{name}.jpg"), frame[::3, ::3, ::-1])
        else:
            path = work / f"{name}.mp4"
            if not args.only or name in args.only:
                writer = render.VideoWriter(path)
                for frame in frames:
                    writer.write(frame)
                writer.close()
            files.append(path)
        events += [(offset + at, kind, strength) for at, kind, strength in scene_events]
        offset += count / FPS
    print(f"{offset:.1f} seconds")
    if args.preview:
        return
    sound.mix(offset, events, work / "audio.wav", music)
    (work / "list.txt").write_text("".join(f"file '{path.resolve()}'\n" for path in files))
    temporary = args.out.with_name(args.out.stem + ".part.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(work / "list.txt"),
                    "-i", str(work / "audio.wav"), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                    "-movflags", "+faststart", str(temporary)], check=True)
    temporary.replace(args.out)


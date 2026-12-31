"""Assemble a video from a storyboard of replay clips and cards."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

from . import render, sound
from .render import FPS, PAPER


def clip(replay, teams, start, end, tag, lines, kind="clip", **options):
    """lines: [(match time, caption)], or None to caption the match from its events."""
    return dict(kind=kind, replay=replay, teams=teams, start=start, end=end, tag=tag, lines=lines,
                **{"hold": 1.4, "speed": 1.0, "zoom": None, "after": 0.0, "bpm": 112.0, "player": 2, **options})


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
        header, ticks = render.load_replay(root / scene["replay"])
        lines = render.commentate(header, ticks, scene["teams"]) if scene["lines"] is None else scene["lines"]
        states = render.timeline(header, ticks, scene["start"], scene["end"], scene["speed"], scene["hold"])
        episodes = " v ".join(str(team["episode"]) for team in header["teams"])
        painter = render.MatchRenderer(header, scene["teams"], "", scene["tag"], f"checkpoints {episodes}, seed {header['seed']}",
                                       commentary=lines, zoom=scene["zoom"])
        if kind == "senses":
            states = [{**states[0], "kicker": -1}] * int(render.senses_seconds() * FPS)
        if scene["after"]:
            last = {**states[-1], "time": header["config"]["match_seconds"], "player_velocities": np.zeros((6, 2)),
                    "ball_velocity": np.zeros(3), "kicker": -1}
            states += [last] * int(scene["after"] * FPS)
        beat = int(BEAT * FPS)
        yield name, breathe(paint(scene, painter, states), len(states), beat), sounds(scene, header, states), len(states) + beat, scene["bpm"]


def paint(scene, painter, states):
    controls, player = None, scene["player"]
    name = render.names_of(scene["teams"])[player]
    for i, state in enumerate(states):
        frame = painter.draw(state, i)
        if scene["kind"] == "senses":
            render.draw_senses(frame, painter, state, player, i / FPS)
            headline = f"{render.observation_count(painter.config)} exact numbers, 10 times a second. No camera. No talking."
            sprite = render.text_sprite(headline, 58, PAPER)
            render.panel(frame, render.W / 2 - sprite.shape[1] / 2 - 30, 124, render.W / 2 + sprite.shape[1] / 2 + 30, 200, render.INK, 0.85)
            render.paste(frame, sprite, render.W / 2, 162)
        elif scene["kind"] == "controls":
            controls = state["actions"][player] if state.get("actions") else controls
            render.draw_controls(frame, controls, name)
        yield frame


def sounds(scene, header, states):
    events = [(i / FPS, "kick", float(np.linalg.norm(s["ball_velocity"])) / 16) for i, s in enumerate(states) if s["kicker"] >= 0]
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


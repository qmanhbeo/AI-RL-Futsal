"""Cut of experiment 01. Every clip is an unedited replay of an identified checkpoint."""

import argparse
import subprocess
from pathlib import Path

import numpy as np

from futsal_sim import render, sound
from futsal_sim.render import FPS, PAPER, TEAMS

YELLOW = render.YELLOW
S7, S11, DERBY = ("ember", "tide"), ("volt", "grove"), ("tide", "volt")
MATCH = "league/tide_volt_40078.jsonl"


def clip(replay, teams, start, end, tag, lines, kind="clip", **options):
    """lines: [(match time, caption)], or None to caption the match from its events."""
    return dict(kind=kind, replay=replay, teams=teams, start=start, end=end, tag=tag, lines=lines,
                **{"hold": 1.4, "speed": 1.0, "zoom": None, "after": 0.0, "bpm": 112.0, **options})


def card(seconds, accent, *lines):
    return dict(kind="card", seconds=seconds, accent=accent, lines=lines, bpm=112.0)


STORY = [
    clip(MATCH, DERBY, 70.0, 76.2, "", [(70.0, "These players taught themselves futsal"), (73.3, "Then one of them found a cheat code")], hold=0.8),
    card(3.4, YELLOW, ("NOBODY TAUGHT THEM TO PLAY", 140, PAPER), ("Here is everything they were given", 66, YELLOW)),
    clip(MATCH, DERBY, 9.6, 9.7, "WHAT THEY SEE", [], kind="senses", zoom=0.94),
    clip(MATCH, DERBY, 9.7, 12.1, "WHAT THEY CAN DO", [(9.7, "Seven controls, ten decisions a second")], kind="controls", speed=0.3, zoom=1.15),
    dict(kind="rewards", seconds=9.0, bpm=112.0),
    clip("clips/s7_e0/match_9000.jsonl", S7, 0, 8.5, "0 MIN OF TRAINING", [(0, "They move at random"), (4.6, "Nobody touches the ball")]),
    clip("clips/s7_e60/match_9008.jsonl", S7, 82.0, 88.5, "6 MIN",
         [(82, "They've found the ball!"), (85.4, "Reef gives it a tap..."), (88.3, "...into his own net")]),
    clip("clips/s11_e120/match_9003.jsonl", S11, 42.0, 54.2, "11 MIN",
         [(42.3, "Bark shoots..."), (45.2, "...and it comes all the way back"), (48.1, "Own goal!"),
          (50.7, "Zap has a go from 19 metres"), (54.0, "Zap scores!")]),
    clip("clips/s7_e200/match_9002.jsonl", S7, 7.0, 28.2, "17 MIN",
         [(7.3, "Blaze shoots at the right goal!"), (10.2, "Wait..."), (12.6, "No, no, no..."), (14.8, "Own goal, from the other end"),
          (19.7, "Blaze tries again"), (21.6, "Reef hits it from his own half"), (23.9, "Reef scores!"),
          (25.0, "Brine, straight from kickoff..."), (28.0, "Remember that one")]),
    card(4.6, YELLOW, ("53 MINUTES", 170, PAPER), ("Four teams played 1,200 league matches. This was the wildest.", 62, YELLOW),
         ("Tide v Volt, in full", 80, PAPER)),
    clip(MATCH, DERBY, 0, 120, "FULL MATCH", None, after=2.5, bpm=122.0),
    clip(MATCH, DERBY, 116.8, 119.0, "REPLAY", [(116.8, "Brine, with one second left")], speed=0.5, zoom=1.5, hold=2.0),
    card(6.5, TEAMS["tide"][1], ("BRINE'S CHEAT CODE", 150, PAPER), ("Chip it straight in from the centre spot", 66, YELLOW),
         ("500 league goals", 130, PAPER), ("29% of everything Tide scored. No other team passed 11%.", 60, YELLOW)),
    card(4.6, YELLOW, ("NOBODY IS IN GOAL", 140, PAPER), ("Not one of the four teams has learned to keep a goalkeeper", 66, YELLOW)),
    card(5.0, YELLOW, ("CAN THEY LEARN TO STOP IT?", 130, PAPER), ("54 minutes of training so far, on one CPU core per pair of teams", 54, YELLOW),
         ("github.com/qmanhbeo/RL-projects", 76, PAPER)),
]


def scenes(root: Path):
    """Yield (name, frame generator, sound events, frame count, music tempo) for each scene."""
    for index, scene in enumerate(STORY):
        name, kind = f"{index:02d}", scene["kind"]
        if kind in ("card", "rewards"):
            count = int(scene["seconds"] * FPS)
            if kind == "rewards":
                frames = (render.reward_card(i / FPS) for i in range(count))
            else:
                frames = (render.title_card(scene["lines"], scene["accent"], i / FPS) for i in range(count))
            yield name, frames, [], count, scene["bpm"]
            continue
        header, ticks = render.load_replay(root / scene["replay"])
        lines = render.commentate(header, ticks, scene["teams"]) if scene["lines"] is None else scene["lines"]
        states = render.timeline(header, ticks, scene["start"], scene["end"], scene["speed"], scene["hold"])
        episodes = " v ".join(str(team["episode"]) for team in header["teams"])
        painter = render.MatchRenderer(header, scene["teams"], "", scene["tag"], f"checkpoints {episodes}, seed {header['seed']}",
                                       commentary=lines, zoom=scene["zoom"])
        if kind == "senses":
            states = [{**states[0], "kicker": -1}] * int(10.5 * FPS)
        if scene["after"]:
            last = {**states[-1], "time": header["config"]["match_seconds"], "player_velocities": np.zeros((6, 2)),
                    "ball_velocity": np.zeros(3), "kicker": -1}
            states += [last] * int(scene["after"] * FPS)
        yield name, paint(scene, painter, states), sounds(scene, header, states), len(states), scene["bpm"]


def paint(scene, painter, states):
    controls, player = None, 2  # Brine, for the explainer scenes
    for i, state in enumerate(states):
        frame = painter.draw(state, i)
        if scene["kind"] == "senses":
            render.draw_senses(frame, painter, state, player, i / FPS)
            render.label(frame, "47 exact numbers, 10 times a second. No camera. No talking.", render.W / 2, 160, 58, PAPER, stroke=4)
        elif scene["kind"] == "controls":
            controls = state["actions"][player] if state.get("actions") else controls
            render.draw_controls(frame, controls, "BRINE")
        yield frame


def sounds(scene, header, states):
    events = [(i / FPS, "kick", float(np.linalg.norm(s["ball_velocity"])) / 16) for i, s in enumerate(states) if s["kicker"] >= 0]
    events += [(i / FPS, "goal", 1.0) for i, s in enumerate(states) if s.get("goal_age") == 0]
    if scene["start"] == 0:
        events.append((0.05, "whistle", 1.0))
    if scene["after"]:
        events += [(len(states) / FPS - scene["after"] + k * 0.45, "whistle", 1.0) for k in range(3)]
    return events


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="directory with cup/ and clips/ replays")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preview", action="store_true", help="save one still per scene instead of the video")
    parser.add_argument("--only", nargs="+", metavar="NN", help="redraw these scenes and reuse the rest")
    args = parser.parse_args()
    work = args.out.parent / "scenes"
    work.mkdir(parents=True, exist_ok=True)
    offset, events, files, music = 0.0, [], [], []
    for name, frames, scene_events, count, bpm in scenes(args.data):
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


if __name__ == "__main__":
    main()

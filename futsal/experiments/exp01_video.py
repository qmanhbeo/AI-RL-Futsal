"""Cut of experiment 01. Every clip is an unedited replay of an identified checkpoint."""

import argparse
import subprocess
from pathlib import Path

import numpy as np

from futsal_sim import render, sound
from futsal_sim.render import FPS, PAPER, TEAMS

YELLOW = (255, 214, 92)
S7, S11 = ("ember", "tide"), ("volt", "grove")


def clip(replay, teams, start, end, tag, caption, hold=1.5, speed=1.0):
    return dict(kind="clip", replay=replay, teams=teams, start=start, end=end, tag=tag, caption=caption, hold=hold, speed=speed)


def card(seconds, accent, *lines):
    return dict(kind="card", seconds=seconds, accent=accent, lines=lines)


def kit(name):
    return TEAMS[name][1]


STORY = [
    clip("cup/final_4027.jsonl", ("tide", "grove"), 58.6, 62.8, "THE CUP FINAL", "Nobody taught them any of this", 1.2),
    card(4.2, YELLOW, ("SIX PLAYERS. ONE RULE.", 150, PAPER), ("Win the match. That is the only reward they ever get.", 62, YELLOW)),
    clip("clips/s7_e0/match_9000.jsonl", S7, 0, 6.5, "0 MIN OF TRAINING", "They don't know what a ball is for"),
    clip("clips/s7_e60/match_9008.jsonl", S7, 83.8, 88.5, "6 MIN", "Reef scores! In his own net."),
    clip("clips/s11_e120/match_9003.jsonl", S11, 50.2, 54.2, "11 MIN", "Now they run to it, and shoot"),
    clip("clips/s7_e200/match_9002.jsonl", S7, 7.0, 15.0, "17 MIN", "Blaze shoots. Watch the rebound.", 1.5, 1.5),
    card(3.4, YELLOW, ("53 MINUTES IN", 150, PAPER), ("Two teams found two different ways to play", 62, YELLOW)),
    clip("cup/semi1_2027.jsonl", S7, 60.0, 66.5, "53 MIN", "Tide hunts as a pack. Ember spreads out and saves its legs."),
    card(3.2, YELLOW, ("THE CUP", 190, PAPER), ("Four teams. Best of three. Draws are replayed.", 62, YELLOW)),
    clip("cup/semi1_2027.jsonl", S7, 74.6, 79.0, "SEMI-FINAL 1", "Reef lobs one in for Tide"),
    clip("cup/semi2_3026.jsonl", S11, 10.6, 14.4, "SEMI-FINAL 2", "Bark hits one from 25 metres"),
    clip("cup/semi2_3027.jsonl", S11, 65.0, 69.1, "SEMI-FINAL 2", "Moss sends Grove to the final"),
    card(3.0, YELLOW, ("THE FINAL", 190, PAPER), ("TIDE v GROVE", 96, YELLOW)),
    clip("cup/final_4026.jsonl", ("tide", "grove"), 1.6, 5.7, "FINAL, GAME 1", "Grove strike after six seconds"),
    clip("cup/final_4026.jsonl", ("tide", "grove"), 82.0, 88.3, "FINAL, GAME 1", "Squall's own goal, and Brine's reply", 1.2),
    clip("cup/final_4027.jsonl", ("tide", "grove"), 59.0, 62.8, "FINAL, GAME 2", "Moss doubles Grove's lead"),
    clip("cup/final_4027.jsonl", ("tide", "grove"), 94.4, 98.2, "FINAL, GAME 2", "Reef lobs one back. Too late?"),
    clip("cup/final_4027.jsonl", ("tide", "grove"), 116.0, 120.0, "FINAL, GAME 2", "Grove win the cup"),
    card(4.8, kit("tide"), ("BUT WERE THEY THE BEST?", 130, PAPER), ("We played 600 more matches with each team", 60, YELLOW),
         ("TIDE 327 wins   GROVE 299 wins", 96, PAPER), ("Grove have the cup. Tide have the better record.", 60, YELLOW)),
    clip("clips/era/match_9100.jsonl", ("grove", "rookies"), 53.6, 56.7, "54 MIN v 6 MIN", "Grove against their younger selves"),
    card(4.2, kit("grove"), ("184 WINS, 13 DRAWS, 3 LOSSES", 130, PAPER), ("Grove at 54 minutes, against Grove at 6 minutes", 60, YELLOW)),
    card(5.5, YELLOW, ("NOBODY EVER INVENTED THE GOALKEEPER", 112, PAPER), ("54 minutes of training on one CPU core per pair of teams", 54, YELLOW),
         ("github.com/qmanhbeo/RL-projects", 72, PAPER)),
]


def scenes(root: Path):
    """Yield (name, frame generator, sound events, frame count) for each scene."""
    for index, scene in enumerate(STORY):
        name = f"{index:02d}"
        if scene["kind"] == "card":
            count = int(scene["seconds"] * FPS)
            frames = (render.title_card(scene["lines"], scene["accent"], i / FPS) for i in range(count))
            yield name, frames, [], count
            continue
        header, ticks = render.load_replay(root / scene["replay"])
        states = render.timeline(header, ticks, scene["start"], scene["end"], scene["speed"], scene["hold"])
        episodes = " v ".join(str(team["episode"]) for team in header["teams"])
        note = f"checkpoints {episodes}, seed {header['seed']}"
        painter = render.MatchRenderer(header, scene["teams"], scene["caption"], scene["tag"], note)
        events = [(i / FPS, "kick", float(np.linalg.norm(s["ball_velocity"])) / 16) for i, s in enumerate(states) if s["kicker"] >= 0]
        events += [(i / FPS, "goal", 1.0) for i, s in enumerate(states) if s.get("goal_age") == 0]
        if scene["start"] == 0 or scene["end"] >= header["config"]["match_seconds"]:
            events.append((0.05 if scene["start"] == 0 else len(states) / FPS - 0.6, "whistle", 1.0))
        yield name, (painter.draw(s, i) for i, s in enumerate(states)), events, len(states)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="directory with cup/ and clips/ replays")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preview", action="store_true", help="save one still per scene instead of the video")
    args = parser.parse_args()
    work = args.out.parent / "scenes"
    work.mkdir(parents=True, exist_ok=True)
    offset, events, files = 0.0, [], []
    for name, frames, scene_events, count in scenes(args.data):
        if args.preview:
            wanted = max(0, count - 12)
            for i, frame in enumerate(frames):
                if i == wanted:
                    render.cv2.imwrite(str(work / f"{name}.jpg"), frame[::3, ::3, ::-1])
        else:
            writer = render.VideoWriter(work / f"{name}.mp4")
            for frame in frames:
                writer.write(frame)
            writer.close()
            files.append(writer.path)
        events += [(offset + at, kind, strength) for at, kind, strength in scene_events]
        offset += count / FPS
    print(f"{offset:.1f} seconds")
    if args.preview:
        return
    sound.mix(offset, events, work / "audio.wav")
    (work / "list.txt").write_text("".join(f"file '{path.resolve()}'\n" for path in files))
    temporary = args.out.with_name(args.out.stem + ".part.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(work / "list.txt"),
                    "-i", str(work / "audio.wav"), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
                    "-movflags", "+faststart", str(temporary)], check=True)
    temporary.replace(args.out)


if __name__ == "__main__":
    main()

"""Find notable moments in frozen-policy matches and save their replays unedited."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .env import GameConfig
from .evaluate import play_matches, summarise, write_json
from .match import checkpoint_identity, write_replay
from .ppo import load_policy


def goal_events(frames: list[dict], config: GameConfig) -> list[dict]:
    """Describe every goal from recorded kicks alone."""
    events, touches = [], []
    for previous, frame in zip(frames, frames[1:]):
        if frame["score"] != previous["score"]:
            team = 0 if frame["score"][0] > previous["score"][0] else 1
            event = {"tick": previous["step"], "time": frame["time"], "team": team, "score": frame["score"],
                     "own_goal": False, "assist": False, "distance": None}
            if touches:
                last = touches[-1]
                goal = np.array([(1 if team == 0 else -1) * config.pitch_length / 2, 0.0])
                event.update(
                    scorer=last["player"],
                    own_goal=last["player"] // 3 != team,
                    distance=float(np.linalg.norm(goal - last["ball"][:2])),
                    speed=float(np.linalg.norm(last["velocity"][:2])),
                    peak_height=max(f["ball_position"][2] for f in frames[last["tick"]:previous["step"] + 1]),
                    spin=last["spin"],
                    kick_tick=last["tick"],
                )
                if len(touches) > 1 and not event["own_goal"]:
                    event["assist"] = touches[-2]["player"] != last["player"] and touches[-2]["player"] // 3 == team
            events.append(event)
            touches = []
        elif frame["kicker"] >= 0:
            touches.append({"player": frame["kicker"], "tick": frame["step"], "ball": frame["ball_position"],
                            "velocity": frame["ball_velocity"], "spin": frame["ball_spin"]})
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description="Record matches between frozen checkpoints and index their goals.")
    parser.add_argument("--team0", required=True)
    parser.add_argument("--team1", required=True)
    parser.add_argument("--matches", type=int, default=40)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=9000)
    parser.add_argument("--out", required=True, help="directory for replays and index.json")
    args = parser.parse_args()
    config = GameConfig(match_seconds=args.seconds)
    seeds = range(args.seed, args.seed + args.matches)
    env, stats, frames = play_matches([load_policy(args.team0), load_policy(args.team1)], seeds, config, record=True)
    teams = [checkpoint_identity(args.team0), checkpoint_identity(args.team1)]
    index = []
    for m, seed in enumerate(seeds):
        name = f"match_{seed}.jsonl"
        # Sampling is shared by the batch, so its first seed and size are needed to replay a match.
        write_replay(Path(args.out) / name, frames[m], config, seed, teams, batch_first_seed=args.seed, batch_size=env.n)
        index.append({"replay": name, "seed": seed, "score": env.score[m].tolist(), "goals": goal_events(frames[m], config)})
    result = summarise(env, stats)
    write_json(str(Path(args.out) / "index.json"), {"teams": teams, **result, "replays": index})
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

"""Play many matches between two checkpoints and rank them by how watchable they are.

Every number comes from the recorded match: goals, lead changes, late goals, saves,
long shots and stamina moments. The score is a rough guide for choosing which
replays to watch, not a verdict; the winner is always watched before it is used.

  python experiments/find_final.py --team0 A.pt --team1 B.pt --matches 200 --out runs/final
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from futsal_sim import render
from futsal_sim.env import GameConfig
from futsal_sim.evaluate import play_matches
from futsal_sim.match import checkpoint_identity, write_replay
from futsal_sim.ppo import load_policy


def watchability(header: dict, frames: list[dict]) -> dict:
    cfg = header["config"]
    half, mouth, total = cfg["pitch_length"] / 2, cfg["goal_width"] / 2, cfg["match_seconds"]
    goals, lead_changes, equalisers, late, saves, long_shots = 0, 0, 0, 0, 0, 0
    leader = 0
    for a, b in zip(frames, frames[1:]):
        if b["score"] != a["score"]:
            goals += 1
            diff = b["score"][0] - b["score"][1]
            now = int(np.sign(diff))
            if now == 0:
                equalisers += 1
            elif leader != 0 and now != leader:
                lead_changes += 1
            leader = now if now != 0 else leader
            late += b["time"] > total - min(20.0, total / 4)
        elif render.saved_by(a, b, half, mouth) is not None:
            saves += 1
        if b["kicker"] >= 0:
            side = 1 if b["kicker"] < 3 else -1
            x, y, _ = b["ball_position"]
            vx, vy, _ = b["ball_velocity"]
            on_target = side * vx > 1 and abs(y + vy * (half - side * x) / (side * vx)) < mouth
            long_shots += on_target and np.hypot(half - side * x, y) > 12
    a, b = frames[-1]["score"]
    moments = render.stamina_moments(header, frames)
    bursts = sum(m["kind"] == "burst" for m in moments)
    # Goals straight from kick-off are fun once and dull in a row: count open play above them,
    # and count a lead change or equaliser only when it comes from open play.
    lines = render.commentate(header, frames, ("blue", "red"))
    kickoff = sum("Straight from kickoff" in text for _, text in lines)
    open_play = goals - kickoff
    swings = [text for _, text in lines if ("scores" in text or "Straight from kickoff" in text)]
    open_swings = sum(1 for text in swings if "Straight" not in text and ("all square" in text or "lead" in text))
    score = (min(open_play, 6) * 1.5 + 0.4 * min(kickoff, 3) + 1.5 * lead_changes + 1.0 * equalisers + 2 * late
             + 1.5 * saves + 0.6 * long_shots + 2.0 * bursts + 0.8 * open_swings + (2 if abs(a - b) <= 1 and goals >= 2 else 0)
             - 1.0 * max(0, kickoff - 2))
    return {"score": round(float(score), 2), "final": [a, b], "goals": goals, "kickoff_goals": kickoff,
            "lead_changes": lead_changes,
            "equalisers": equalisers, "late_goals": late, "saves": saves, "long_shots": int(long_shots), "bursts": bursts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--team0", required=True)
    parser.add_argument("--team1", required=True)
    parser.add_argument("--matches", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20000)
    parser.add_argument("--keep", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=GameConfig.match_seconds)
    parser.add_argument("--reserve-distance", type=float, default=GameConfig.reserve_distance)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = GameConfig(match_seconds=args.seconds, reserve_distance=args.reserve_distance)
    seeds = list(range(args.seed, args.seed + args.matches))
    env, _, frames = play_matches([load_policy(args.team0), load_policy(args.team1)], seeds, config, record=True)
    teams = [checkpoint_identity(args.team0), checkpoint_identity(args.team1)]
    header = {"config": config.__dict__}
    ranked = sorted(((watchability(header, frames[m]), m) for m in range(len(seeds))), key=lambda r: -r[0]["score"])
    args.out.mkdir(parents=True, exist_ok=True)
    index = []
    for info, m in ranked[:args.keep]:
        name = f"match_{seeds[m]}.jsonl"
        write_replay(args.out / name, frames[m], config, seeds[m], teams, batch_first_seed=args.seed, batch_size=env.n)
        index.append({"replay": name, "seed": seeds[m], **info})
    scores = [r[0]["score"] for r in ranked]
    summary = {"teams": teams, "matches": len(seeds), "median_score": float(np.median(scores)), "top": index}
    (args.out / "index.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(index[:5], indent=1))


if __name__ == "__main__":
    main()

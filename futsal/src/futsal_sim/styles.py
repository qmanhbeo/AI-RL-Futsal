"""Describe how each player behaves, from full matches between two frozen teams. Diagnostics only."""

from __future__ import annotations

import argparse
import json

import numpy as np

from .env import BatchFutsalEnv, GameConfig
from .evaluate import play_matches, write_json
from .highlights import goal_events
from .ppo import TeamPolicy, load_policy


def describe(policies: list[TeamPolicy], seeds: range, config: GameConfig) -> dict:
    env, stats, matches = play_matches(policies, seeds, config, record=True)
    pos = np.array([[f["player_positions"] for f in m] for m in matches])
    speed = np.linalg.norm([[f["player_velocities"] for f in m] for m in matches], axis=-1)
    ball = np.array([[f["ball_position"] for f in m] for m in matches])
    side = BatchFutsalEnv.SIDE
    depth = pos[..., 0] * side + config.pitch_length / 2  # metres from own goal line
    reach = np.linalg.norm(pos - ball[:, :, None, :2], axis=-1)
    # Guarding: within 4 m of the centre of one's own goal.
    guarding = np.hypot(depth, pos[..., 1]) < 4.0
    goals = np.zeros((6, 3), dtype=int)  # scored, own goals, first kick after a restart
    lofts, shots = np.zeros(6), np.zeros(6)
    for m, frames in enumerate(matches):
        for event in goal_events(frames, config):
            if "scorer" in event:
                goals[event["scorer"], 1 if event["own_goal"] else 0] += 1
        restarted, kicks = False, []
        for before, now in zip(frames, frames[1:]):
            if now["score"] != before["score"]:
                team = 0 if now["score"][0] > before["score"][0] else 1
                if restarted and len(kicks) == 1 and kicks[0] // 3 == team:
                    goals[kicks[0], 2] += 1
                restarted, kicks = True, []
            elif now["kicker"] >= 0:
                kicks.append(now["kicker"])
                shots[now["kicker"]] += 1
                lofts[now["kicker"]] += now["ball_velocity"][2] > 2.0
    teams, players = [], []
    for team in (0, 1):
        own = slice(3 * team, 3 * team + 3)
        gaps = [np.linalg.norm(pos[:, :, 3 * team + a] - pos[:, :, 3 * team + b], axis=-1) for a, b in ((0, 1), (0, 2), (1, 2))]
        teams.append({
            "goals_per_match": float(env.score[:, team].mean()),
            "mean_spacing": float(np.mean(gaps)),
            "all_within_3m_of_each_other": float(np.mean(np.max(gaps, axis=0) < 3.0)),
            "goal_guarded": float(guarding[:, :, own].any(axis=2).mean()),
            "deepest_player": float(depth[:, :, own].min(axis=2).mean()),
        })
    for i in range(6):
        players.append({
            "player": f"team{i // 3}.{i % 3 + 1}",
            "from_own_goal": float(depth[:, :, i].mean()), "guarding": float(guarding[:, :, i].mean()),
            "nearest_team_mate_to_ball": float((reach[:, :, i // 3 * 3:i // 3 * 3 + 3].argmin(axis=2) == i % 3).mean()),
            "speed": float(speed[:, :, i].mean()), "final_stamina": float(env.stamina[:, i].mean()),
            "sprinting": float((speed[:, :, i] > 0.8 * config.player_max_speed * config.player_drag).mean()),
            "kicks": float(stats["kicks"][:, i].mean()), "loft_share": float(lofts[i] / max(1, shots[i])),
            "goals": float(goals[i, 0] / env.n), "own_goals": float(goals[i, 1] / env.n),
            "kickoff_goals": float(goals[i, 2] / env.n),
        })
    margin = env.score[:, 0] - env.score[:, 1]
    return {"matches": env.n, "record": [int((margin > 0).sum()), int((margin == 0).sum()), int((margin < 0).sum())],
            "teams": teams, "players": players}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team0", required=True)
    parser.add_argument("--team1", required=True)
    parser.add_argument("--matches", type=int, default=60)
    parser.add_argument("--seed", type=int, default=70000)
    parser.add_argument("--out")
    parser.add_argument("--seconds", type=float, default=GameConfig.match_seconds)
    parser.add_argument("--reserve-distance", type=float, default=GameConfig.reserve_distance)
    args = parser.parse_args()
    config = GameConfig(match_seconds=args.seconds, reserve_distance=args.reserve_distance)
    result = describe([load_policy(args.team0), load_policy(args.team1)],
                      range(args.seed, args.seed + args.matches), config)
    print("record", result["record"])
    for row in result["teams"] + result["players"]:
        print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}))
    if args.out:
        write_json(args.out, {"team0": args.team0, "team1": args.team1, **result})


if __name__ == "__main__":
    main()

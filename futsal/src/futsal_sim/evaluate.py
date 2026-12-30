from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .env import FutsalEnv, GameConfig
from .ppo import ActorCritic


def load_policy(path: str, observation_size: int, action_size: int) -> ActorCritic:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("observation_size") != observation_size or checkpoint.get("action_size") != action_size:
        raise ValueError(f"checkpoint architecture does not match environment: {path}")
    policy = ActorCritic(observation_size, action_size)
    policy.load_state_dict(checkpoint["model_state_dict"])
    policy.eval()
    return policy


def evaluate(args: argparse.Namespace) -> dict:
    env = FutsalEnv(GameConfig(match_seconds=args.seconds, seed=args.seed))
    policies = [
        load_policy(args.team0, env.observation_size, env.ACTION_SIZE),
        load_policy(args.team1, env.observation_size, env.ACTION_SIZE),
    ]
    wins = [0, 0]
    draws = 0
    goals = [0, 0]
    outcomes = []
    for match_index in range(args.matches):
        env.reset(seed=args.seed + match_index)
        for _ in range(env.config.max_steps):
            actions = []
            for team in (0, 1):
                team_actions, _, _ = policies[team].act(env.observe_team(team), deterministic=True)
                actions.append(team_actions)
            _, rewards, done, _ = env.step(np.concatenate(actions, axis=0))
            if done:
                break
        goals[0] += int(env.score[0])
        goals[1] += int(env.score[1])
        if rewards[0] > 0:
            wins[0] += 1
            outcome = "team0_win"
        elif rewards[1] > 0:
            wins[1] += 1
            outcome = "team1_win"
        else:
            draws += 1
            outcome = "draw"
        outcomes.append({"seed": args.seed + match_index, "score": env.score.tolist(), "result": outcome})

    result = {
        "team0_checkpoint": args.team0,
        "team1_checkpoint": args.team1,
        "matches": args.matches,
        "wins": wins,
        "draws": draws,
        "win_rates": [wins[0] / args.matches, wins[1] / args.matches],
        "mean_goals": [goals[0] / args.matches, goals[1] / args.matches],
        "outcomes": outcomes,
        "reward": "match_outcome_only",
    }
    if args.out:
        output = Path(args.out)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate two frozen futsal checkpoints on fixed seeds.")
    parser.add_argument("--team0", required=True)
    parser.add_argument("--team1", required=True)
    parser.add_argument("--matches", type=int, default=20)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--out", default="runs/evaluation.json")
    args = parser.parse_args()
    if args.matches < 1 or args.seconds <= 0:
        parser.error("matches and seconds must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()

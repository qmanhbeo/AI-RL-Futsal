from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .env import FutsalEnv, GameConfig
from .ppo import ActorCritic


def load_policy(path: str | None, obs_size: int, action_size: int) -> ActorCritic:
    policy = ActorCritic(obs_size, action_size)
    if path:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        policy.load_state_dict(checkpoint["model_state_dict"])
    policy.eval()
    return policy


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and record a headless futsal match.")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--team0", default=None, help="optional team 0 checkpoint")
    parser.add_argument("--team1", default=None, help="optional team 1 checkpoint")
    parser.add_argument("--out", default="runs/match.jsonl")
    args = parser.parse_args()
    env = FutsalEnv(GameConfig(match_seconds=args.seconds, seed=args.seed))
    policies = [load_policy(args.team0, env.observation_size, env.ACTION_SIZE),
                load_policy(args.team1, env.observation_size, env.ACTION_SIZE)]
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for _ in range(env.config.max_steps):
            actions = []
            for team in (0, 1):
                team_actions, _, _ = policies[team].act(env.observe_team(team), deterministic=True)
                actions.append(team_actions)
            joined = np.concatenate(actions, axis=0)
            _, rewards, terminated, _ = env.step(joined)
            frame = env.state_dict()
            frame["actions"] = joined.tolist()
            frame["rewards"] = rewards.tolist()
            stream.write(json.dumps(frame, separators=(",", ":")) + "\n")
            if terminated:
                break
    print(json.dumps({"recording": str(path), "score": env.score.tolist(), "steps": env.steps,
                      "elapsed": env.elapsed, "outcome_reward": rewards.tolist()}))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from .env import FutsalEnv, GameConfig
from .ppo import ActorCritic, PPOConfig, generalized_advantage_estimate, ppo_update


def collect_match(env: FutsalEnv, policies: list[ActorCritic]):
    """Collect one full self-play match for both independently parameterised teams."""
    env.reset()
    obs_history = [[], []]
    action_history = [[], []]
    logp_history = [[], []]
    value_history = [[], []]
    for _ in range(env.config.max_steps):
        team_obs = [env.observe_team(0), env.observe_team(1)]
        team_actions = []
        for team in (0, 1):
            actions, logp, values = policies[team].act(team_obs[team])
            team_actions.append(actions)
            obs_history[team].append(team_obs[team])
            action_history[team].append(actions)
            logp_history[team].append(logp)
            value_history[team].append(values)
        _, rewards, terminated, _ = env.step(np.concatenate(team_actions, axis=0))
        if terminated:
            break

    result = []
    for team in (0, 1):
        observations = np.asarray(obs_history[team], dtype=np.float32)
        actions = np.asarray(action_history[team], dtype=np.float32)
        log_probs = np.asarray(logp_history[team], dtype=np.float32)
        values = np.asarray(value_history[team], dtype=np.float32)
        team_rewards = np.zeros_like(values, dtype=np.float32)
        team_rewards[-1, :] = rewards[team]
        advantages, returns = generalized_advantage_estimate(
            team_rewards, values, PPOConfig.gamma, PPOConfig.gae_lambda
        )
        result.append({
            "observations": observations.reshape(-1, observations.shape[-1]),
            "actions": actions.reshape(-1, actions.shape[-1]),
            "log_probs": log_probs.reshape(-1),
            "advantages": advantages.reshape(-1),
            "returns": returns.reshape(-1),
            "outcome_reward": float(rewards[team]),
            "score": env.score.tolist(),
            "steps": env.steps,
        })
    return result


def train(args: argparse.Namespace) -> None:
    if args.device != "cpu":
        raise ValueError("This zero-budget baseline is CPU-only; GPU execution is intentionally disabled.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.threads))

    config = GameConfig(match_seconds=args.seconds, seed=args.seed)
    env = FutsalEnv(config)
    policies = [ActorCritic(env.observation_size, env.ACTION_SIZE) for _ in range(2)]
    optimizers = [torch.optim.Adam(policy.parameters(), lr=args.learning_rate) for policy in policies]
    ppo_cfg = PPOConfig(learning_rate=args.learning_rate)
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "training.jsonl"

    with log_path.open("a", encoding="utf-8") as log:
        for episode in range(1, args.episodes + 1):
            batches = collect_match(env, policies)
            metrics = []
            for team in (0, 1):
                batch = batches[team]
                stats = ppo_update(
                    policies[team], optimizers[team], batch["observations"], batch["actions"],
                    batch["log_probs"], batch["advantages"], batch["returns"], ppo_cfg,
                )
                metrics.append(stats)
                torch.save({
                    "episode": episode,
                    "team": team,
                    "model_state_dict": policies[team].state_dict(),
                    "optimizer_state_dict": optimizers[team].state_dict(),
                    "observation_size": env.observation_size,
                    "action_size": env.ACTION_SIZE,
                    "game_config": config.__dict__,
                    "ppo_config": ppo_cfg.__dict__,
                    "seed": args.seed,
                }, output / f"team{team}.pt")
            record = {
                "episode": episode,
                "score": batches[0]["score"],
                "team0_reward": batches[0]["outcome_reward"],
                "team1_reward": batches[1]["outcome_reward"],
                "steps": batches[0]["steps"],
                "team0_update": metrics[0],
                "team1_update": metrics[1],
            }
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train two independent shared-policy futsal teams on CPU.")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    parser.add_argument("--out", default="checkpoints/futsal")
    args = parser.parse_args()
    if args.episodes < 1 or args.seconds <= 0 or args.threads < 1:
        parser.error("episodes, seconds, and threads must be positive")
    train(args)


if __name__ == "__main__":
    main()

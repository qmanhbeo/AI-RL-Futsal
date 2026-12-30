from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .env import FutsalEnv, GameConfig
from .ppo import ActorCritic, PPOConfig, generalized_advantage_estimate, ppo_update


def atomic_torch_save(payload: dict, destination: Path) -> None:
    """Write a checkpoint beside its destination, then atomically replace it."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent)
    os.close(fd)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def append_log_once(path: Path, record: dict) -> None:
    """Append one episode record and discard a torn final JSONL write on recovery."""
    existing = set()
    if path.exists():
        # A process can die midway through an append, leaving a final fragment
        # without its newline. Remove that fragment before appending, otherwise
        # the next valid JSON object would be concatenated onto the corrupt line.
        with path.open("r+b") as stream:
            content = stream.read()
            if content and not content.endswith(b"\\n"):
                last_newline = content.rfind(b"\\n")
                stream.seek(last_newline + 1)
                stream.truncate()
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                try:
                    existing.add(int(json.loads(line)["episode"]))
                except (ValueError, KeyError, json.JSONDecodeError):
                    continue
    if int(record["episode"]) not in existing:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            os.fsync(stream.fileno())


def collect_match(env: FutsalEnv, policies: list[ActorCritic], ppo_cfg: PPOConfig):
    """Collect one complete match; incomplete matches are never checkpointed."""
    env.reset()
    obs_history = [[], []]
    action_history = [[], []]
    logp_history = [[], []]
    value_history = [[], []]
    rewards = np.zeros(2, dtype=np.float32)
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
    if not env.done:
        raise RuntimeError("match ended without a terminal state; refusing to train on partial data")

    result = []
    for team in (0, 1):
        observations = np.asarray(obs_history[team], dtype=np.float32)
        actions = np.asarray(action_history[team], dtype=np.float32)
        log_probs = np.asarray(logp_history[team], dtype=np.float32)
        values = np.asarray(value_history[team], dtype=np.float32)
        team_rewards = np.zeros_like(values, dtype=np.float32)
        team_rewards[-1, :] = rewards[team]
        advantages, returns = generalized_advantage_estimate(
            team_rewards, values, ppo_cfg.gamma, ppo_cfg.gae_lambda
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
    checkpoint_path = Path(args.resume) if args.resume else output / "training_state.pt"
    start_episode = 1

    # Explicit resume paths must exist; --fresh must not silently mix a new run
    # into an old run directory and its episode-numbered log/snapshots.
    if args.resume and not checkpoint_path.exists():
        raise FileNotFoundError(f"requested resume checkpoint does not exist: {checkpoint_path}")
    if args.fresh and checkpoint_path.exists():
        raise FileExistsError(
            f"{checkpoint_path} already exists; choose a new --out directory for a fresh run "
            "so old logs and snapshots remain intact."
        )

    # Resume automatically from the canonical checkpoint unless --fresh is supplied.
    should_resume = not args.fresh and checkpoint_path.exists()
    if should_resume:
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if saved.get("game_config", {}).get("match_seconds") != args.seconds:
            raise ValueError("match duration differs from checkpoint; resume with the original --seconds")
        if int(saved.get("seed", args.seed)) != args.seed:
            raise ValueError("seed differs from checkpoint; resume with the original --seed")
        saved_ppo = saved.get("ppo_config", {})
        if saved_ppo and float(saved_ppo.get("learning_rate", args.learning_rate)) != float(args.learning_rate):
            raise ValueError("learning rate differs from checkpoint; resume with the original --learning-rate")
        for team in (0, 1):
            policies[team].load_state_dict(saved["policies"][team])
            optimizers[team].load_state_dict(saved["optimizers"][team])
        start_episode = int(saved["episode"]) + 1
        if "numpy_rng_state" in saved:
            np.random.set_state(saved["numpy_rng_state"])
        if "python_rng_state" in saved:
            random.setstate(saved["python_rng_state"])
        if "torch_rng_state" in saved:
            torch.set_rng_state(saved["torch_rng_state"])
        if "env_rng_state" in saved:
            env.rng.bit_generator.state = saved["env_rng_state"]
        # Reconcile the log from the authoritative checkpoint. This repairs the
        # narrow crash window after checkpoint replacement but before JSONL append.
        if saved.get("record"):
            append_log_once(log_path, saved["record"])
        print(f"Resumed after episode {start_episode - 1} from {checkpoint_path}", flush=True)
    elif args.fresh:
        print("Starting a fresh training run.", flush=True)

    deadline = time.monotonic() + args.minutes * 60.0 if args.minutes > 0 else None
    episode = start_episode
    completed = 0
    while completed < args.episodes:
        if deadline is not None and completed > 0 and time.monotonic() >= deadline:
            break

        batches = collect_match(env, policies, ppo_cfg)
        metrics = []
        for team in (0, 1):
            batch = batches[team]
            stats = ppo_update(
                policies[team], optimizers[team], batch["observations"], batch["actions"],
                batch["log_probs"], batch["advantages"], batch["returns"], ppo_cfg,
            )
            metrics.append(stats)

        record = {
            "episode": episode,
            "score": batches[0]["score"],
            "team0_reward": batches[0]["outcome_reward"],
            "team1_reward": batches[1]["outcome_reward"],
            "steps": batches[0]["steps"],
            "team0_update": metrics[0],
            "team1_update": metrics[1],
        }

        # One authoritative checkpoint contains both teams and all optimizer/RNG state.
        state = {
            "episode": episode,
            "policies": [policy.state_dict() for policy in policies],
            "optimizers": [optimizer.state_dict() for optimizer in optimizers],
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "env_rng_state": env.rng.bit_generator.state,
            "seed": args.seed,
            "game_config": config.__dict__,
            "ppo_config": ppo_cfg.__dict__,
            "record": record,
        }
        atomic_torch_save(state, checkpoint_path)

        # Convenience per-team files and historical snapshots are also atomic.
        for team in (0, 1):
            team_checkpoint = {
                "episode": episode,
                "team": team,
                "model_state_dict": policies[team].state_dict(),
                "optimizer_state_dict": optimizers[team].state_dict(),
                "observation_size": env.observation_size,
                "action_size": env.ACTION_SIZE,
                "game_config": config.__dict__,
                "ppo_config": ppo_cfg.__dict__,
                "seed": args.seed,
            }
            atomic_torch_save(team_checkpoint, output / f"team{team}.pt")
            if args.snapshot_every > 0 and episode % args.snapshot_every == 0:
                snapshot_dir = output / "opponents" / f"team{team}"
                atomic_torch_save(team_checkpoint, snapshot_dir / f"episode_{episode:06d}.pt")

        append_log_once(log_path, record)
        print(json.dumps(record), flush=True)
        episode += 1
        completed += 1

    print(json.dumps({
        "run_completed_episodes": completed,
        "last_completed_episode": episode - 1,
        "checkpoint": str(checkpoint_path),
        "time_budget_minutes": args.minutes,
    }), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train two independent shared-policy futsal teams on CPU.")
    parser.add_argument("--episodes", type=int, default=100000, help="maximum episodes this invocation may complete")
    parser.add_argument("--minutes", type=float, default=5.0, help="time budget per invocation; 0 disables the time limit")
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    parser.add_argument("--out", default="checkpoints/futsal")
    parser.add_argument("--resume", default=None, help="optional path to a training_state.pt checkpoint")
    parser.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint and start over")
    parser.add_argument("--snapshot-every", type=int, default=10, help="save frozen opponent snapshots every N episodes; 0 disables")
    args = parser.parse_args()
    if args.episodes < 1 or args.seconds <= 0 or args.threads < 1 or args.snapshot_every < 0 or args.minutes < 0:
        parser.error("episodes, seconds, and threads must be positive; minutes and snapshot-every cannot be negative")
    train(args)


if __name__ == "__main__":
    main()

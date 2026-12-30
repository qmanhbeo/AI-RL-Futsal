from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
import time
from dataclasses import asdict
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
        with open(temporary, "wb") as stream:
            torch.save(payload, stream)
            # Without this, a power loss can leave the renamed file empty.
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _drop_torn_tail(path: Path) -> None:
    """Remove a final JSONL fragment that was cut off before its newline."""
    with path.open("r+b") as stream:
        content = stream.read()
        if content and not content.endswith(b"\n"):
            stream.truncate(content.rfind(b"\n") + 1)


def _record_episode(line: str) -> int | None:
    try:
        return int(json.loads(line)["episode"])
    except (ValueError, KeyError, TypeError):
        return None


def append_log_once(path: Path, record: dict) -> None:
    """Append one episode record unless that episode is already logged."""
    existing: set[int | None] = set()
    if path.exists():
        _drop_torn_tail(path)
        with path.open("r", encoding="utf-8") as stream:
            existing = {_record_episode(line) for line in stream}
    if int(record["episode"]) not in existing:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
            stream.flush()
            os.fsync(stream.fileno())


def reconcile_log(path: Path, record: dict) -> None:
    """Make the log agree with the authoritative checkpoint's last record.

    A missing record is appended. Records from episodes after the checkpoint
    (for example when an older checkpoint was restored from a backup) are moved
    to a sidecar file: left in place, they would suppress the retrained episodes.
    """
    if path.exists():
        _drop_torn_tail(path)
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        ahead = [line for line in lines if (_record_episode(line) or 0) > int(record["episode"])]
        if ahead:
            with path.with_name(path.stem + ".discarded.jsonl").open("a", encoding="utf-8") as stream:
                stream.writelines(ahead)
                stream.flush()
                os.fsync(stream.fileno())
            temporary = path.with_name(path.name + ".tmp")
            temporary.write_text("".join(line for line in lines if line not in ahead), encoding="utf-8")
            os.replace(temporary, path)
    append_log_once(path, record)


def check_config_matches(saved: dict, current: dict, label: str) -> None:
    """Refuse to continue a run under different physics or hyperparameters."""
    changed = {key: (saved[key], current[key]) for key in saved.keys() & current.keys() if saved[key] != current[key]}
    if changed:
        details = ", ".join(f"{key}: checkpoint={old!r}, now={new!r}" for key, (old, new) in sorted(changed.items()))
        raise ValueError(f"{label} differs from checkpoint; resume with the original settings ({details})")


def export_team_checkpoints(output: Path, state: dict, env: FutsalEnv, snapshot_every: int) -> None:
    """Write per-team files and any due historical snapshot from a full state."""
    episode = state["episode"]
    for team in (0, 1):
        team_checkpoint = {
            "episode": episode,
            "team": team,
            "model_state_dict": state["policies"][team],
            "optimizer_state_dict": state["optimizers"][team],
            "observation_size": env.observation_size,
            "action_size": env.ACTION_SIZE,
            "game_config": state["game_config"],
            "ppo_config": state["ppo_config"],
            "seed": state["seed"],
        }
        atomic_torch_save(team_checkpoint, output / f"team{team}.pt")
        if snapshot_every > 0 and episode % snapshot_every == 0:
            atomic_torch_save(team_checkpoint, output / "opponents" / f"team{team}" / f"episode_{episode:06d}.pt")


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
    checkpoint_path = output / "training_state.pt"
    source_path = Path(args.resume) if args.resume else checkpoint_path
    start_episode = 1

    if args.fresh and args.resume:
        raise ValueError("--fresh and --resume contradict each other; choose one")
    if args.resume and not source_path.exists():
        raise FileNotFoundError(f"requested resume checkpoint does not exist: {source_path}")
    if args.fresh and checkpoint_path.exists():
        raise FileExistsError(
            f"{checkpoint_path} already exists; choose a new --out directory for a fresh run "
            "so old logs and snapshots remain intact."
        )
    # Branching from another run's checkpoint writes only to --out. The source
    # is never overwritten, and an existing run in --out is never replaced.
    branching = source_path.resolve() != checkpoint_path.resolve()
    if branching and checkpoint_path.exists():
        raise FileExistsError(f"{checkpoint_path} already exists; choose a new --out directory to branch into")
    if not checkpoint_path.exists() and (log_path.exists() or (output / "opponents").exists()):
        raise FileExistsError(
            f"{output} holds a log or snapshots but no training_state.pt; restore the checkpoint "
            "or choose a new --out directory instead of mixing two runs."
        )

    def snapshot_state(episode: int, record: dict | None) -> dict:
        # One authoritative checkpoint contains both teams and all optimizer/RNG state.
        return {
            "episode": episode,
            "policies": [policy.state_dict() for policy in policies],
            "optimizers": [optimizer.state_dict() for optimizer in optimizers],
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "env_rng_state": env.rng.bit_generator.state,
            "seed": args.seed,
            "game_config": asdict(config),
            "ppo_config": asdict(ppo_cfg),
            "record": record,
        }

    # Resume automatically from the canonical checkpoint unless --fresh is supplied.
    if source_path.exists():
        saved = torch.load(source_path, map_location="cpu", weights_only=False)
        if int(saved.get("seed", args.seed)) != args.seed:
            raise ValueError("seed differs from checkpoint; resume with the original --seed")
        check_config_matches(saved.get("game_config", {}), asdict(config), "game configuration")
        check_config_matches(saved.get("ppo_config", {}), asdict(ppo_cfg), "PPO configuration")
        for team in (0, 1):
            policies[team].load_state_dict(saved["policies"][team])
            optimizers[team].load_state_dict(saved["optimizers"][team])
        start_episode = int(saved["episode"]) + 1
        np.random.set_state(saved["numpy_rng_state"])
        random.setstate(saved["python_rng_state"])
        torch.set_rng_state(saved["torch_rng_state"])
        env.rng.bit_generator.state = saved["env_rng_state"]
        if branching:
            atomic_torch_save(saved, checkpoint_path)
        # The checkpoint is written first, so a crash can leave the log or the
        # exported team files and snapshots one episode behind. Repair them.
        if saved.get("record"):
            reconcile_log(log_path, saved["record"])
        export_team_checkpoints(output, saved, env, args.snapshot_every)
        print(f"Resumed after episode {start_episode - 1} from {source_path}", flush=True)
    else:
        # Keep the untrained policies: they are the baseline for any claim of improvement.
        initial = snapshot_state(0, None)
        atomic_torch_save(initial, checkpoint_path)
        export_team_checkpoints(output, initial, env, args.snapshot_every)
        print("Starting a new training run.", flush=True)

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

        state = snapshot_state(episode, record)
        atomic_torch_save(state, checkpoint_path)
        export_team_checkpoints(output, state, env, args.snapshot_every)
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
    parser.add_argument("--resume", default=None, help="training_state.pt to continue from; if outside --out, branches into --out")
    parser.add_argument("--fresh", action="store_true", help="require a new run; fails if --out already holds one")
    parser.add_argument("--snapshot-every", type=int, default=10, help="save frozen opponent snapshots every N episodes; 0 disables")
    args = parser.parse_args()
    if args.episodes < 1 or args.seconds <= 0 or args.threads < 1 or args.snapshot_every < 0 or args.minutes < 0:
        parser.error("episodes, seconds, and threads must be positive; minutes and snapshot-every cannot be negative")
    train(args)


if __name__ == "__main__":
    main()

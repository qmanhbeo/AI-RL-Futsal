from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from .env import BatchFutsalEnv, GameConfig
from .ppo import PPOConfig, TeamPolicy, generalized_advantage_estimate, load_policy, ppo_update


def code_version() -> str | None:
    """Git commit of the running code, marked -dirty if it has local edits."""
    try:
        return subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=12"], cwd=Path(__file__).parent,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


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


# Settings a new curriculum stage may change when it branches from an earlier run.
MATCH_FORMAT = {"reward", "match_seconds", "golden_goal", "random_start", "chance_fraction"}
# A branch may also resize the sprint reserve, so stamina stays in proportion to a
# new match length. Nothing else about the physics may change.
BRANCHABLE = MATCH_FORMAT | {"reserve_distance"}


def check_config_matches(saved: dict, current: dict, label: str, allowed: set[str] = frozenset()) -> None:
    """Refuse to continue a run under different physics or hyperparameters."""
    # A setting present on only one side counts as changed: a checkpoint from
    # before a setting existed was trained without it.
    missing = "<absent>"
    changed = {key: (saved.get(key, missing), current.get(key, missing)) for key in (saved.keys() | current.keys()) - allowed
               if saved.get(key, missing) != current.get(key, missing)}
    if changed:
        details = ", ".join(f"{key}: checkpoint={old!r}, now={new!r}" for key, (old, new) in sorted(changed.items()))
        raise ValueError(f"{label} differs from checkpoint; resume with the original settings ({details})")


def export_team_checkpoints(output: Path, state: dict, env: BatchFutsalEnv, snapshot_every: int) -> None:
    """Write per-team files and any due historical snapshot from a full state."""
    episode = state["episode"]
    for team in (0, 1):
        team_checkpoint = {
            "episode": episode,
            "team": team,
            "model_state_dict": state["policies"][team],
            "optimizer_state_dict": state["optimizers"][team],
            "observation_size": env.OBSERVATION_SIZE,
            "action_size": env.ACTION_SIZE,
            **{key: state["train_config"][key] for key in ("hidden_size", "networks", "min_log_std")},
            "game_config": state["game_config"],
            "ppo_config": state["ppo_config"],
            "seed": state["seed"],
            "train_seconds": state["train_seconds"],
            "matches": state["matches"],
            "code_version": state["code_version"],
        }
        atomic_torch_save(team_checkpoint, output / f"team{team}.pt")
        if snapshot_every > 0 and episode % snapshot_every == 0:
            atomic_torch_save(team_checkpoint, output / "opponents" / f"team{team}" / f"episode_{episode:06d}.pt")


def historical_snapshots(output: Path, team: int, before: int) -> list[Path]:
    paths = sorted((output / "opponents" / f"team{team}").glob("episode_*.pt"))
    return [path for path in paths if int(path.stem.split("_")[1]) < before]


def collect_matches(
    env: BatchFutsalEnv,
    policies: list[TeamPolicy],
    frozen: list[TeamPolicy | None],
    historical_matches: int,
    ppo_cfg: PPOConfig,
) -> tuple[list[dict], dict]:
    """Play a batch of complete matches and return each team's training samples.

    The last 2 * historical_matches matches pit one live team against a frozen
    past version of the other; only the live side's samples are returned.
    """
    env.reset()
    n = env.n
    controls = np.ones((2, n), dtype=bool)  # which matches each live team plays in
    if historical_matches:
        controls[1, n - 2 * historical_matches:n - historical_matches] = False
        controls[0, n - historical_matches:] = False
    history: list[dict[str, list]] = [{k: [] for k in ("obs", "act", "logp", "value")} for _ in range(2)]
    alive, rewards = [], []
    kicks = 0
    while not env.done.all():
        observations = env.observe()
        actions = np.zeros((n, 6, env.ACTION_SIZE), dtype=np.float32)
        for team in (0, 1):
            ours = slice(3 * team, 3 * team + 3)
            obs = observations[:, ours]
            act, logp, value = policies[team].act(obs)
            for key, item in zip(("obs", "act", "logp", "value"), (obs, act, logp, value)):
                history[team][key].append(item)
            actions[:, ours] = act
            if not controls[team].all():
                actions[~controls[team], ours] = frozen[team].act(obs[~controls[team]])[0]
        alive.append(~env.done)
        reward, _ = env.step(actions)
        rewards.append(reward)
        kicks += int(np.sum((env.kicker >= 0) & alive[-1]))

    mask = np.stack(alive)  # [time, match]
    reward = np.stack(rewards)
    batches = []
    for team in (0, 1):
        data = {key: np.stack(items) for key, items in history[team].items()}
        values = data["value"] * mask[..., None]  # no value beyond a match's end
        team_rewards = np.repeat(reward[:, :, team, None], 3, axis=2)
        shape = (len(mask), -1)
        advantages, returns = generalized_advantage_estimate(
            team_rewards.reshape(shape), values.reshape(shape), ppo_cfg.gamma, ppo_cfg.gae_lambda
        )
        use = mask & controls[team]
        batches.append({
            "observations": data["obs"][use].reshape(-1, env.OBSERVATION_SIZE),
            "actions": data["act"][use].reshape(-1, env.ACTION_SIZE),
            "log_probs": data["logp"][use].reshape(-1),
            "advantages": advantages.reshape(values.shape)[use].reshape(-1),
            "returns": returns.reshape(values.shape)[use].reshape(-1),
            "players": np.tile(np.arange(3), int(use.sum())),
        })
    result = np.sign(env.score[:, 0] - env.score[:, 1])
    live = controls.all(axis=0)

    def summary(matches: np.ndarray, sign: int = 1) -> dict:
        r = result[matches] * sign
        return {"win": int(np.sum(r > 0)), "draw": int(np.sum(r == 0)), "loss": int(np.sum(r < 0))}

    metrics = {
        "matches": n,
        "goals": int(env.score.sum()),
        "kicks_per_match": kicks / n,
        "mean_match_seconds": float(mask.sum(axis=0).mean() * env.config.dt),
        "team0_vs_team1": summary(live),
    }
    if historical_matches:
        metrics["team0_vs_past_team1"] = summary(~controls[1])
        metrics["team1_vs_past_team0"] = summary(~controls[0], sign=-1)
    return batches, metrics


def update_team(policy: TeamPolicy, optimizers: list[torch.optim.Optimizer], batch: dict, config: PPOConfig) -> dict:
    """Update each network on its own players' samples only.

    Minibatches shrink with the number of networks, so a network takes the same
    number of gradient steps whether it controls one player or three.
    """
    nets = len(policy.players)
    config = replace(config, minibatch_size=max(1, config.minibatch_size // nets))
    stats = []
    for i, (net, optimizer) in enumerate(zip(policy.players, optimizers)):
        mine = batch["players"] % nets == i
        stats.append(ppo_update(net, optimizer, *(batch[key][mine] for key in (
            "observations", "actions", "log_probs", "advantages", "returns")), config))
    combined = {key: float(np.mean([s[key] for s in stats])) for key in stats[0]}
    combined["samples"] = float(len(batch["players"]))
    if nets > 1:
        combined["player_entropy"] = [s["entropy"] for s in stats]
    return combined


def train(args: argparse.Namespace) -> None:
    if args.device != "cpu":
        raise ValueError("This zero-budget baseline is CPU-only; GPU execution is intentionally disabled.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.threads))

    config = GameConfig(match_seconds=args.seconds, seed=args.seed,
                        golden_goal=args.golden_goal, reward=args.reward, random_start=args.random_start,
                        chance_fraction=args.chance_fraction, stamina_model=getattr(args, "stamina_model", "reserve"),
                        movement=getattr(args, "movement", "target"),
                        reserve_distance=getattr(args, "reserve_distance", GameConfig.reserve_distance))
    env = BatchFutsalEnv(args.matches_per_update, config)
    version = code_version()
    historical_matches = int(args.matches_per_update * args.historical_fraction / 2)
    policies = [TeamPolicy(env.OBSERVATION_SIZE, env.ACTION_SIZE, args.hidden_size, args.networks, args.min_log_std)
                for _ in range(2)]
    optimizers = [[torch.optim.Adam(net.parameters(), lr=args.learning_rate) for net in policy.players]
                  for policy in policies]
    ppo_cfg = PPOConfig(learning_rate=args.learning_rate, minibatch_size=args.minibatch_size,
                        entropy_coefficient=args.entropy_coefficient, gamma=args.gamma)
    train_config = {"hidden_size": args.hidden_size, "networks": args.networks, "min_log_std": args.min_log_std, "matches_per_update": args.matches_per_update, "historical_fraction": args.historical_fraction,
                    "snapshot_every": args.snapshot_every}
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "training.jsonl"
    checkpoint_path = output / "training_state.pt"
    source_path = Path(args.resume) if args.resume else checkpoint_path
    start_episode = 1
    train_seconds = 0.0  # time spent training, summed over all invocations
    matches = 0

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
            "optimizers": [[optimizer.state_dict() for optimizer in team] for team in optimizers],
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "env_rng_states": [rng.bit_generator.state for rng in env.rngs],
            "train_config": train_config,
            "code_version": version,
            "train_seconds": train_seconds,
            "matches": matches,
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
        check_config_matches(saved.get("game_config", {}), asdict(config), "game configuration",
                             BRANCHABLE if branching else frozenset())
        if "env_rng_states" not in saved:
            raise ValueError("checkpoint predates the batched simulator and its physics fixes; start a new run")
        check_config_matches(saved["train_config"], train_config, "training configuration",
                             set(train_config) - {"hidden_size", "networks", "min_log_std"} if branching else frozenset())
        check_config_matches(saved.get("ppo_config", {}), asdict(ppo_cfg), "PPO configuration",
                             {"gamma"} if branching else frozenset())
        for team in (0, 1):
            policies[team].load_state_dict(saved["policies"][team])
            for optimizer, optimizer_state in zip(optimizers[team], saved["optimizers"][team], strict=True):
                optimizer.load_state_dict(optimizer_state)
        start_episode = int(saved["episode"]) + 1
        np.random.set_state(saved["numpy_rng_state"])
        random.setstate(saved["python_rng_state"])
        torch.set_rng_state(saved["torch_rng_state"])
        if len(saved["env_rng_states"]) == env.n:
            for rng, rng_state in zip(env.rngs, saved["env_rng_states"]):
                rng.bit_generator.state = rng_state
        else:  # only possible when branching to another batch size
            env.rngs = [np.random.default_rng([args.seed, start_episode, i]) for i in range(env.n)]
        train_seconds, matches = saved["train_seconds"], saved["matches"]
        if branching:
            for team in (0, 1):  # carry the opponent pool into the new stage
                for path in historical_snapshots(source_path.parent, team, start_episode):
                    destination = output / "opponents" / f"team{team}" / path.name
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, destination)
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

        started = time.monotonic()
        # Opponents are drawn from every saved stage, so a team cannot win by
        # exploiting only its current rival. The files on disk are authoritative.
        frozen: list[TeamPolicy | None] = [None, None]
        pool = [historical_snapshots(output, team, episode) for team in (0, 1)]
        past = historical_matches if all(pool) else 0
        opponents = []
        if past:
            for team in (0, 1):
                path = pool[team][np.random.randint(len(pool[team]))]
                frozen[team] = load_policy(path)
                opponents.append(int(path.stem.split("_")[1]))
        batches, metrics = collect_matches(env, policies, frozen, past, ppo_cfg)
        updates = [
            update_team(policies[team], optimizers[team], batches[team], ppo_cfg)
            for team in (0, 1)
        ]
        matches += env.n
        train_seconds += time.monotonic() - started
        record = {
            "episode": episode,
            "total_matches": matches,
            "train_seconds": round(train_seconds, 2),
            **metrics,
            "past_opponents": opponents,
            "team0_update": updates[0],
            "team1_update": updates[1],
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
    parser.add_argument("--episodes", type=int, default=100000, help="maximum episodes (match batches, one update each) this invocation may complete")
    parser.add_argument("--minutes", type=float, default=5.0, help="time budget per invocation; 0 disables the time limit")
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--matches-per-update", type=int, default=256, help="complete matches played per episode")
    parser.add_argument("--historical-fraction", type=float, default=0.25,
                        help="share of matches played against frozen past opponents")
    parser.add_argument("--reward", choices=["result", "goals"], default="result",
                        help="pay for the match result, or for each goal scored and conceded")
    parser.add_argument("--stamina-model", choices=["reserve", "pace"], default="reserve",
                        help="reserve: sprint reserve above critical speed; pace: the model of commit c7cfb69")
    parser.add_argument("--movement", choices=["target", "push"], default="target",
                        help="target: the input chooses a pace; push: the control of commit c7cfb69")
    parser.add_argument("--reserve-distance", type=float, default=GameConfig.reserve_distance,
                        help="metres of the sprint reserve above critical speed; a branch may change it")
    parser.add_argument("--golden-goal", action="store_true", help="training matches end at the first goal")
    parser.add_argument("--random-start", action="store_true", help="start training matches from random positions")
    parser.add_argument("--chance-fraction", type=float, default=0.0,
                        help="share of random starts with a player on the ball near the goal they attack")
    parser.add_argument("--networks", type=int, choices=[1, 3], default=1,
                        help="networks per team: 1 shared by its players, or 3 for one each")
    parser.add_argument("--min-log-std", type=float, default=-3.0, help="floor on action randomness")
    parser.add_argument("--gamma", type=float, default=0.995, help="discount per 0.1 s step")
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--minibatch-size", type=int, default=4096)
    parser.add_argument("--entropy-coefficient", type=float, default=0.001)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    parser.add_argument("--out", default="checkpoints/futsal")
    parser.add_argument("--resume", default=None, help="training_state.pt to continue from; if outside --out, branches into --out")
    parser.add_argument("--fresh", action="store_true", help="require a new run; fails if --out already holds one")
    parser.add_argument("--snapshot-every", type=int, default=10, help="save frozen opponent snapshots every N episodes; 0 disables")
    args = parser.parse_args()
    if args.episodes < 1 or args.seconds <= 0 or args.threads < 1 or args.snapshot_every < 0 or args.minutes < 0:
        parser.error("episodes, seconds, and threads must be positive; minutes and snapshot-every cannot be negative")
    if args.matches_per_update < 1 or args.minibatch_size < 1 or not 0 <= args.historical_fraction <= 1:
        parser.error("batch sizes must be positive and historical-fraction must be within [0, 1]")
    train(args)


if __name__ == "__main__":
    main()

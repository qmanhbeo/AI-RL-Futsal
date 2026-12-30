from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .env import BatchFutsalEnv, GameConfig
from .ppo import ActorCritic, load_policy


def play_matches(
    policies: Sequence[ActorCritic],
    seeds: Sequence[int],
    config: GameConfig,
    deterministic: bool = False,
    record: bool | Sequence[int] = False,
) -> tuple[BatchFutsalEnv, dict, list[list[dict]]]:
    """Play one match per seed between frozen policies.

    Players sample from their policy, as in training, unless deterministic.
    The sampling is seeded too, so identical arguments replay identical matches.
    record may name seeds, to keep replays of only those matches from a batch.
    """
    torch.manual_seed(int(seeds[0]))
    env = BatchFutsalEnv(len(seeds), config)
    env.reset(seeds)
    kept = [m for m, seed in enumerate(seeds) if record is True or (record and seed in record)]
    frames: dict[int, list[dict]] = {m: [env.state_dict(m)] for m in kept}
    kicks = np.zeros((env.n, 6), dtype=int)
    passes = np.zeros((env.n, 2), dtype=int)
    turnovers = np.zeros((env.n, 2), dtype=int)
    last_kicker = np.full(env.n, -1)
    while not env.done.all():
        observations = env.observe()
        actions = np.concatenate(
            [policies[team].act(observations[:, 3 * team:3 * team + 3], deterministic)[0] for team in (0, 1)], axis=1
        )
        live = ~env.done
        before = env.score.sum(axis=1)
        env.step(actions)
        for m in np.flatnonzero(live & (env.kicker >= 0)):
            who, previous = env.kicker[m], last_kicker[m]
            kicks[m, who] += 1
            if previous >= 0 and previous != who:
                # Diagnostics only: consecutive kicks by team-mates, or by rivals.
                (passes if previous // 3 == who // 3 else turnovers)[m, previous // 3] += 1
            last_kicker[m] = who
        last_kicker[env.score.sum(axis=1) > before] = -1
        for m in kept:
            if live[m]:
                # The controls each player chose, in its own attacking frame.
                frames[m].append({**env.state_dict(m), "actions": np.round(actions[m], 3).tolist()})
    stats = {"kicks": kicks, "teammate_transfers": passes, "turnovers": turnovers}
    return env, stats, list(frames.values())


def summarise(env: BatchFutsalEnv, stats: dict) -> dict:
    margin = env.score[:, 0] - env.score[:, 1]
    return {
        "matches": env.n,
        "wins": [int(np.sum(margin > 0)), int(np.sum(margin < 0))],
        "draws": int(np.sum(margin == 0)),
        "mean_goals": env.score.mean(axis=0).tolist(),
        "mean_kicks": [float(stats["kicks"][:, :3].sum(1).mean()), float(stats["kicks"][:, 3:].sum(1).mean())],
        "mean_teammate_transfers": stats["teammate_transfers"].mean(axis=0).tolist(),
        "mean_turnovers": stats["turnovers"].mean(axis=0).tolist(),
        "mean_final_stamina": [float(env.stamina[:, :3].mean()), float(env.stamina[:, 3:].mean())],
    }


def write_json(path: str, result: dict) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate two frozen futsal checkpoints on fixed seeds.")
    parser.add_argument("--team0", required=True)
    parser.add_argument("--team1", required=True)
    parser.add_argument("--matches", type=int, default=100)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--deterministic", action="store_true", help="use mean actions instead of sampling")
    parser.add_argument("--out", default="runs/evaluation.json")
    args = parser.parse_args()
    if args.matches < 1 or args.seconds <= 0:
        parser.error("matches and seconds must be positive")
    seeds = range(args.seed, args.seed + args.matches)
    env, stats, _ = play_matches(
        [load_policy(args.team0), load_policy(args.team1)], seeds,
        GameConfig(match_seconds=args.seconds), args.deterministic,
    )
    result = {"team0_checkpoint": args.team0, "team1_checkpoint": args.team1, "seconds": args.seconds,
              "deterministic": args.deterministic, **summarise(env, stats)}
    print(json.dumps(result), flush=True)
    result["outcomes"] = [{"seed": seed, "score": score} for seed, score in zip(seeds, env.score.tolist())]
    write_json(args.out, result)


if __name__ == "__main__":
    main()

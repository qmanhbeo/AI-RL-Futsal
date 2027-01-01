from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from .env import BatchFutsalEnv, GameConfig
from .evaluate import play_matches
from .ppo import TeamPolicy, load_policy


def checkpoint_identity(path: str | None) -> dict:
    """Identify the exact weights behind a replay."""
    if path is None:
        return {"path": None, "note": "untrained random initialisation"}
    data = torch.load(path, map_location="cpu", weights_only=False)
    return {"path": path, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "episode": data["episode"], "team": data["team"],
            "train_seconds": data["train_seconds"], "training_matches": data["matches"],
            "code_version": data["code_version"]}


def write_replay(path: str | Path, frames: list[dict], config: GameConfig, seed: int, teams: list[dict], **extra) -> None:
    """Write a header line (provenance) followed by one physical state per tick."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"type": "header", "seed": seed, "config": asdict(config), "teams": teams, **extra}
    with path.open("w", encoding="utf-8") as stream:
        for row in [header, *frames]:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Play and record one headless futsal match.")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--team0", default=None, help="optional team 0 checkpoint")
    parser.add_argument("--team1", default=None, help="optional team 1 checkpoint")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--out", default="runs/match.jsonl")
    parser.add_argument("--reserve-distance", type=float, default=GameConfig.reserve_distance,
                        help="the sprint reserve the checkpoints were trained with (12 for 30-second matches)")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    paths = [args.team0, args.team1]
    policies = [load_policy(path) if path else TeamPolicy(BatchFutsalEnv.OBSERVATION_SIZE) for path in paths]
    config = GameConfig(match_seconds=args.seconds, reserve_distance=args.reserve_distance)
    env, _, frames = play_matches(policies, [args.seed], config, args.deterministic, record=True)
    write_replay(args.out, frames[0], config, args.seed, [checkpoint_identity(path) for path in paths],
                 deterministic=args.deterministic)
    print(json.dumps({"recording": args.out, "score": env.score[0].tolist(), "steps": env.steps}))


if __name__ == "__main__":
    main()

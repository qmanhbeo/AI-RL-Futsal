"""Has learning settled? Compare snapshots of one run that are a fixed training time apart."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .env import GameConfig
from .evaluate import play_matches, summarise, write_json
from .ppo import load_policy


def points(result: dict, team: int) -> float:
    """Share of points: a win counts 1 and a draw 0.5."""
    return (result["wins"][team] + 0.5 * result["draws"]) / result["matches"]


def compare(root: Path, old: str, new: str, seeds: range, config: GameConfig) -> list[float]:
    """Each team's gain in points against the same old opponent, from old to new."""
    policy = {(team, name): load_policy(root / f"team{team}" / name) for team in (0, 1) for name in (old, new)}

    def play(first: str, second: str) -> dict:
        env, stats, _ = play_matches([policy[0, first], policy[1, second]], seeds, config)
        return summarise(env, stats)

    baseline = play(old, old)
    return [points(play(new, old), 0) - points(baseline, 0), points(play(old, new), 1) - points(baseline, 1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--gap", type=float, default=30.0, help="training minutes between compared snapshots")
    parser.add_argument("--matches", type=int, default=200)
    parser.add_argument("--threshold", type=float, default=0.05, help="smallest gain in points that counts as improving")
    parser.add_argument("--seed", type=int, default=60000)
    parser.add_argument("--out")
    args = parser.parse_args()
    root = args.run / "opponents"
    minutes = {path.name: torch.load(path, map_location="cpu", weights_only=False)["train_seconds"] / 60
               for path in sorted((root / "team0").glob("episode_*.pt"))}
    checkpoints, target = [], max(minutes.values())
    while target >= 0:
        checkpoints.insert(0, min(minutes, key=lambda name: abs(minutes[name] - target)))
        target -= args.gap
    seeds = range(args.seed, args.seed + args.matches)
    steps = []
    for old, new in zip(checkpoints, checkpoints[1:]):
        gains = compare(root, old, new, seeds, GameConfig())
        steps.append({"from_minutes": round(minutes[old], 1), "to_minutes": round(minutes[new], 1), "old": old, "new": new,
                      "gain": [round(g, 3) for g in gains], "improving": max(gains) > args.threshold})
        print(json.dumps(steps[-1]), flush=True)
    settled = len(steps) >= 2 and not any(step["improving"] for step in steps[-2:])
    print(json.dumps({"settled": settled}))
    if args.out:
        write_json(args.out, {"run": str(args.run), "matches": args.matches, "threshold": args.threshold,
                              "steps": steps, "settled": settled})


if __name__ == "__main__":
    main()

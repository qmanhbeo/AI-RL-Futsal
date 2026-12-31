"""Cross-era evaluation: every chosen snapshot of a run against every other."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .env import GameConfig
from .evaluate import play_matches, summarise, write_json
from .ppo import load_policy


def main() -> None:
    parser = argparse.ArgumentParser(description="Play frozen snapshots of team 0 against frozen snapshots of team 1.")
    parser.add_argument("--run", required=True, help="training output directory")
    parser.add_argument("--episodes", type=int, nargs="+", required=True, help="snapshot episodes to compare")
    parser.add_argument("--matches", type=int, default=100)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=5000)
    parser.add_argument("--out", default="runs/ladder.json")
    args = parser.parse_args()
    root = Path(args.run) / "opponents"
    teams = [{e: load_policy(root / f"team{t}" / f"episode_{e:06d}.pt") for e in args.episodes} for t in (0, 1)]
    config = GameConfig(match_seconds=args.seconds)
    seeds = range(args.seed, args.seed + args.matches)
    results = []
    for a in args.episodes:
        for b in args.episodes:
            env, stats, _ = play_matches([teams[0][a], teams[1][b]], seeds, config)
            results.append({"team0_episode": a, "team1_episode": b, **summarise(env, stats)})
            print(json.dumps(results[-1]), flush=True)
    write_json(args.out, {"run": args.run, "first_seed": args.seed, "seconds": args.seconds, "results": results})


if __name__ == "__main__":
    main()

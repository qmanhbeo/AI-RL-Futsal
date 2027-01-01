"""Is a run still improving? Play its newest team against its own older snapshots.

Both colours: newest team 0 against old team 1 and old team 0 against newest team 1,
in 30-second or any matches, with the run's own physics settings. A result near
50% against a snapshot from half an hour earlier means learning has levelled off.

  python experiments/progress_check.py --run RUN/stage4-30s --episodes 1600 2000 --seconds 30 --reserve-distance 12
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from futsal_sim.env import GameConfig
from futsal_sim.evaluate import play_matches
from futsal_sim.ppo import load_policy


def points(scores: np.ndarray, side: int) -> float:
    """Share of points (win 1, draw 0.5) for the team on `side`."""
    diff = (scores[:, 0] - scores[:, 1]) * (1 if side == 0 else -1)
    return float(((diff > 0) + 0.5 * (diff == 0)).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+", required=True)
    parser.add_argument("--matches", type=int, default=200)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--reserve-distance", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=30000)
    args = parser.parse_args()
    config = GameConfig(match_seconds=args.seconds, reserve_distance=args.reserve_distance)
    new = [load_policy(args.run / f"team{t}.pt") for t in (0, 1)]
    seeds = list(range(args.seed, args.seed + args.matches))
    out = {}
    for episode in args.episodes:
        old = [load_policy(args.run / "opponents" / f"team{t}" / f"episode_{episode:06d}.pt") for t in (0, 1)]
        a, _, _ = play_matches([new[0], old[1]], seeds, config)
        b, _, _ = play_matches([old[0], new[1]], seeds, config)
        out[episode] = {"newest_team0_points": round(points(a.score, 0), 3), "newest_team1_points": round(points(b.score, 1), 3),
                        "goals_per_match": round(float((a.score.sum() + b.score.sum()) / (2 * len(seeds))), 2)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

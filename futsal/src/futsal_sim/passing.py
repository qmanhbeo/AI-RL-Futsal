"""Do players aim kicks at team-mates, more than chance would explain? Diagnostics only."""

from __future__ import annotations

import argparse
import json

import numpy as np

from .env import GameConfig
from .evaluate import play_matches, write_json
from .ppo import load_policy


def kick_table(matches: list[list[dict]]) -> dict[int, np.ndarray]:
    """For each player: rows of kick origin(2), direction(2) and both team-mates' positions(4)."""
    rows: dict[int, list] = {i: [] for i in range(6)}
    for frames in matches:
        for f in frames:
            i = f["kicker"]
            if i < 0:
                continue
            velocity = np.array(f["ball_velocity"][:2])
            mates = [f["player_positions"][j] for j in range(i // 3 * 3, i // 3 * 3 + 3) if j != i]
            rows[i].append([*f["ball_position"][:2], *(velocity / max(1e-6, np.linalg.norm(velocity))), *mates[0], *mates[1]])
    return {i: np.array(r) for i, r in rows.items()}


def aimed(origin: np.ndarray, direction: np.ndarray, mates: np.ndarray, width: float = 1.0, nearest: float = 2.0) -> np.ndarray:
    """Whether each kick's line passes within width of a team-mate who is at least `nearest` away."""
    hit = np.zeros(len(origin), dtype=bool)
    for k in (0, 2):
        offset = mates[:, k:k + 2] - origin
        along = np.einsum("ij,ij->i", offset, direction)
        across = np.abs(offset[:, 0] * direction[:, 1] - offset[:, 1] * direction[:, 0])
        hit |= (along > nearest) & (across < width)
    return hit


def score_player(rows: np.ndarray, neighbours: int = 30, seed: int = 0) -> dict:
    """Compare real team-mate positions with those from similar kicks.

    Each kick is re-scored using team-mates' positions from other kicks the same
    player made from nearly the same spot. Habitual shapes and favourite angles
    survive that swap; reacting to where a team-mate is right now does not.
    """
    origin, direction, mates = rows[:, :2], rows[:, 2:4], rows[:, 4:]
    actual = aimed(origin, direction, mates)
    distance = np.linalg.norm(origin[:, None] - origin[None], axis=2)
    np.fill_diagonal(distance, np.inf)
    pool = np.argsort(distance, axis=1)[:, :neighbours]
    rng = np.random.default_rng(seed)
    chance = np.array([aimed(origin, direction, mates[pool[np.arange(len(rows)), rng.integers(0, pool.shape[1], len(rows))]]).mean()
                       for _ in range(400)])
    return {"kicks": len(rows), "aimed_at_team_mate": float(actual.mean()), "expected_by_chance": float(chance.mean()),
            "z": float((actual.mean() - chance.mean()) / max(1e-9, chance.std()))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team0", required=True)
    parser.add_argument("--team1", required=True)
    parser.add_argument("--matches", type=int, default=100)
    parser.add_argument("--seed", type=int, default=75000)
    parser.add_argument("--out")
    args = parser.parse_args()
    _, _, matches = play_matches([load_policy(args.team0), load_policy(args.team1)],
                                 range(args.seed, args.seed + args.matches), GameConfig(), record=True)
    result = {f"team{i // 3}.{i % 3 + 1}": score_player(rows) for i, rows in kick_table(matches).items() if len(rows) > 60}
    for name, row in result.items():
        print(name, json.dumps({k: round(v, 3) for k, v in row.items()}))
    if args.out:
        write_json(args.out, {"team0": args.team0, "team1": args.team1, "players": result})


if __name__ == "__main__":
    main()

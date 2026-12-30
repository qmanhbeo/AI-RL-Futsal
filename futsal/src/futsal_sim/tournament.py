"""Series between frozen teams. Seeds are fixed before play, so results cannot be hand-picked."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .env import GameConfig
from .evaluate import play_matches, write_json
from .highlights import goal_events
from .match import checkpoint_identity, write_replay
from .ppo import load_policy


def play_series(name: str, home: tuple[str, str], away: tuple[str, str], first_seed: int, best_of: int,
                seconds: float, out: Path) -> dict:
    """Play until one side has a majority of wins. Drawn games are recorded and replayed on the next seed."""
    config = GameConfig(match_seconds=seconds)
    policies = [load_policy(home[1]), load_policy(away[1])]
    teams = [{"name": side[0], **checkpoint_identity(side[1])} for side in (home, away)]
    wins, games, seed = [0, 0], [], first_seed
    while max(wins) <= best_of // 2:
        if len(games) >= 10 * best_of:
            raise RuntimeError(f"{name}: no winner after {len(games)} games")
        env, _, frames = play_matches(policies, [seed], config, record=True)
        score = env.score[0].tolist()
        replay = f"{name}_{seed}.jsonl"
        write_replay(out / replay, frames[0], config, seed, teams, batch_first_seed=seed, batch_size=1)
        if score[0] != score[1]:
            wins[score[1] > score[0]] += 1
        games.append({"seed": seed, "score": score, "replay": replay, "goals": goal_events(frames[0], config)})
        seed += 1
    winner = (home, away)[wins[1] > wins[0]]
    return {"name": name, "home": home[0], "away": away[0], "wins": wins, "winner": winner[0],
            "winner_checkpoint": winner[1], "games": games}


def main() -> None:
    parser = argparse.ArgumentParser(description="Four-team knockout: two semi-finals and a final.")
    parser.add_argument("--team", nargs=2, action="append", required=True, metavar=("NAME", "CHECKPOINT"),
                        help="give exactly four; first plays second, third plays fourth")
    parser.add_argument("--best-of", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if len(args.team) != 4 or args.best_of % 2 == 0:
        parser.error("give exactly four teams and an odd --best-of")
    teams = [tuple(team) for team in args.team]
    out = Path(args.out)
    series = [
        play_series("semi1", teams[0], teams[1], args.seed, args.best_of, args.seconds, out),
        play_series("semi2", teams[2], teams[3], args.seed + 1000, args.best_of, args.seconds, out),
    ]
    finalists = [(s["winner"], s["winner_checkpoint"]) for s in series]
    series.append(play_series("final", *finalists, args.seed + 2000, args.best_of, args.seconds, out))
    write_json(str(out / "tournament.json"), {"first_seed": args.seed, "best_of": args.best_of, "series": series})
    for s in series:
        print(json.dumps({**{k: s[k] for k in ("name", "home", "away", "wins", "winner")},
                          "scores": [g["score"] for g in s["games"]]}))


if __name__ == "__main__":
    main()

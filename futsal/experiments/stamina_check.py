"""Measure pace and stamina over a match, quarter by quarter.

Checks the stamina design before a long run: speed and kicks should stay about
level from the first quarter to the last, stamina should rise and fall, and few
players should sit near empty. Plays trained checkpoints, or fixed behaviours
that need no training:

  chase  every player sprints at the ball and shoots
  pacer  sprints within 6 m of the ball, jogs otherwise
  idle   nobody moves

  python experiments/stamina_check.py --team0 chase --team1 chase --matches 40
  python experiments/stamina_check.py --team0 run/team0.pt --team1 run/team1.pt
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from futsal_sim.env import BatchFutsalEnv, GameConfig


def fixed(kind: str, sprint_radius: float = 6.0):
    """A policy-like callable for one team, acting on that team's observations."""
    def act(obs: np.ndarray) -> np.ndarray:
        n = obs.shape[0]
        actions = np.zeros((n, 3, 7))
        if kind == "idle":
            return actions
        to_ball = obs[..., 42:44]  # unit direction to the ball, attacking frame
        distance = -3.0 * np.log(np.maximum(obs[..., 44], 1e-6))
        effort = np.ones_like(distance) if kind == "chase" else np.where(distance < sprint_radius, 1.0, 0.3)
        actions[..., 0:2] = to_ball * effort[..., None]
        actions[..., 2:4] = obs[..., 45:47]  # towards the goal they attack
        actions[..., 4] = 1.0
        return actions
    return act


def team_actor(spec: str):
    if spec in ("chase", "pacer", "idle"):
        return fixed(spec)
    from futsal_sim.ppo import load_policy  # needs torch; fixed behaviours do not
    policy = load_policy(spec)
    return lambda obs: policy.act(obs)[0]


def pending(env) -> np.ndarray:
    """Team owed a kick-off in each match; older simulators had no such rule."""
    return getattr(env, "kickoff_team", np.full(env.n, -1)).copy()


def measure(actors, matches: int, seed: int, config: GameConfig) -> dict:
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:  # fixed behaviours need no torch
        pass
    env = BatchFutsalEnv(matches, config)
    env.reset(range(seed, seed + matches))
    steps = config.max_steps
    stamina = np.zeros((steps, matches, 6))
    speed = np.zeros((steps, matches, 6))
    kicks = np.zeros((steps, matches))
    kickoffs = {"taken": 0, "handed_over": 0, "scored_within_5s": 0}
    pending_since = np.full(matches, -1)
    for t in range(steps):
        obs = env.observe()
        actions = np.concatenate([actors[team](obs[:, 3 * team:3 * team + 3]) for team in (0, 1)], axis=1)
        before_team, before_score = pending(env), env.score.copy()
        env.step(actions)
        stamina[t], speed[t] = env.stamina, np.linalg.norm(env.player_vel, axis=2)
        kicks[t] = env.kicker >= 0
        after_team = pending(env)
        kickoffs["taken"] += int(((before_team >= 0) & (after_team == -1)).sum())
        kickoffs["handed_over"] += int(((before_team >= 0) & (after_team >= 0) & (before_team != after_team)).sum())
        newly = (before_team >= 0) & (after_team == -1)
        pending_since[newly] = t
        scored = (env.score.sum(1) > before_score.sum(1)) & (pending_since >= 0) & (t - pending_since <= 50)
        kickoffs["scored_within_5s"] += int(scored.sum())
        pending_since[scored] = -1
    quarters = []
    for q in range(4):
        part = slice(q * steps // 4, (q + 1) * steps // 4)
        per_player = stamina[part].mean(axis=(0, 1))
        quarters.append({
            "seconds": f"{q * 30}-{(q + 1) * 30}",
            "mean_stamina": round(float(stamina[part].mean()), 3),
            "stamina_range_by_player": [round(float(per_player.min()), 3), round(float(per_player.max()), 3)],
            "mean_speed": round(float(speed[part].mean()), 2),
            "kicks_per_second": round(float(kicks[part].mean() / config.dt), 3),
            "share_under_5pct": round(float((stamina[part] < 0.05).mean()), 3),
            # Bursts: share of player-time above 80% of fresh top speed.
            "share_sprinting": round(float((speed[part] > 0.8 * env.top_speed).mean()), 3),
        })
    # A swing is a fall from above 0.7 to below 0.4: stamina used and refilled, not just spent.
    swings = 0
    for m in range(matches):
        for i in range(6):
            high = False
            for value in stamina[:, m, i]:
                if value > 0.7:
                    high = True
                elif value < 0.4 and high:
                    swings, high = swings + 1, False
    return {"quarters": quarters, "swings_per_player": round(swings / (matches * 6), 2),
            "goals_per_match": env.score.sum(1).mean().round(2).item(), "kickoffs": kickoffs}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--team0", default="chase")
    parser.add_argument("--team1", default="chase")
    parser.add_argument("--matches", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7000)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--stamina-model", choices=("reserve", "pace"), default="reserve")
    parser.add_argument("--movement", choices=("target", "push"), default="target")
    parser.add_argument("--reserve-distance", type=float, default=GameConfig.reserve_distance)
    args = parser.parse_args()
    result = measure([team_actor(args.team0), team_actor(args.team1)], args.matches, args.seed,
                     GameConfig(match_seconds=args.seconds, stamina_model=args.stamina_model,
                                movement=args.movement, reserve_distance=args.reserve_distance))
    print(json.dumps({"team0": args.team0, "team1": args.team1, "stamina_model": args.stamina_model,
                      "movement": args.movement, **result},
                     indent=1))


if __name__ == "__main__":
    main()

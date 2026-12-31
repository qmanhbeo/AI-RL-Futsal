"""Count goals scored with the first kick after a restart, across the league of experiment 01."""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np

from futsal_sim.env import GameConfig
from futsal_sim.evaluate import play_matches
from futsal_sim.ppo import load_policy

TEAMS = {"ember": (7, 0, 540), "tide": (7, 1, 540), "volt": (11, 0, 560), "grove": (11, 1, 560)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="checkout of the futsal-exp01-data branch")
    args = parser.parse_args()
    policies = {name: load_policy(args.data / f"seed{seed}/stage3/opponents/team{team}/episode_{episode:06d}.pt")
                for name, (seed, team, episode) in TEAMS.items()}
    goals = dict.fromkeys(TEAMS, 0)
    direct = {name: np.zeros(3, dtype=int) for name in TEAMS}
    for pair in permutations(TEAMS, 2):
        # The league's seeds and batch size, so these are the same 1,200 matches.
        _, _, matches = play_matches([policies[name] for name in pair], range(40000, 40100), GameConfig(), record=True)
        for frames in matches:
            kicks, restarted = [], False
            for before, now in zip(frames, frames[1:]):
                if now["score"] != before["score"]:
                    team = 0 if now["score"][0] > before["score"][0] else 1
                    goals[pair[team]] += 1
                    if restarted and len(kicks) == 1 and kicks[0] // 3 == team:
                        direct[pair[team]][kicks[0] % 3] += 1
                    kicks, restarted = [], True
                elif now["kicker"] >= 0:
                    kicks.append(now["kicker"])
    for name in TEAMS:
        print(f"{name}: {direct[name].sum()} of {goals[name]} goals direct from kickoff, by player {direct[name].tolist()}")


if __name__ == "__main__":
    main()

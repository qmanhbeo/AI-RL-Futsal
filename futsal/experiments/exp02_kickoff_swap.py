"""Did team 1 learn to stop team 0's kickoff trick? Swap frozen checkpoints to find out."""

import argparse
from pathlib import Path

from futsal_sim.env import GameConfig
from futsal_sim.evaluate import write_json
from futsal_sim.ppo import load_policy
from futsal_sim.styles import describe

PAIRS = ((1400, 1200), (1400, 1400), (1400, 1920), (1400, 2320), (1920, 1400), (2320, 1400), (2320, 2320))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="checkout of the futsal-exp02-data branch")
    parser.add_argument("--out", default="runs/kickoff_swap.json")
    args = parser.parse_args()
    root = args.data / "nets3_seed11/stage3/opponents"
    rows = []
    for zero, one in PAIRS:
        teams = [load_policy(root / f"team0/episode_{zero:06d}.pt"), load_policy(root / f"team1/episode_{one:06d}.pt")]
        result = describe(teams, range(73000, 73150), GameConfig())
        goals = round(result["players"][2]["kickoff_goals"] * result["matches"])
        rows.append({"team0_episode": zero, "team1_episode": one, "record": result["record"], "player3_kickoff_goals": goals})
        print(rows[-1], flush=True)
    write_json(args.out, {"results": rows})


if __name__ == "__main__":
    main()

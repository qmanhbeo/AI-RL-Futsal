"""Video of experiment 02. Every clip is an unedited replay of identified checkpoints.

Players are numbered until the moment they earn a name.
"""

from futsal_sim.montage import card, clip, main
from futsal_sim.render import PAPER, TEAMS, YELLOW


def known(team: str, *numbers: int) -> str:
    """Register a team on which only these shirt numbers have earned their names."""
    club, kit, dark, people = TEAMS[team]
    key = f"{team}-{''.join(map(str, numbers))}"
    TEAMS[key] = (club, kit, dark, tuple((name if i + 1 in numbers else f"NO. {i + 1}", style) for i, (name, style) in enumerate(people)))
    return key


BLUE, RED = "sosobad", "pathetico"
B0, B1, B13 = known(BLUE), known(BLUE, 1), known(BLUE, 1, 3)
R0, R1 = known(RED), known(RED, 1)
TRICK, SWAP, FINAL = "clips/e1400_9029.jsonl", "clips/swap_9031.jsonl", "clips/final_9034.jsonl"


def kit(team):
    return TEAMS[team][1]


STORY = [
    clip(TRICK, (B0, R0), 66.2, 72.8, "", [(66.2, "After four and a half hours of training..."), (69.2, "...one player found a cheat code")], hold=0.7),
    card(3.4, YELLOW, ("NOBODY TAUGHT THEM TO PLAY", 140, PAPER), ("Here is everything they were given", 66, YELLOW)),
    card(3.6, YELLOW, ("SIX PLAYERS, SIX SEPARATE BRAINS", 124, PAPER), ("Each one learns only from its own experience", 64, YELLOW)),
    clip(TRICK, (B0, R0), 11.1, 11.2, "WHAT THEY SEE", [], kind="senses", zoom=0.94),
    clip(TRICK, (B0, R0), 58.8, 60.9, "WHAT THEY CAN DO", [(58.8, "Seven controls, ten decisions a second")], kind="controls", speed=0.3, zoom=1.15),
    dict(kind="rewards", seconds=9.0, bpm=112.0),
    clip("clips/e0_9000.jsonl", (B0, R0), 0, 7.0, "0 MIN OF TRAINING", [(0, "They move at random"), (3.6, "Nobody touches the ball")]),
    clip("clips/e60_9016.jsonl", (B0, R0), 49.0, 58.9, "6 MIN",
         [(49.0, "Red's number 1 is right by Blue's goal"), (50.2, "...and he shoots the wrong way"), (54.2, "Keep watching"), (58.6, "Own goal, from 30 metres")], speed=1.5),
    clip("clips/e480_9038.jsonl", (B0, R0), 37.0, 42.6, "1 HOUR", [(37.0, "Red's number 1 has picked a job"), (40.5, "Saved! Nobody told him to go in goal")]),
    card(4.6, kit(RED), ("THE WALL", 210, PAPER), ("Yes, the same player who scored that own goal", 64, YELLOW), ("He now guards his goal about 90% of the time", 54, PAPER)),
    clip("clips/e1120_9008.jsonl", (B0, R1), 36.8, 40.1, "3 1/2 HOURS", [(36.8, "Blue have a keeper now too"), (38.4, "He shoots from his own corner!")]),
    clip("clips/e1120_9008.jsonl", (B0, R1), 72.0, 75.6, "3 1/2 HOURS", [(72.0, "Same match..."), (73.4, "He's done it again!")]),
    card(3.4, kit(BLUE), ("ROUTE ONE", 210, PAPER), ("The goalkeeper who scores from 30 metres", 64, YELLOW)),
    clip(TRICK, (B1, R1), 53.8, 76.2, "4 1/2 HOURS",
         [(53.8, "Now watch Blue's number 3"), (56.4, "Off the side wall..."), (58.2, "...and in"), (59.7, "Again"), (63.4, "And again"),
          (67.0, "Four"), (70.6, "Five"), (74.1, "Six")], hold=0.7, bpm=122.0),
    card(5.6, kit(BLUE), ("PANENKA", 210, PAPER), ("Six goals in 18 seconds, all straight from kickoff", 66, YELLOW),
         ("Our rules never said who takes the kickoff. So he took them all.", 54, PAPER)),
    card(3.2, kit(RED), ("CAN RED LEARN TO STOP IT?", 150, PAPER), ("Three more hours of training", 66, YELLOW)),
    clip(SWAP, (B13, R1), 93.0, 111.7, "7 3/4 HOURS",
         [(93.0, "The same Blue team, against a newer Red"), (94.5, "Now watch Red's number 3"), (95.5, "First to the ball!"), (100.4, "Kickoff again"),
          (101.5, "First again. No goal for Panenka"), (104.2, "Blue can still score the normal way"), (105.5, "But not from kickoff"),
          (111.4, "Three out of three")], hold=0.9),
    card(6.0, kit(RED), ("SPOILER", 210, PAPER), ("He did almost nothing for six hours. Then he learned this.", 62, YELLOW),
         ("Panenka's kickoff goals in 150 matches: 144 before, 0 after", 62, PAPER)),
    dict(kind="cast", seconds=9.0, bpm=112.0, teams=(BLUE, RED), notes=[
        "Keeper. Scores from his own end.", "Most kicks and most goals for Blue.", "Found the kickoff trick.",
        "Guards his goal 90% of the match.", "Scores 9 in every 10 Red goals.", "Shut the kickoff trick down."]),
    card(5.0, YELLOW, ("8 HOURS", 190, PAPER), ("Red now win about two matches in three. Blue win one in five.", 62, YELLOW), ("We played 150 matches. This was the wildest, in full.", 66, PAPER)),
    clip(FINAL, (BLUE, RED), 0, 120, "FULL MATCH", None, after=3.0, bpm=122.0),
    clip(FINAL, (BLUE, RED), 117.2, 118.5, "REPLAY", [(117.2, "Workhorse, from four goals down")], speed=0.3, zoom=1.5, hold=2.0),
    card(5.4, YELLOW, ("NOBODY LEARNED TO PASS", 150, PAPER), ("We checked. No player aims at a team-mate more than chance would.", 60, YELLOW)),
    card(5.0, YELLOW, ("WHAT SHOULD THEY LEARN NEXT?", 130, PAPER), ("8 hours of training, on one CPU core", 60, YELLOW),
         ("github.com/qmanhbeo/AI-RL-Futsal", 76, PAPER)),
]

if __name__ == "__main__":
    main(STORY)

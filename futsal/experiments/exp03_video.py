"""Final video of the sprint-reserve run (seed 12). Every clip is an unedited replay
of identified checkpoints; the clips are recorded by experiments/exp03_clips.sh.

Players are numbered until the moment they earn a name. Their names come from
styles.py on the final checkpoints (docs/STAMINA_RESERVE.md, "Final run").

  python experiments/exp03_video.py --data FINAL_DIR --out FINAL_DIR/final.mp4
"""

from futsal_sim.montage import card, clip, compare, main, moment
from futsal_sim.render import PAPER, TEAMS, YELLOW

BLUE_KIT, RED_KIT = TEAMS["blue"][1:3], TEAMS["red"][1:3]
TEAMS["rockets"] = ("ROCKETS", *BLUE_KIT, (("THE GLOVES", "cap"), ("FAST START", "mohawk"), ("MOONBALL", "band")))
TEAMS["comets"] = ("COMETS", *RED_KIT, (("SKYLARK", "cap"), ("BRICK", "mohawk"), ("QUICK DRAW", "band")))


def unnamed(team: str) -> str:
    """The same team before any player has earned a name."""
    club, kit, dark, people = TEAMS[team]
    TEAMS[f"{team}-0"] = (club, kit, dark, tuple((f"NO. {i + 1}", style) for i, (_, style) in enumerate(people)))
    return f"{team}-0"


BLUE, RED = "rockets", "comets"
EARLY = (unnamed(BLUE), unnamed(RED))
NAMED = (BLUE, RED)
FINAL, PINGPONG, SAME = "clips/final_50126.jsonl", "clips/pingpong_40018.jsonl", "clips/same_final.jsonl"

STORY = [
    clip(FINAL, NAMED, 23.5, 30.0, "", [(23.5, "Six AI players. Thirty seconds a match."), (25.0, "2-2, five seconds left..."),
                                        (27.8, "The Rockets kick off..."), (28.7, "...and score straight from it!")], hold=1.2),
    card(4.2, YELLOW, ("HOW DID THEY LEARN THAT?", 140, PAPER), ("Nobody taught them to play", 66, YELLOW),
         ("Here is everything they were given", 56, PAPER)),
    card(3.6, YELLOW, ("SIX PLAYERS, SIX SEPARATE BRAINS", 124, PAPER), ("Each one learns only from its own experience", 64, YELLOW)),
    card(3.6, YELLOW, ("WHAT THEY SEE", 150, PAPER), ("52 exact numbers, ten times a second", 66, YELLOW), ("No camera. No talking.", 56, PAPER)),
    clip(SAME, EARLY, 1.0, 1.1, "WHAT THEY SEE", [], kind="senses", zoom=0.94, headline=False),
    card(3.0, YELLOW, ("WHAT THEY CAN DO", 150, PAPER), ("Seven controls, ten decisions a second", 66, YELLOW)),
    clip(SAME, EARLY, 13.8, 15.8, "WHAT THEY CAN DO", [(13.8, "Run, aim, kick power, lift and spin")], kind="controls", speed=0.3, zoom=1.15),
    dict(kind="rewards", seconds=9.0, bpm=112.0),
    card(5.0, YELLOW, ("AND THEY GET TIRED", 140, PAPER), ("Jogging is free. Sprinting burns a reserve.", 64, YELLOW),
         ("A short breather brings a sprint back. Based on how athletes tire.", 54, PAPER)),
    card(3.6, YELLOW, ("NOW WATCH THEM LEARN", 150, PAPER), ("The same kick-off, after 0 minutes, 2 hours and 6 hours", 66, YELLOW)),
    compare(["clips/same_e0.jsonl", "clips/same_e1510.jsonl", SAME], ["0 MIN", "2 HOURS", "6 HOURS"], EARLY, 0.0, 12.0,
            "The same kick-off after more and more training"),
    card(2.4, YELLOW, ("0 MINUTES", 150, PAPER), ("Brand new brains", 66, YELLOW)),
    clip("clips/e0_30/match_60000.jsonl", EARLY, 0, 30, "0 MIN OF TRAINING",
         [(0.0, "They move at random"), (8.0, "Nobody touches the ball"), (18.0, "Still nobody"), (29.9, "Full time! 0-0")], after=1.5),
    card(2.6, YELLOW, ("2 MINUTES", 150, PAPER), ("Someone touches the ball. Not always the right way", 66, YELLOW)),
    clip("clips/e40_30/match_64525.jsonl", EARLY, 0, 30, "2 MIN", None, after=1.5),
    card(2.6, YELLOW, ("5 MINUTES", 150, PAPER), ("They start aiming at a goal", 66, YELLOW)),
    clip("clips/e100_30/match_65084.jsonl", EARLY, 0, 30, "5 MIN", None, after=1.5),
    card(2.6, YELLOW, ("10 MINUTES", 150, PAPER), ("Long shots, and lots of misses", 66, YELLOW)),
    clip("clips/e220_30/match_66263.jsonl", EARLY, 0, 30, "10 MIN", None, after=1.5),
    card(2.6, YELLOW, ("20 MINUTES", 150, PAPER), ("The first saves", 66, YELLOW)),
    clip("clips/e420_30/match_68284.jsonl", EARLY, 0, 30, "20 MIN", None, after=1.5),
    card(2.6, YELLOW, ("40 MINUTES", 150, PAPER), ("Almost a real match", 66, YELLOW)),
    clip("clips/e820_30/match_61034.jsonl", EARLY, 0, 30, "40 MIN", None, after=1.5),
    card(5.0, YELLOW, ("KICK-OFF KINGS", 190, PAPER), ("Six hours in, both teams found the same shortcut", 66, YELLOW),
         ("Four in every ten goals now come straight from kick-off", 54, PAPER)),
    clip(PINGPONG, NAMED, 0, 30, "6 HOURS", None, hold=0.9, after=1.5, bpm=122.0),
    card(3.4, YELLOW, ("MEET THE PLAYERS", 150, PAPER), ("We named each player after what they do best", 66, YELLOW)),
    dict(kind="cast", seconds=9.0, bpm=112.0, teams=NAMED, notes=[
        "Keeper, in goal 95% of the match.", "1.2 goals a match, half from kick-off.", "Lofts every single kick.",
        "Lofts every kick, from midfield.", "Keeper, in goal 84% of the match.", "0.9 goals a match, 44% from kick-off."]),
    card(5.0, YELLOW, ("MATCH OF THE DAY", 170, PAPER), ("We played 800 matches between the six-hour players", 62, YELLOW),
         ("This was the best one, in full", 66, PAPER)),
    clip(FINAL, NAMED, 0, 30, "FULL MATCH", None, after=3.0, bpm=122.0),
    moment(FINAL, NAMED, "late_goal", "REPLAY", before=1.6, then=0.8, speed=0.3, zoom=1.5, hold=2.0),
    card(8.0, YELLOW, ("WHAT SHOULD THEY LEARN NEXT?", 130, PAPER), ("Six hours of training, on one CPU core", 60, YELLOW),
         ("github.com/qmanhbeo/AI-RL-Futsal", 76, PAPER)),
]

if __name__ == "__main__":
    main(STORY)

"""Cut of experiment 01. Every clip is an unedited replay of an identified checkpoint."""

from futsal_sim.montage import card, clip, main
from futsal_sim.render import PAPER, TEAMS, YELLOW

S7, S11, DERBY = ("ember", "tide"), ("volt", "grove"), ("tide", "volt")
MATCH = "league/tide_volt_40078.jsonl"

STORY = [
    clip(MATCH, DERBY, 70.0, 76.2, "", [(70.0, "These players taught themselves futsal"), (73.3, "Then one of them found a cheat code")], hold=0.8),
    card(3.4, YELLOW, ("NOBODY TAUGHT THEM TO PLAY", 140, PAPER), ("Here is everything they were given", 66, YELLOW)),
    clip(MATCH, DERBY, 9.6, 9.7, "WHAT THEY SEE", [], kind="senses", zoom=0.94),
    clip(MATCH, DERBY, 9.7, 12.1, "WHAT THEY CAN DO", [(9.7, "Seven controls, ten decisions a second")], kind="controls", speed=0.3, zoom=1.15),
    dict(kind="rewards", seconds=9.0, bpm=112.0),
    clip("clips/s7_e0/match_9000.jsonl", S7, 0, 8.5, "0 MIN OF TRAINING", [(0, "They move at random"), (4.6, "Nobody touches the ball")]),
    clip("clips/s7_e60/match_9008.jsonl", S7, 82.0, 88.5, "6 MIN",
         [(82, "They've found the ball!"), (85.4, "Reef gives it a tap..."), (88.3, "...into his own net")]),
    clip("clips/s11_e120/match_9003.jsonl", S11, 42.0, 54.2, "11 MIN",
         [(42.3, "Bark shoots..."), (45.2, "...and it comes all the way back"), (48.1, "Own goal!"),
          (50.7, "Zap has a go from 19 metres"), (54.0, "Zap scores!")]),
    clip("clips/s7_e200/match_9002.jsonl", S7, 7.0, 28.2, "17 MIN",
         [(7.3, "Blaze shoots at the right goal!"), (10.2, "Wait..."), (12.6, "No, no, no..."), (14.8, "Own goal, from the other end"),
          (19.7, "Blaze tries again"), (21.6, "Reef hits it from his own half"), (23.9, "Reef scores!"),
          (25.0, "Brine, straight from kickoff..."), (28.0, "Remember that one")]),
    card(4.6, YELLOW, ("53 MINUTES", 170, PAPER), ("Four teams played 1,200 league matches. This was the wildest.", 62, YELLOW),
         ("Tide v Volt, in full", 80, PAPER)),
    clip(MATCH, DERBY, 0, 120, "FULL MATCH", None, after=2.5, bpm=122.0),
    clip(MATCH, DERBY, 116.8, 119.0, "REPLAY", [(116.8, "Brine, with one second left")], speed=0.5, zoom=1.5, hold=2.0),
    card(6.5, TEAMS["tide"][1], ("BRINE'S CHEAT CODE", 150, PAPER), ("Chip it straight in from the centre spot", 66, YELLOW),
         ("500 league goals", 130, PAPER), ("29% of everything Tide scored. No other team passed 11%.", 60, YELLOW)),
    card(4.6, YELLOW, ("NOBODY IS IN GOAL", 140, PAPER), ("Not one of the four teams has learned to keep a goalkeeper", 66, YELLOW)),
    card(5.0, YELLOW, ("CAN THEY LEARN TO STOP IT?", 130, PAPER), ("54 minutes of training so far, on one CPU core per pair of teams", 54, YELLOW),
         ("github.com/qmanhbeo/AI-RL-Futsal", 76, PAPER)),
]

if __name__ == "__main__":
    main(STORY)

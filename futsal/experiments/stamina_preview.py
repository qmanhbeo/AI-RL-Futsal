"""Preview of the stamina bar, tiredness captions, crowd sound, an automatic
slow-motion replay and a side-by-side learning montage, from round 5 pilot
checkpoints (seed 12, docs/STAMINA_RESERVE.md).

  python experiments/stamina_preview.py --data PREVIEW_DIR --out PREVIEW_DIR/preview.mp4

PREVIEW_DIR/clips holds replays recorded with futsal_sim.match from the pilot's
snapshots at episodes 0 and 240 and its final team files, seed 8004, and a
batch replay of seed 8004 (pilot_8004.jsonl) for the replay of a burst.
"""

from futsal_sim.montage import card, clip, compare, main, moment
from futsal_sim.render import PAPER, YELLOW

TEAMS = ("blue", "red")

STORY = [
    compare(["clips/seed8004_e000000.jsonl", "clips/seed8004_e000240.jsonl", "clips/seed8004_final.jsonl"],
            ["0 MIN", "20 MIN", "55 MIN"], TEAMS, 0.0, 12.0, "The same kick-off after more and more training"),
    card(4.2, YELLOW, ("THE BAR OVER EACH PLAYER", 120, PAPER), ("is the sprint he has left", 66, YELLOW),
         ("Red means his top speed is down by a third", 54, PAPER)),
    clip("clips/seed8004_final.jsonl", TEAMS, 30.0, 52.0, "55 MIN", None),
    moment("clips/pilot_8004.jsonl", TEAMS, "burst", "REPLAY"),
]

if __name__ == "__main__":
    main(STORY)

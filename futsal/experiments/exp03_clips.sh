#!/usr/bin/env bash
# Record the replays that experiments/exp03_video.py cuts together, from the run of seed 11
# on the fixed body physics: STAGE3_MINUTES=120 STAGE4_MINUTES=360 bash experiments/exp02.sh 3 11 RUN
# (2 hours of 2-minute matches, then 4 hours of 30-second ones).
# Usage: bash experiments/exp03_clips.sh RUN FINAL_DIR
# The final players are RUN/stage4-30s/team{0,1}.pt as saved at 6 hours (episode 4022).
set -euo pipefail
cd "$(dirname "$0")/.."
run=$1 clips=$2/clips
pool=$run/stage4-30s/opponents final=$run/stage4-30s
mkdir -p "$clips"
snap() { echo "$pool/team$1/episode_$(printf %06d "$2").pt"; }
rank() { # out, team0, team1, matches, first seed, keep, seconds, reserve
  python3 experiments/find_final.py --team0 "$2" --team1 "$3" --matches "$4" --seed "$5" --keep "$6" --seconds "$7" --reserve-distance "$8" --out "$1"; }
# Brand-new players: a goalless match (seed 60000).
python3 -m futsal_sim.match --team0 "$(snap 0 0)" --team1 "$(snap 1 0)" --seconds 30 --seed 60000 --reserve-distance 24 --out "$clips/e0_60000.jsonl"
# Earlier players in 30-second matches, each with the reserve it was trained on (24 m). The video
# shows e40_30/match_64456, e100_30/match_65139, e220_30/match_66290, e420_30/match_68203 and
# e820_30/match_72270 in full (2, 5, 10, 20 and 40 minutes of training).
rank "$clips/e40_30" "$(snap 0 40)" "$(snap 1 40)" 150 64400 3 30 24
for e in 100 220 420 820; do rank "$clips/e${e}_30" "$(snap 0 $e)" "$(snap 1 $e)" 150 $((64000 + e * 10)) 3 30 24; done
# The same kick-off (seed 63000) at 0 minutes, 2 hours and 6 hours.
python3 -m futsal_sim.match --team0 "$(snap 0 0)" --team1 "$(snap 1 0)" --seconds 30 --seed 63000 --out "$clips/same_e0.jsonl"
python3 -m futsal_sim.match --team0 "$run/stage3/team0.pt" --team1 "$run/stage3/team1.pt" --seconds 30 --seed 63000 --out "$clips/same_e1510.jsonl"
python3 -m futsal_sim.match --team0 "$final/team0.pt" --team1 "$final/team1.pt" --seconds 30 --reserve-distance 12 --seed 63000 --out "$clips/same_final.jsonl"
# 800 matches between the final players, ranked. The match of the day is match_40254
# (2-1, three saves, a winner with 0.3 s left); the kick-off match is match_40347.
rank "$2/rank-a" "$final/team0.pt" "$final/team1.pt" 400 40000 8 30 12
rank "$2/rank-b" "$final/team0.pt" "$final/team1.pt" 400 50000 8 30 12
cp "$2/rank-a/match_40254.jsonl" "$clips/final_40254.jsonl"
cp "$2/rank-a/match_40347.jsonl" "$clips/kickoff_40347.jsonl"

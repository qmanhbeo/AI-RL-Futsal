#!/usr/bin/env bash
# Record the replays that experiments/exp03_video.py cuts together, from the final
# run of seed 12: bash experiments/exp02.sh 3 12 RUN with STAGE3_MINUTES=120 and
# STAGE4_MINUTES=360 (2 hours of 2-minute matches, then 4 hours of 30-second ones).
# Usage: bash experiments/exp03_clips.sh RUN FINAL_DIR
# The final players are RUN/stage4-30s/team{0,1}.pt as saved at 6 hours (episode 4676).
set -euo pipefail
cd "$(dirname "$0")/.."
run=$1 clips=$2/clips
pool=$run/stage4-30s/opponents final=$run/stage4-30s
mkdir -p "$clips"
snap() { echo "$pool/team$1/episode_$(printf %06d "$2").pt"; }
rank() { # out, team0, team1, matches, first seed, keep, seconds, reserve
  python3 experiments/find_final.py --team0 "$2" --team1 "$3" --matches "$4" --seed "$5" --keep "$6" --seconds "$7" --reserve-distance "$8" --out "$1"; }
# Earlier players in 30-second matches like the rest of the video, each with the reserve
# it was trained on (24 m); the video shows e0_30/match_60000, e820_30/match_61034 and
# e1510_30/match_62040 in full.
rank "$clips/e0_30" "$(snap 0 0)" "$(snap 1 0)" 100 60000 1 30 24
rank "$clips/e820_30" "$(snap 0 820)" "$(snap 1 820)" 200 61000 2 30 24
rank "$clips/e1510_30" "$run/stage3/team0.pt" "$run/stage3/team1.pt" 200 62000 2 30 24
# The same kick-off (seed 63000) at 0 minutes, 2 hours and 6 hours.
python3 -m futsal_sim.match --team0 "$(snap 0 0)" --team1 "$(snap 1 0)" --seconds 30 --seed 63000 --out "$clips/same_e0.jsonl"
python3 -m futsal_sim.match --team0 "$run/stage3/team0.pt" --team1 "$run/stage3/team1.pt" --seconds 30 --seed 63000 --out "$clips/same_e1510.jsonl"
python3 -m futsal_sim.match --team0 "$final/team0.pt" --team1 "$final/team1.pt" --seconds 30 --reserve-distance 12 --seed 63000 --out "$clips/same_final.jsonl"
# 800 matches between the final players, ranked; the video uses the top of each batch
# and, for the kick-off goals, a match ranked by the earlier scoring (seed 40018).
rank "$2/rank-a" "$final/team0.pt" "$final/team1.pt" 400 40000 8 30 12
rank "$2/rank-b" "$final/team0.pt" "$final/team1.pt" 400 50000 8 30 12
cp "$2/rank-b/match_50126.jsonl" "$clips/final_50126.jsonl"
python3 -c "
import sys, torch
from futsal_sim.env import GameConfig
from futsal_sim.evaluate import play_matches
from futsal_sim.match import checkpoint_identity, write_replay
from futsal_sim.ppo import load_policy
paths = [sys.argv[1] + '/team0.pt', sys.argv[1] + '/team1.pt']
config = GameConfig(match_seconds=30, reserve_distance=12)
seeds = list(range(40000, 40400))
env, _, frames = play_matches([load_policy(p) for p in paths], seeds, config, record=[40018])
write_replay(sys.argv[2], frames[0], config, 40018, [checkpoint_identity(p) for p in paths], batch_first_seed=40000, batch_size=400)
" "$final" "$clips/pingpong_40018.jsonl"

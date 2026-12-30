#!/usr/bin/env bash
# Experiment 01: outcome-only self-play with a three-stage match-format curriculum.
# Usage: bash experiments/exp01.sh SEED OUTPUT_DIRECTORY   (resumable: run it again)
set -euo pipefail
cd "$(dirname "$0")/.."
seed=$1 out=$2

stage() { # name, minutes, source stage or "", then trainer options
  local dir="$out/$1" minutes=$2 source=$3
  shift 3
  [ -f "$dir/finished" ] && return
  local resume=()
  if [ -n "$source" ] && [ ! -f "$dir/training_state.pt" ]; then
    resume=(--resume "$out/$source/training_state.pt")
  fi
  python3 -m futsal_sim.train --out "$dir" --minutes "$minutes" --seed "$seed" --threads 1 \
    --learning-rate 5e-4 --snapshot-every 20 "${resume[@]}" "$@"
  touch "$dir/finished"
}

stage stage1 "${STAGE1_MINUTES:-18}" "" --seconds 8 --golden-goal --random-start --chance-fraction 0.5 --matches-per-update 512
stage stage2 "${STAGE2_MINUTES:-22}" stage1 --seconds 20 --golden-goal --random-start --chance-fraction 0.2 --matches-per-update 256
stage stage3 "${STAGE3_MINUTES:-15}" stage2 --seconds 120 --matches-per-update 32

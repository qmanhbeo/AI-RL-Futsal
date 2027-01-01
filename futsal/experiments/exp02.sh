#!/usr/bin/env bash
# Experiment 02: one network per player (3) against one shared by a team (1).
# Usage: bash experiments/exp02.sh NETWORKS SEED OUTPUT_DIRECTORY
# REWARD=goals pays for goals instead of the result in stage 3. The sudden-death
# stages before it are the same either way, so that arm can share their output.
# Stage 3 may be extended: raise STAGE3_MINUTES and run again.
# PHYSICS="--stamina-model pace --movement push" trains on the physics of commit c7cfb69.
set -euo pipefail
cd "$(dirname "$0")/.."
networks=$1 seed=$2 out=$3

stage() { # name, total training minutes, source stage or "", then trainer options
  local dir="$out/$1" total=$2 source=$3
  shift 3
  local resume=() done=0
  if [ -f "$dir/training_state.pt" ]; then
    done=$(python3 -c "import sys, torch; print(torch.load(sys.argv[1], weights_only=False)['train_seconds'] / 60)" "$dir/training_state.pt")
  elif [ -n "$source" ]; then
    resume=(--resume "$out/$source/training_state.pt")
    done=$(python3 -c "import sys, torch; print(torch.load(sys.argv[1], weights_only=False)['train_seconds'] / 60)" "$out/$source/training_state.pt")
  fi
  local left
  left=$(python3 -c "print(max(0.0, $total - $done))")
  if [ "$left" = "0.0" ]; then return; fi
  python3 -m futsal_sim.train --out "$dir" --minutes "$left" --seed "$seed" --networks "$networks" --threads 1 \
    --learning-rate 5e-4 --min-log-std -1.6 --entropy-coefficient 0.002 --snapshot-every 20 ${PHYSICS:-} "${resume[@]}" "$@"
}

# Minutes are cumulative training time at the end of each stage.
stage stage1 "${STAGE1_MINUTES:-15}" "" --seconds 8 --golden-goal --random-start --chance-fraction 0.5 --matches-per-update 512
stage stage2 "${STAGE2_MINUTES:-40}" stage1 --seconds 20 --golden-goal --random-start --chance-fraction 0.2 --matches-per-update 256
# Full matches need a longer horizon: at 0.995 an early goal is worth almost nothing by full time.
stage "stage3${REWARD:+-$REWARD}" "${STAGE3_MINUTES:-100}" stage2 --seconds 120 --matches-per-update 32 --gamma 0.999 --reward "${REWARD:-result}"
# Optional stage 4: 30-second matches from stage 3's players, with the sprint reserve
# halved (12 m) so tiredness still matters in a short match. STAGE4_MINUTES is
# cumulative like the others; unset, the stage is skipped.
stage stage4-30s "${STAGE4_MINUTES:-0}" stage3 --seconds 30 --matches-per-update 128 --gamma 0.999 --reward result --reserve-distance 12

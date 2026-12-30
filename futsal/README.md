# Emergent Futsal RL

A CPU-first 3v3 futsal simulation. The project prioritises genuine learned behaviour over scripted football logic or a polished renderer.

## Design

- Three players per team: goalkeeper, defender and attacker as **starting positions only**. All players may roam.
- Simple planar circular player bodies with acceleration, collisions and stamina. The ball has height, gravity, bounce, drag and spin.
- Seven continuous controls per player: movement x/y, kick direction x/y, kick power, lift and spin.
- No scripted pass/shot/dribble menu, automatic receiving, player steering or tactical rewards.
- One shared PPO policy per team, with independent parameters across teams.
- Match-outcome-only reward: win +1, draw 0, loss -1.
- Headless CPU training and JSONL trajectory recording. Rendering is intentionally deferred.

## Quick start

From this directory:

    python -m pip install -e ".[dev]"
    pytest
    python -m futsal_sim.match --seconds 20 --seed 7 --out runs/demo.jsonl

Start a training run, and run the same command again later to resume it:

    python -m futsal_sim.train --minutes 5 --out checkpoints/futsal

Each invocation stops after its time budget, completing and checkpointing the
current match before exiting. A run must be resumed with the settings it was
started with (`--seconds`, `--seed`, `--learning-rate`); the trainer refuses a
mismatch, including changed physics defaults.

Cap the number of matches per invocation instead, here with 20-second matches in
a separate run directory:

    python -m futsal_sim.train --episodes 10 --seconds 20 --out checkpoints/short

Add `--fresh` to require a new run: it fails if `--out` already holds one, so
drop it when resuming. To branch from an existing checkpoint without modifying
the original run, give a new output directory:

    python -m futsal_sim.train --minutes 5 --out checkpoints/branch --resume checkpoints/futsal/training_state.pt

Evaluate two frozen policies on repeatable seeds:

    python -m futsal_sim.evaluate --team0 checkpoints/futsal/team0.pt --team1 checkpoints/futsal/team1.pt --matches 20 --seconds 120

Snapshots are written under `checkpoints/futsal/opponents/teamN/` every 10 episodes by default, including the untrained policies as `episode_000000.pt`. Change this with `--snapshot-every N`, or disable with `--snapshot-every 0`.

## Checkpoint and recovery guarantees

The combined `training_state.pt` is authoritative and stores both teams'
policies and optimizers, training configuration, the latest completed match
record, and Python, NumPy, PyTorch and environment RNG states. Checkpoints are
written to a temporary file in the destination directory and atomically
replaced. The JSONL log is reconciled from the latest checkpoint on resume,
covering a crash after checkpoint replacement but before the corresponding log
append; the per-team files and a due snapshot are rewritten too. Log records
newer than the checkpoint (after restoring a backup) are moved to
`training.discarded.jsonl`. Only complete matches are used for updates and checkpoints.

These guarantees protect normal process interruption and the checkpoint/log
write window; they are not a substitute for backing up experiment directories.

## Honest limitations

This is a first baseline, not a finished football simulator. Player bodies are planar discs, not articulated 3D characters; the ball has a vertical dimension. Goal posts/net geometry, goalkeeper hand handling, fouls, cards, substitutions, historical-opponent training, four-team tournament infrastructure and a video renderer are not implemented. The current training loop is two-team self-play, not the final four-team competition.

The training reward contains only terminal match outcomes. Evaluation metrics and saved trajectories are diagnostics, not reward shaping.

No behaviour should be described as learned until an identified checkpoint produces it in a recorded match and it survives evaluation against frozen opponents.

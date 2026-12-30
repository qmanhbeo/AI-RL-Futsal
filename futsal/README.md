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

Start a new short training run:

    python -m futsal_sim.train --minutes 5 --out checkpoints/pilot --fresh

Run the same command again later to resume automatically from
`checkpoints/pilot/training_state.pt`. Each invocation stops after its time
budget, completing and checkpointing the current match before exiting.

Alternatively, cap the number of complete matches per invocation:

    python -m futsal_sim.train --episodes 10 --seconds 20 --out checkpoints/pilot

An explicit resume path is also supported:

    python -m futsal_sim.train --episodes 10 --seconds 20 --out checkpoints/pilot --resume checkpoints/pilot/training_state.pt

Use a **new output directory** with `--fresh`; the trainer refuses to mix a fresh run with an existing authoritative checkpoint, log and snapshots.

Evaluate two frozen policies on repeatable seeds:

    python -m futsal_sim.evaluate --team0 checkpoints/pilot/team0.pt --team1 checkpoints/pilot/team1.pt --matches 20 --seconds 120

Snapshots are written under `checkpoints/pilot/opponents/teamN/` every 10 episodes by default. Change this with `--snapshot-every N`, or disable with `--snapshot-every 0`.

## Checkpoint and recovery guarantees

The combined `training_state.pt` is authoritative and stores both teams'
policies and optimizers, training configuration, the latest completed match
record, and Python, NumPy, PyTorch and environment RNG states. Checkpoints are
written to a temporary file in the destination directory and atomically
replaced. The JSONL log is reconciled from the latest checkpoint on resume,
covering a crash after checkpoint replacement but before the corresponding log
append. Only complete matches are used for updates and checkpoints.

These guarantees protect normal process interruption and the checkpoint/log
write window; they are not a substitute for backing up experiment directories.

## Honest limitations

This is a first baseline, not a finished football simulator. Player bodies are planar discs, not articulated 3D characters; the ball has a vertical dimension. Goal posts/net geometry, goalkeeper hand handling, fouls, cards, substitutions, historical-opponent training, four-team tournament infrastructure and a video renderer are not implemented. The current training loop is two-team self-play, not the final four-team competition.

The training reward contains only terminal match outcomes. Evaluation metrics and saved trajectories are diagnostics, not reward shaping.

No behaviour should be described as learned until an identified checkpoint produces it in a recorded match and it survives evaluation against frozen opponents.

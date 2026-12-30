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
    python -m futsal_sim.train --episodes 10 --seconds 20 --out checkpoints/pilot

Resume training from its full-state checkpoint:

    python -m futsal_sim.train --episodes 10 --seconds 20 --out checkpoints/pilot --resume checkpoints/pilot/training_state.pt

Evaluate two frozen policies on repeatable seeds:

    python -m futsal_sim.evaluate --team0 checkpoints/pilot/team0.pt --team1 checkpoints/pilot/team1.pt --matches 20 --seconds 120

Snapshots are written under `checkpoints/pilot/opponents/teamN/` every 10 episodes by default. Change this with `--snapshot-every N`, or disable with `--snapshot-every 0`.

## Honest limitations

This is a first baseline, not a finished football simulator. Player bodies are planar discs, not articulated 3D characters; the ball has a vertical dimension. Goal posts/net geometry, goalkeeper hand handling, fouls, cards, substitutions, historical-opponent training, four-team tournament infrastructure and a video renderer are not implemented. The current training loop is two-team self-play, not the final four-team competition.

The training reward contains only terminal match outcomes. Evaluation metrics and saved trajectories are diagnostics, not reward shaping.

No behaviour should be described as learned until an identified checkpoint produces it in a recorded match and it survives evaluation against frozen opponents.
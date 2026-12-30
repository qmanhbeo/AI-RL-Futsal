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

For a full 2-minute match, omit --seconds or set it to 120. Training is CPU-only and may be slow.

## Honest limitations

This is a first working baseline, not a finished football simulator. Player bodies are planar discs, not articulated 3D characters; the ball has a vertical dimension. Goal posts/net geometry, goalkeeper hand handling, fouls, cards, substitutions, historical opponent pools, four-team tournaments and a video renderer are not implemented. The match outcome is the only environment reward.

No behaviour should be described as learned until an identified checkpoint produces it in a recorded match and it survives evaluation against frozen opponents.

# Emergent Futsal RL

A CPU-first, research-oriented 3v3 futsal simulation. The project prioritizes genuine learned behaviour over scripted football logic or a polished renderer.

## Current implementation target

- Three players per team: goalkeeper, defender, attacker as **starting positions only**. All players may roam.
- Simple circular player bodies with acceleration, collisions and stamina; the ball has height, gravity, bounce, drag and spin.
- Continuous movement and kick controls. There are no hard-coded passes, shots, dribbles or tactical routines.
- One shared policy per team, with separate parameters for the two teams.
- Match-outcome-only learning reward: win +1, draw 0, loss -1.
- Headless CPU training and trajectory recording. Visual replay is deliberately lightweight and secondary.

## Scope and honesty

This is an incremental implementation. The first milestone is a deterministic, testable match simulator. PPO training and league play follow only after physics and observation tests pass. No agent behaviour will be described as learned unless it is visible in a replay from an identified checkpoint.

The current runtime has no GPU and no paid cloud-compute budget. The implementation therefore targets CPU execution and short reproducible experiments; full-scale training may be slow. Unity, articulated animation and expensive 3D rendering are out of scope for this zero-budget version.

## Quick start

From this directory:

```bash
python -m pip install -e ".[dev]"
pytest
python -m futsal_sim.match --seconds 20 --seed 7 --out runs/demo.jsonl
```

See `docs/ROADMAP.md` for the staged plan.
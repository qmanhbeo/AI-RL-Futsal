# Emergent Futsal RL

Four teams of three learn futsal on a CPU, rewarded only for the match result.

![Untrained players, then a goal after 54 minutes of training](docs/exp01.gif)

*Untrained players, then the same kind of network after 54 minutes. Both are recorded replays of saved checkpoints.*

    pip install -e ".[dev,video]" && bash experiments/exp01.sh 7 checkpoints/exp01-seed7

Results, limits and how to reproduce them: [experiment 01](docs/EXPERIMENT_01.md), and
[experiment 02](docs/EXPERIMENT_02.md), where every player has its own network.

## Design

- Three players per team. Goalkeeper, defender and attacker are **starting positions only**.
- Players are planar discs with acceleration, collisions and a sprint reserve modelled on exercise
  physiology ([stamina](docs/STAMINA_RESERVE.md)): cruising below critical speed is free, bursts spend
  the reserve, and a breather brings a burst back. The ball is 3D, with gravity, bounce, drag and spin.
- Seven continuous controls per player: movement x/y, kick direction x/y, power, lift and spin.
- No scripted passes, positioning or receiving. Reward is win +1, draw 0, loss -1, and nothing else
  (`--reward goals` is an experimental alternative).
- PPO, with one network shared by a team or one per player (`--networks 3`).
- Observations and actions are in the acting team's attacking frame, so any policy can play on either side.
- The pitch is 30 x 16 m: 5v5 futsal's space per player, scaled to 3v3.

## Train

    python -m futsal_sim.train --minutes 5 --out checkpoints/futsal

Run the same command again to resume. One *episode* is a batch of complete
matches (`--matches-per-update`) followed by one policy update. A quarter of the
matches are played against frozen past opponents (`--historical-fraction`).

Match-format options help early learning without touching the reward:
`--golden-goal` ends a match at the first goal, `--random-start` randomises
starting positions, and `--chance-fraction` starts some matches with an attacker
near goal. `experiments/exp01.sh` shows them used as a curriculum.

A run must be resumed with the settings it was started with. To change the match
format, branch into a new directory; the source run is never modified:

    python -m futsal_sim.train --minutes 5 --seconds 20 --out checkpoints/stage2 --resume checkpoints/futsal/training_state.pt

`--fresh` requires a new run and fails if `--out` already holds one.

## Evaluate, record and render

    python -m futsal_sim.evaluate --team0 A.pt --team1 B.pt --matches 100
    python -m futsal_sim.ladder --run checkpoints/futsal --episodes 0 60 120
    python -m futsal_sim.match --team0 A.pt --team1 B.pt --seconds 120 --seed 7 --out runs/match.jsonl
    python -m futsal_sim.highlights --team0 A.pt --team1 B.pt --matches 20 --out runs/highlights
    python -m futsal_sim.tournament --team ember A.pt --team tide B.pt --team volt C.pt --team grove D.pt --out runs/cup
    python -m futsal_sim.render --replay runs/match.jsonl --out runs/match.mp4

Snapshots are in `opponents/teamN/episode_NNNNNN.pt`; episode 0 is the untrained
policy. Replays start with a header naming the checkpoint hashes and seed. The
renderer needs `ffmpeg` and only reads replays: legs, dust and trails are
decoration, but positions, kicks, stamina and scores are recorded.

## Checkpoint and recovery guarantees

`training_state.pt` is authoritative. It holds both teams' policies and
optimizers, all random generator states, settings and the code commit, and is
replaced atomically. Only complete matches are used for updates. After a crash,
resuming repairs the log, team files and snapshots, and gives the same result as
an uninterrupted run; tests cover this. Log records newer than a restored
checkpoint move to `training.discarded.jsonl`. Back up run directories yourself.

## Limitations

No articulated bodies, goalkeeper handling, posts that deflect the ball, fouls or
substitutions. Results come from two training seeds.

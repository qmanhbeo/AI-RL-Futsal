# Futsal implementation roadmap

## Stage 1 — physics-first simulator (baseline implemented)

- Planar circular players with free movement, acceleration, collisions and stamina.
- A ball with vertical motion, gravity, ground bounce, wall rebounds and spin.
- Three starting locations per team (goalkeeper/defender/attacker); these are not locked roles.
- Continuous movement and kick controls; no scripted passes, positioning, automatic receiving or possession rewards.
- Match result is the only reward signal.
- Seeded match resets and JSONL trajectory recording.

The current environment is a deliberately compact baseline. It does not yet model articulated bodies, goal-net geometry or goalkeeper hand handling.

## Stage 2 — CPU self-play and restart safety (baseline implemented)

- Two independently parameterized shared-policy PPO teams trained in self-play on CPU.
- Terminal win/draw/loss reward only. GAE and value estimation are variance-reduction machinery, not extra reward terms.
- One authoritative checkpoint stores both policies, both optimizers, configuration, latest completed episode record and Python/NumPy/PyTorch/environment RNG states.
- Checkpoints are written through a temporary file and atomically replaced. Only complete matches are used for updates and checkpoints.
- Per-team checkpoints and optional historical snapshots are convenience exports; the combined training-state checkpoint is authoritative.
- JSONL logging is reconciled from the latest checkpoint on resume, covering a crash after checkpoint replacement but before its log append.
- Training supports a per-invocation `--minutes` budget and automatic resume from `training_state.pt`.

The test suite covers environment physics and rewards, PPO updates, fresh-run isolation, missing explicit resume checkpoints, log idempotency/recovery, and deterministic equivalence between uninterrupted and split/resumed training.

## Stage 3 — evidence of learning (first experiment done)

See [EXPERIMENT_01.md](EXPERIMENT_01.md). Open questions:

- Answered in [EXPERIMENT_02.md](EXPERIMENT_02.md): goalkeepers do emerge.
- Can passing emerge? Neither experiment shows any so far.
- What changes if the conceding team must take the kickoff, as in real futsal?
- Do Ember's and Tide's different shapes recur across more seeds?

## Stage 4 — competition and video (first version done)

- Done: past-opponent pool, tournament runner, highlight search, renderer, match audio, first video cut.
- Next: a stronger final act, commentary, and more varied camera work.

## Explicit non-goals for the zero-budget MVP

- No GPU dependency, cloud rental or Unity requirement.
- No scripted football tactics, passing bonuses, possession bonuses or approach-to-ball rewards.
- No fabricated improvement, manually staged highlights or claims of emergent skills without checkpoint-linked evidence.

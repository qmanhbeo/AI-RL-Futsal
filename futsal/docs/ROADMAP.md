# Futsal implementation roadmap

## Stage 1 — simulator (implemented)

- Planar circular players; 3D ball flight, ground bounce, wall rebound, spin and physical contact.
- Three starting locations per team (goalkeeper/defender/attacker); no movement locks.
- Continuous movement and kick controls; no scripted passes, positioning, automatic receiving or possession rewards.
- Match result is the only reward signal.
- Seeded, slightly varied kickoffs and JSONL trajectory recording.

**Pass conditions met locally:** tests for observations, action validation, wall rebound, goal detection, stamina, terminal rewards, seeded repeatability and PPO updates.

## Stage 2 — learning pilot (baseline implemented)

- Independent shared-weights PPO policy for each of two teams, trained in self-play on CPU.
- Terminal win/draw/loss reward only. GAE and value estimation are variance-reduction machinery, not extra reward terms.
- Per-team model and optimizer checkpoints, plus JSONL training logs.

**Important:** the initial implementation has only two teams and current-vs-current self-play. It does not yet implement a historical-opponent pool, a four-team league, resume-from-checkpoint CLI, frozen-checkpoint evaluation or calibrated opponent benchmarks. Training loss alone is not evidence of learning.

## Stage 3 — evidence before scale

- Add resume support and frozen historical opponents.
- Evaluate on fixed seeds against random policies and earlier checkpoints.
- Track outcomes, goal rates, pass-like transfers, spacing, turnovers and action distributions as diagnostics only; none enter the reward.
- Establish a CPU throughput benchmark before choosing a practical training volume.

## Explicit non-goals for the zero-budget MVP

- No GPU dependency, cloud rental or Unity requirement.
- No articulated bodies or animation-driven contact.
- No scripted football tactics, passing bonuses, possession bonuses or approach-to-ball rewards.
- No claim that distinct personalities, tricks, rivalries or spectacular play will emerge. Those are empirical outcomes, not guaranteed features.

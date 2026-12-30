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

## Stage 3 — establish evidence of learning (next)

- Benchmark CPU throughput and choose a practical experiment duration.
- Train in short, checkpoint-safe sessions while preserving run metadata and logs.
- Evaluate current policies against frozen historical checkpoints on fixed, recorded seeds, not only against the current self-play opponent.
- Track outcomes, goal rates, pass-like transfers, spacing, turnovers, stamina and action distributions as diagnostics only; none enter the reward.
- Compare multiple checkpoints and retain reproducible match trajectories for later inspection.
- Diagnose whether apparent gains are robust or are merely exploitation of a particular opponent or simulator weakness.

Training loss, a successful smoke test, or a visually plausible match is not evidence of learned football skill. A claimed behaviour must be reproducible from an identified checkpoint in a recorded match and assessed against frozen opponents.

## Stage 4 — competition and replay production (not implemented)

- Historical-opponent pools and evaluation tournaments.
- More complete futsal rules and goalkeeper handling where justified by observed limitations.
- Lightweight replay renderer driven only by recorded simulator trajectories.
- Curated video production showing actual checkpoint-linked behaviour, including failures as well as successful play.

## Explicit non-goals for the zero-budget MVP

- No GPU dependency, cloud rental or Unity requirement.
- No scripted football tactics, passing bonuses, possession bonuses or approach-to-ball rewards.
- No fabricated improvement, manually staged highlights or claims of emergent skills without checkpoint-linked evidence.

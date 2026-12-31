# Stamina and kick-off pilots (31 December 2026)

Checks of the paced stamina and futsal kick-off change (commit `056404d`) before a long run.
Measured with `experiments/stamina_check.py`, 40 matches of 120 s per row, seeds 7000-7039.

## The change

- Stamina changes by `0.094 - 0.219 * pace^3` per second, where pace is speed as a share of the
  top speed the player can reach now. A jog refills, about three-quarter pace breaks even,
  about 8 s flat out empties it, about 15 s of jogging refills it.
- An empty player keeps 75% of his top speed and acceleration (was 55%).
- The team that concedes kicks off; the opening kick-off is a coin toss. Before the kick everyone
  stays in his own half, the defending team stays 3 m from the ball and only the kicking team may
  play it. Not taken within 4 s, it passes to the other team.
- Players also see rivals' stamina and whose kick-off is pending: 51 observations, was 47.

## Trained pilots

Each pilot is `experiments/exp02.sh 3 SEED OUT` with `STAGE1_MINUTES=8 STAGE2_MINUTES=18
STAGE3_MINUTES=55`: 55 minutes of training on one core, so 37 minutes of full matches. The old-physics
pilot ran the same schedule on commit `cd6b9ec`. Checkpoints were not kept.

Mean speed, m/s, by quarter of the match:

| Pilot | 0-30 s | 30-60 s | 60-90 s | 90-120 s |
| --- | --- | --- | --- | --- |
| Old physics, seed 11 | 3.84 | 3.42 | 2.86 | 2.47 |
| New physics, seed 11 | 3.55 | 3.31 | 3.33 | 3.31 |
| New physics, seed 12 | 3.42 | 3.26 | 3.20 | 3.17 |

Kicks per second: old 0.30, 0.28, 0.26, 0.28; new seed 11 0.30, 0.29, 0.27, 0.27; new seed 12 0.35,
0.30, 0.30, 0.32.

Mean stamina and share of player-time under 5%:

| Pilot | 0-30 s | 30-60 s | 60-90 s | 90-120 s |
| --- | --- | --- | --- | --- |
| Old physics, seed 11 | 0.86, 0% | 0.58, 0% | 0.31, 3% | 0.09, 53% |
| New physics, seed 11 | 0.60, 18% | 0.41, 38% | 0.44, 36% | 0.43, 40% |
| New physics, seed 12 | 0.60, 17% | 0.31, 46% | 0.34, 45% | 0.36, 44% |

The old physics reproduces the late collapse within an hour of training. With the new physics speed
falls 7% from the first quarter to the last (old: 36%) and kicks stay level. Stamina no longer counts
down to zero, but players split: by player, mean stamina ranges from about 0.01 to 0.95, and roughly
four in ten player-seconds are spent nearly empty, running at up to 75% of top speed.

Kick-offs: 189 and 219 taken in 40 matches, none passed over for time; 17% and 19% led to a goal
within 5 s.

## Fixed behaviours (no training)

| Behaviour | Speed by quarter | Kicks/s by quarter | Mean stamina by quarter |
| --- | --- | --- | --- |
| `chase`: everyone sprints at the ball | 4.08, 3.95, 3.95, 3.96 | 0.24, 0.19, 0.20, 0.19 | 0.18, 0.00, 0.00, 0.00 |
| `pacer`: sprint within 6 m of the ball, else jog | 3.37, 3.22, 3.20, 3.22 | 0.24, 0.20, 0.20, 0.18 | 0.70, 0.51, 0.56, 0.55 |

## Open question

Whether to start the long run as is, or first try a costlier empty tank (for example 65% of top speed)
to make players keep a reserve, which would need another short pilot.

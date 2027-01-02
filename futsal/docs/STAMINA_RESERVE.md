# Stamina as a sprint reserve (31 December 2026)

The default physics since commit `2f20cdc`: `stamina_model="reserve"`, `movement="target"` and
`movement_curve=0.6`.
The earlier physics of commit `c7cfb69` is kept: `GameConfig(stamina_model="pace", movement="push")`,
or `--stamina-model pace --movement push` on the trainer (`PHYSICS="..."` for `exp02.sh`). With it, the
fixed-behaviour numbers below match [STAMINA_PILOTS.md](STAMINA_PILOTS.md) exactly. Checks:
`experiments/stamina_check.py` (`--stamina-model`, `--movement`).

## Why change

The pace model fixed the old late-match collapse, but in trained pilots about four in ten
player-seconds were spent nearly empty. Its recovery did not depend on how a player recovered, and
an empty player at full input sat exactly at break-even, so running on empty was a stable place to
live rather than a state to climb out of.

## The model, and where each part comes from

1. **Critical speed.** Endurance exercise has a threshold, critical power or, for running, critical
   speed, below which effort is sustainable; effort above it spends a fixed reserve, W′ (D′ in metres
   for running). Here critical speed is 60% of top speed and the reserve is 24 m run above it.
   Source: W′ balance, [Skiba et al. 2012](https://pubmed.ncbi.nlm.nih.gov/22382171/).
2. **Recovery depends on how far below the threshold a player is.** In the differential W′ balance
   model the reserve refills exponentially with time constant W′ / (CP − P): standing refills
   quickest, cruising near critical speed hardly at all. Here τ / (1 − effort / critical speed).
   Source: Skiba's differential model as written in
   [Weigend et al. 2022](https://arxiv.org/pdf/2108.04510).
3. **Two parts.** Recovery after hard exercise is bi-exponential: a fast part (about 36% of W′,
   τ about 15 s at low intensity, the phosphocreatine-like part) and a slow part (τ several minutes),
   both spent in proportion to what is left in each.
   Source: [Chorley et al. 2023](https://hira.hope.ac.uk/4141/1/European%20Journal%20of%20Sport%20Science%20-%202023%20-%20Chorley%20-%20A%20dynamic%20model%20of%20the%20bi%E2%80%90exponential%20reconstitution%20and%20expenditure.pdf);
   repeated-sprint fatigue, [Girard et al. 2011](https://pubmed.ncbi.nlm.nih.gov/21780851/).
   Here the fast part is 40% with τ 3 s standing and the slow part 60% with τ 15 s standing.
4. **Top speed follows the fast part.** Peak sprint power recovers as phosphocreatine does
   ([Bogdanis et al. 1995](https://pubmed.ncbi.nlm.nih.gov/7714837/)). Top speed and acceleration fall
   in a straight line with the fast part, to 50% of the fresh values when it is empty (a straight-line
   decline as in [Morton 1996](https://pubmed.ncbi.nlm.nih.gov/8854981/)). That is below critical
   speed, so an empty player recovers slowly even running flat out. A short breather restores a
   full-speed burst; deep tiredness shows as shorter bursts, because with the slow part low a sprint
   drains the fast part sooner.
5. **Accelerating costs extra.** Speeding up costs like running uphill (equivalent slope), which is
   how metabolic power is estimated in football. Here a gain in kinetic energy is charged so that a
   standing start to top speed spends 10% of a full reserve; slowing down costs nothing beyond the
   running itself. The gain is measured on speed smoothed over 0.4 s, as metabolic power is estimated
   from smoothed tracking data, so step-to-step wobble from exploration noise is free.
   Source: di Prampero et al. 2005 and [Osgnach et al. 2010](https://pubmed.ncbi.nlm.nih.gov/20010116/).
6. **Choosing a pace.** The movement input's length now sets a pace, a share of the top speed the player
   can reach now, and he accelerates towards it. The pace is the input's length to the power 0.6, so an
   input of 0.43 is critical speed and 0.69 is 80% of top speed. Before, any input over about half was
   a push to top speed, so trained players hardly ever eased off and pacing could not be learned.

**Compressed time.** A match lasts two minutes instead of 40 and has no substitutes, so the time
constants run faster than in people: the fast part about 5 times faster than Chorley's cyclists, the
slow part about 30 times. Overdoing it costs tens of seconds, not the rest of the match. Speeds are
scaled to the simulator's 5.4 m/s top speed.

**Observations.** Every player sees its own reserve, team-mates' and rivals' (as before) and, new, how
full the slow part of its own reserve is: 52 numbers. Rivals' reserves stay visible: a tired opponent
is easy to read on a real pitch, and it lets "run at the tired defender" emerge.

## Fixed behaviours (no training), 40 matches of 120 s, seeds 7000-7039

`chase` sprints at the ball all the time; `pacer` sprints within 6 m of the ball and otherwise moves
at 30% input (with the push movement that was a 3.5 m/s run; now it is 30% of top pace).

| Physics | Behaviour | Speed by quarter, m/s | Kicks/s by quarter | Mean stamina | Under 5% | Sprinting* |
| --- | --- | --- | --- | --- | --- | --- |
| pace, push | chase | 4.08, 3.95, 3.95, 3.96 | 0.24, 0.19, 0.20, 0.19 | 0.18, 0.00, 0.00, 0.00 | 68-99% | 23%, 0%, 0%, 0% |
| pace, push | pacer | 3.37, 3.22, 3.20, 3.22 | 0.24, 0.20, 0.20, 0.18 | 0.70, 0.51, 0.56, 0.55 | 5-13% | 27%, 18%, 18%, 18% |
| reserve | chase | 3.55, 3.09, 3.06, 3.07 | 0.32, 0.30, 0.31, 0.29 | 0.43, 0.18, 0.15, 0.14 | 0% | 14%, 0%, 0%, 0% |
| reserve | pacer | 2.51, 2.33, 2.30, 2.31 | 0.29, 0.25, 0.24, 0.27 | 0.72, 0.58, 0.55, 0.54 | 0% | 20%, 12%, 11%, 12% |

\* share of player-time above 80% of fresh top speed.

**Does pacing pay?** A fixed `interval` player sprints at the ball until the fast part of his reserve
is down to 30%, then moves at 45% pace (unless within 2 m of the ball) until it is back to 80%.
Against `chase`, 40 matches each way (seeds 9000-9039), goals for and against the interval team:

| Physics | Interval as team 0 | Interval as team 1 |
| --- | --- | --- |
| reserve, push movement | 145-181 | 165-201 |
| reserve, pace input, raw acceleration cost | 225-193 | 246-203 |
| reserve, pace input, smoothed cost (default) | 194-153 | 212-131 |

With the push movement pacing lost; with the pace input it wins, so pacing is a real decision.

## Trained pilots

Each pilot is `experiments/exp02.sh 3 SEED OUT` with `STAGE1_MINUTES=8 STAGE2_MINUTES=18
STAGE3_MINUTES=55`, one core each, three at once. Measured with `stamina_check.py`, 40 matches of
120 s, seeds 7000-7039, on the final team files. Rounds 2 and 3 were stopped early (training minutes
given) once their snapshots showed the problem the next round addresses. Checkpoints were not kept.

Mean speed (m/s) and share of time sprinting by quarter; mean stamina in the last quarter; share of
player-time under 5%:

| Round | Change | Seed | Speed | Sprinting | Stamina, last quarter | Under 5% |
| --- | --- | --- | --- | --- | --- | --- |
| Old pace physics | (STAMINA_PILOTS.md) | 11 | 3.55, 3.31, 3.33, 3.31 | not measured | 0.43 | 18-40% |
| 1 (55 min) | reserve, top speed from whole reserve | 11 | 2.94, 2.54, 2.53, 2.51 | 9%, 0%, 0%, 0% | 0.31 | 0% |
| | | 12 | 3.01, 2.67, 2.62, 2.63 | 9%, 0%, 0%, 0% | 0.27 | 0% |
| | | 13 | 3.21, 2.83, 2.79, 2.77 | 10%, 0%, 0%, 0% | 0.21 | 0% |
| 2 (33 min) | top speed from fast part, faster recovery | 11 | 2.94, 2.70, 2.63, 2.64 | 9%, 1%, 1%, 1% | 0.25 | 0% |
| | | 12 | 2.89, 2.62, 2.59, 2.56 | 9%, 1%, 1%, 1% | 0.29 | 0% |
| | | 13 | 2.74, 2.53, 2.49, 2.48 | 6%, 1%, 1%, 1% | 0.31 | 0% |
| 3 (32 min) | pace input | 11 | 2.15, 2.00, 1.99, 2.00 | 1%, 0%, 0%, 0% | 0.40 | 0% |
| | | 12 | 2.11, 1.93, 1.92, 1.90 | 1%, 0%, 0%, 0% | 0.46 | 0% |
| | | 13 | 2.15, 2.00, 1.98, 1.97 | 1%, 0%, 0%, 0% | 0.42 | 0% |
| 4 (55 min) | smoothed acceleration cost | 11 | 2.37, 2.35, 2.32, 2.30 | 3%, 1%, 1%, 1% | 0.61 | 0% |
| | | 12 | 2.95, 2.65, 2.60, 2.58 | 8%, 1%, 1%, 1% | 0.44 | 0% |
| | | 13 | 2.76, 2.56, 2.49, 2.49 | 7%, 2%, 2%, 2% | 0.49 | 0% |
| 5 (55 min) | curved pace input (default) | 11 | 2.79, 2.59, 2.55, 2.56 | 5%, 1%, 1%, 1% | 0.48 | 0% |
| | | 12 | 2.84, 2.65, 2.57, 2.55 | 6%, 1%, 1%, 1% | 0.46 | 0% |
| | | 13 | 2.84, 2.68, 2.64, 2.62 | 6%, 1%, 1%, 1% | 0.43 | 0% |

Kicks per second stayed level in every round (0.23-0.33 throughout, no trend) and kick-offs were
taken almost every time. In rounds 1 and 2, 77% of sampled movement inputs were above the half that
already meant top speed: players never eased off. In round 3 they did ease off, but every upward
wobble of speed was charged as an acceleration: replaying a round-3 snapshot with the smoothed cost
raised last-quarter stamina from 0.41 to 0.62, speed from 2.0 to 2.3 m/s and sprinting from 0.1% to 1.1%.

Round 4: from the second quarter to the last, speed falls 2-3% and kicks stay
level; from the first quarter to the last speed falls 3%, 13% and 10% (old pace physics 7%, old
countdown 36%). Nobody spends time near empty (old pace physics about 40%), and players keep about
half their reserve late in the match. Stamina is spent and refilled, but gently: 0.3-0.7 falls from
above 0.7 to below 0.4 per player per match. What has not appeared yet is the burst: after the
first quarter players sprint 1-2% of the time, and they run slower overall than with the pace physics
(2.3-2.6 m/s against 3.3). The fixed `interval` test shows that pacing and bursting pay under this
physics; 37 minutes of full matches is not enough to tell whether a long run learns it. Kick-offs
were passed over for time 10-16% of the time (none with the pace physics).

Round 5, the default physics, makes a sprint easier to choose with the curved pace input. From the
second quarter to the last, speed falls 1-4% and kicks stay level; from the first quarter to the last
speed falls 8-10%. Play is faster than in round 4 and more alike across seeds (2.55-2.62 m/s in the
last quarter), nobody spends time near empty, and kick-offs are taken again (4 of 560 passed over).
Sprinting is unchanged: 5-6% of the time in the first quarter, about 1% after. With fixed behaviours
pacing still outscores chasing (205-155 and 211-142). Whether trained players learn to bank the
reserve for bursts is still open after 37 minutes of full matches.

## Final run (1 January 2027)

Three seeds (11, 12, 13) of `experiments/exp02.sh 3 SEED RUN`, one core each: stages 1 and 2 as
in experiment 02 (15 and 40 minutes), stage 3 of 2-minute matches to 2 hours, then, at Manh's
choice, stage 4 of 30-second matches with the reserve halved to 12 m (`STAGE4_MINUTES`, branched
from stage 3, 128 matches per update). Checkpoints were copied every 10 minutes to the project's
shared folder.

**2-hour check (2-minute matches).** Players sprinted 9-10% of the time in the first 30 seconds
and under 1% after; speed 2.7-2.9 m/s after the first quarter, kicks level, nobody near empty,
3-6.5 goals a match. The switch to 30-second matches keeps the lively first part.

**Why 12 m.** Fixed behaviours in 30-second matches, 320 matches, goals for the pacing
`interval` team against `chase`: full 24 m reserve 345-388 (the reserve lasts a chaser the whole
match), 12 m 361-339, 8 m 308-327.

**Has learning levelled off?** `experiments/progress_check.py`: the newest players of a seed
against their own snapshots, 200 30-second matches in each colour; share of points, mean of the
two colours:

| Training time | Seed 11, vs 30 min earlier | Seed 12 | Seed 13 |
| --- | --- | --- | --- |
| 4 hours (2 h of 30-second matches) | 0.56 | 0.56 | 0.65 |
| 5 hours | 0.53 | 0.59 | 0.50 |
| 6 hours | 0.53 (0.57 vs 1 h earlier) | 0.55 (0.59) | 0.51 (0.52) |

Seeds 11 and 13 stopped at 6 hours; seed 12 trained on.

**What the 6-hour players of seed 12 do** (`styles.py`, 300 matches of 30 s): each team has a
keeper (in goal 95% and 84% of the match), a striker (1.2 and 0.9 goals a match) and a midfielder
who lofts every kick. Players sprint 5-8% of each match, and nobody finishes near empty. 2.4 goals
a match, about four in ten straight from kick-off, which the kick-off rule allows (as in futsal).

**The video.** `experiments/exp03_clips.sh RUN FINAL_DIR` records the clips and
`experiments/exp03_video.py` cuts them (5 minutes 57 seconds; every match shown is a full 30-second match). The match of the day was ranked
first of 400 by `find_final.py`, whose score favours open-play goals, saves, late goals and lead
changes over runs of kick-off goals: a 3-2 with two saves, two late equalisers and a winner straight
from kick-off with one second left.

## A gap in the body physics (2 January 2027)

Manh noticed the ball sometimes seemed to go through the goalkeeper. It did. Players blocked the
ball only below 1.0 m, though they are drawn 1.8 m tall, and a fast shot could pass through a body
between two substeps without touching it (0.4 m per substep at 16 m/s). Replaying 300 matches of
the 6-hour seed-12 players: 95% of their goals came with the ball above 1 m at some point, so the
"lofts every kick" style largely exploits the gap. With the whole body blocking up to 1.8 m and
swept contacts (`ball_block_height=1.8`, `swept_contacts=True`, now the default), the same
players score 1.17 goals a match instead of 2.35. `ball_block_height=1.0, swept_contacts=False`
reproduces the earlier physics; the checkpoints so far were trained on it and need retraining to
play the fixed physics well.

## Retrained on the fixed physics (2 January 2027)

Same schedule as the final run, three seeds (11, 12, 13): `STAGE3_MINUTES=120 STAGE4_MINUTES=360
bash experiments/exp02.sh 3 SEED RUN`, about 4,020 updates each.

- At 2 hours (40 matches of 120 s): balls above 1 m gave 14-60% of goals (95% before the fix),
  4.3-5.0 goals a match, nobody near an empty reserve; sprinting about 8-10% of the time in the
  first 30 seconds and about 1% after.
- At 6 hours (`experiments/progress_check.py`, 300 matches a colour, 30 s, reserve 12 m), the
  newest players' share of points against their own snapshots from 1 hour / 30 minutes earlier:
  seed 11 60% / 58%, seed 12 50% / 50%, seed 13 60% / 56%. Seed 12 has levelled off; 11 and 13
  still gain slowly.
- Balance over the last 50 updates: seed 11 is the most even (team 0 wins 40%, draws 45%,
  1.35 goals a match); in seed 12 team 0 wins 78% (2.5 goals a match); seed 13 scores 0.9 a match.
- Seed 11's final players (styles, 400 matches): 0.93 goals a match, 23% of them straight from
  kick-off (about 40% before the fix). Team 0: one player stays nearest its goal and lofts 99% of
  kicks, one hides in the corner by its own goal line, one scores 0.45 a match (44% from
  kick-off). Team 1: one drifts forward and rarely kicks, one lofts 94% of kicks, one defends
  and kicks the most (3.3 a match). Its best matches have more saves and lead changes than seed
  12's, so the video uses seed 11 (`experiments/exp03_clips.sh`).

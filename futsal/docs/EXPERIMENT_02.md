# Experiment 02: a network for every player

Does giving each player its own network stop the swarm seen in experiment 01?
Runs used `experiments/exp02.sh` at commit `7efa8ef`, one CPU core each. All arms
also raised the full-match discount to 0.999, because at 0.995 an early goal was
worth almost nothing by full time, and kept a floor on action randomness.

## Shape after about 100 minutes (seed 7, 60 matches)

| Measure | Exp 01 Tide (53 min) | Shared: team 0 / 1 | Separate: team 0 / 1 |
| --- | --- | --- | --- |
| Mean distance between team-mates | 2.0 m | 12.7 / 3.9 m | 18.0 / 16.7 m |
| All three within 3 m of each other | 76% | 8% / 40% | 0% / 0% |
| Someone within 4 m of own goal centre | 9% | 83% / 9% | 79% / 64% |

Both separate-network teams spread out and kept a goalkeeper. One shared-network
team did too, so separate networks are not strictly required, and the longer
discount probably contributed. That was not tested on its own.

A second separate-network run (seed 11, 117 minutes) also spread out, and one
team guarded its goal 94% of the time. In seed 7, team 0's guarding later fell to 26%.

## Strength

Separate networks learn more slowly. At equal time (about 100 minutes) they won
229, drew 165 and lost 406 against the shared-network teams. At 160 minutes they
were slightly ahead of the shared teams at 100: 207 wins, 97 draws, 176 losses.

## Reward for goals instead of the result

Branched from the same stage 2 checkpoint, both arms at about 100 minutes. Goal rewards won
227, drew 88 and lost 165 against result rewards, but did worse against the
shared-network teams (90-91-299, a 28% point share, against 39% for result
rewards). No clear winner from one seed, so match result stays the default.

## Has it settled?

No. The rule set beforehand was to stop when neither team gained more than 0.05 points per
match (win 1, draw 0.5) over 30 minutes, twice running. The seed 11 run was
checked with 400 matches per pairing and stopped at a cap of 480 minutes without
meeting it. Gains, team 0 / team 1:

| Minutes | Gain | Minutes | Gain |
| --- | --- | --- | --- |
| 90-120 | 0.11 / 0.18 | 270-300 | 0.05 / 0.13 |
| 120-150 | 0.12 / 0.05 | 300-330 | 0.12 / 0.17 |
| 150-180 | 0.15 / 0.22 | 330-360 | 0.08 / 0.02 |
| 180-210 | 0.15 / 0.13 | 360-390 | -0.04 / 0.20 |
| 210-240 | 0.04 / 0.03 | 390-420 | 0.06 / 0.03 |
| 240-270 | 0.23 / 0.08 | 420-450 | 0.10 / 0.13 |

In self-play each side keeps adapting to the other, so a plateau may never come.

## A discovery and its counter (seed 11)

Around 250-335 minutes, team 0's player 3 learned to chip the ball off the side
wall and into the goal directly from kickoff. The rules let either side take a
kickoff, so a scoring team can go again: in one match he scored six in 18 seconds.
By 390 minutes the goals had almost stopped. Swapping frozen checkpoints shows
team 1 learned to stop it (150 matches each):

| Team 0 from | Team 1 from | Player 3's kickoff goals |
| --- | --- | --- |
| 272 min | 272 min | 144 |
| 272 min | 387 min | 1 |
| 272 min | 472 min | 0 |
| 387 min | 272 min | 136 |
| 472 min | 272 min | 51 |

At 387 minutes team 0 could still do it against the older team 1. Team 1's player 3
made the difference: his share of first kicks after team 1's own goals rose from 0% to
41-45%, and he stands on the centre spot when kicking becomes legal.
Before this he had barely touched the ball.

## Passing

`futsal_sim.passing` compares each kick's direction with team-mates' real positions
and with their positions at other kicks from the same spot. Across 150 matches at
the final checkpoint, no player aimed at team-mates more than chance (largest z: 1.1).

## Names and clips

Players were numbered during training. Names in the video describe behaviour
measured afterwards with `futsal_sim.styles`. Clips were chosen for the story; the
full match is the most dramatic of 150 between the final checkpoints, which team 0 won 26 of.
Redraw it with `experiments/exp02_video.py --data <futsal-exp02-data checkout>`.

Data: `futsal-exp02-data` branch.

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

Not by the rule set beforehand: stop when neither team gains more than 0.05 points
per match (win 1, draw 0.5) over 30 minutes, twice running. In seed 7 the gains fell from about 0.2 at 100
minutes to about 0.06 at 280. With 150 matches per pairing, a gain of 0.06 is close to
noise, so learning is slow but not shown to have stopped. Seed 11 was still
gaining about 0.1 at 117 minutes.

Data: `futsal-exp02-data` branch.

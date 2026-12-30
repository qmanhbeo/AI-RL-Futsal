# Experiment 01: outcome-only self-play

Two independent runs (seeds 7 and 11), each training two teams for about 55
minutes on one CPU core. Reward was only win, draw or loss.

| Team | Checkpoint |
| --- | --- |
| Ember, Tide | seed 7, stage 3, episode 540, teams 0 and 1 |
| Volt, Grove | seed 11, stage 3, episode 560, teams 0 and 1 |

Stages 1 and 2 ran on commit `3119b51` and stage 3 on `26f6bc0`, as stamped in each
checkpoint. Stage 2 is marked `-dirty` because replay tools were being edited
meanwhile; the simulator and trainer are identical in both commits.
Checkpoints, logs, replays and evaluation files are on the `futsal-exp01-data` branch.

## Did they improve?

Frozen snapshots played 100 full 120-second matches per pairing, on seeds not
used in training. Each cell is team 0's wins-draws-losses, for seed 7:

| Team 0 (minutes) | v 0 | v 6 | v 11 | v 17 | v 39 | v 53 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0-100-0 | 1-96-3 | 3-23-74 | 1-7-92 | 0-1-99 | 0-0-100 |
| 6 | 15-79-6 | 20-57-23 | 13-19-68 | 0-11-89 | 0-3-97 | 0-0-100 |
| 11 | 66-23-11 | 46-36-18 | 19-24-57 | 12-14-74 | 1-0-99 | 0-0-100 |
| 17 | 91-5-4 | 86-6-8 | 55-21-24 | 35-17-48 | 0-3-97 | 1-1-98 |
| 39 | 98-1-1 | 98-2-0 | 100-0-0 | 94-4-2 | 33-17-50 | 17-10-73 |
| 53 | 100-0-0 | 100-0-0 | 98-2-0 | 94-5-1 | 41-21-38 | 24-17-59 |

Seed 11 shows the same pattern. The final teams' combined record against
untrained opponents is 398 wins, no draws and 2 losses. Gains after 39 minutes are small.

## What they learned

- **Going to the ball.** The nearest player's movement towards it (1 = directly, at full effort) rose from about 0 to 0.46 by episode 280.
- **Finishing.** Matches starting with a near-goal chance ended in a goal 7-11% of the time untrained, and 55% at episode 280.
- **Different shapes.** Over 60 matches, two of Tide's players averaged 1.9 m apart and two of Ember's 5.6 m. Ember also ran slower and finished with about a third of its stamina; Tide finished with none.

- **A kickoff exploit.** In the 1,200 league matches below, Tide's player 3 scored 500 goals with the first kick after a restart: 29% of Tide's goals, usually lofted (median peak 2.0 m). The other teams' shares were 11%, 2% and 1%. In 300-match samples at episodes 200 and 440, Tide's share was 5% and 9%, so most of it appeared after 39 minutes. Why only Tide found it is untested.

## What they did not learn

- **Goalkeeping.** The deepest player averages 7.5-12 m from their own goal, so shots from 25-30 m go in.
- **Passing, as far as we can tell.** Consecutive kicks by team-mates are common, but a pack around the ball produces those by accident. No test here separates them from intent.

## Cup and league

The cup's seeds (2026, 3026, 4026 onwards) were fixed before play. Grove beat Volt
2-0 and Tide 2-0 in best-of-three series. A round robin then gave each team 600 matches:

| Team | Won | Drawn | Lost |
| --- | --- | --- | --- |
| Tide | 327 | 120 | 153 |
| Grove | 299 | 118 | 183 |
| Volt | 168 | 128 | 304 |
| Ember | 165 | 116 | 319 |

## What made learning possible

1. The original setup scored 6 goals in 148 training matches: almost no result to learn from. Batching, sudden-death matches and near-goal starts fixed that.
2. Agents then learned to shoot but not to chase. Pitch-scaled inputs made a ball 0.6 m away look like 0.02. Adding unit directions and closeness fixed it.
3. The old physics never let a lofted kick leave the ground and let fast shots pass through bodies.

## Reproduce

    bash experiments/exp01.sh 7 checkpoints/exp01/seed7
    bash experiments/exp01.sh 11 checkpoints/exp01/seed11

Training is time-limited, so another machine will complete a different number of
episodes and get different teams. To redraw the video from the recorded replays:

    git worktree add ../exp01-data origin/futsal-exp01-data
    python experiments/exp01_video.py --data ../exp01-data --out runs/video/futsal.mp4

Clips were chosen for entertainment. The full match in the video, Tide 7-6 Volt
(`league/tide_volt_40078.jsonl`), was picked as the most dramatic of the 1,200
league matches. The tables above were not selected.

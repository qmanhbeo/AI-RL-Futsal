# Handoff: futsal RL project (31 December 2026)

## The goal

A captivating YouTube video of agents that genuinely learned 3v3 futsal, with a
link to this repo for reproducibility. The video is the deliverable; the code
serves it. No scripted tactics, staged clips or invented improvement: every
behaviour shown must replay from an identified checkpoint.

## Asked for next, not started

1. **Fix stamina.** The owner's words: it was meant to stop players always sprinting, but
   now it stops them moving in the last minutes, which is much less entertaining.
2. **Fix visual bugs, especially depth.** He asked for frames to be sampled from the
   video and the bugs identified by inspection. That inspection is done; see below.

Neither has any code yet. Stamina changes the physics, so it needs new training
and a new video. The renderer fixes work on existing replays.

## Where everything is

- Repo: `qmanhbeo/RL-projects` (private), project in `futsal/`
- Work branch: `codex/futsal-cpu-foundation`. Draft PR #2, open. CI passed on `f9d50f5`, the last code commit.
- `main` is at `b32a212`: PR #1 was merged while CI was failing, so `main` still has a bug that erases the training log. PR #2 fixes it.
- `futsal-exp01-data`: checkpoints and replays for the first two videos.
- `futsal-exp02-data`: the current cast, in `nets3_seed11/stage3`, plus `clips/` and `eval/`. Do not merge either data branch.
- Results: `docs/EXPERIMENT_01.md`, `docs/EXPERIMENT_02.md`. Commands: `README.md`.
- Videos are not in the repo. The latest, `futsal-learning-story.mp4` (5:13), is in the old chat. To redraw it, from `futsal/`:

      git worktree add ../../exp02-data origin/futsal-exp02-data
      pip install -e ".[dev,video]"
      python experiments/exp02_video.py --data ../../exp02-data --out runs/video/futsal.mp4

  This needs `ffmpeg`. `--preview` saves one still per scene; `--only 12 13` redraws chosen scenes.

## What exists

- `env.py` batched simulator, `ppo.py`, `train.py` (resumable, crash-safe)
- `stability.py` has learning settled, `styles.py` what each player does, `passing.py` are passes deliberate
- `tournament.py`, `highlights.py`, `match.py` play and record
- `render.py`, `montage.py`, `sound.py` build video from replays only
- Current cast: seed 11, one network per player, 8 hours on one CPU core, final snapshot 2320

| | Real Sosobad (blue, team 0) | Pathetico Madrid (red, team 1) |
| --- | --- | --- |
| 1 | Route One: keeper who scores from his own end | The Wall: guards his goal 90% of the match |
| 2 | Workhorse: most kicks and goals for Blue | Ball Hog: 9 in 10 Red goals |
| 3 | Panenka: found the kickoff bank shot | Spoiler: learned to stop it |

Their story: own goal at 6 minutes, a goalkeeper at 1 hour, the kickoff trick at 4.5
hours (144 goals in 150 matches), and Red's counter by 7.75 hours (0 in 150). Learning
had not settled at the 8-hour cap. Nobody passes on purpose.

## Task 1: stamina

Measured over 40 matches between the final checkpoints:

| Match time | Mean stamina, six players | Mean speed, m/s | Kicks per second | Players under 5% stamina |
| --- | --- | --- | --- | --- |
| 0-15 s | 0.91-0.95 | 3.3-4.8 | 0.40 | 0% |
| 60-75 s | 0.20-0.53 | 2.9-3.2 | 0.30 | 0% |
| 90-105 s | 0.00-0.31 | 2.4-2.8 | 0.26 | 63% |
| 105-120 s | 0.00-0.20 | 2.3-2.7 | 0.25 | 73% |

Why it fails (`GameConfig` and `_move_players` in `env.py`):

- **It is a one-way countdown.** Any movement effort above 0.2 drains, and recovery needs effort of 0.2 or less. Players are that still only 3% of the time.
- **Recovery is too slow to be worth it:** 0.00065 per step, against a drain of up to 0.0014.
- **Drain is linear in effort,** so jogging a distance costs about as much as sprinting it. Pacing gains nothing.
- **Empty means crippled:** reachable top speed falls from 5.4 to 3.0 m/s.

Suggested design, untested:

- Make effort cost steeply convex, for example net change = recovery - drain x effort^3, so a jog breaks even and only sprints cost. Bursts then become the decision.
- Refill in roughly 10-20 seconds of jogging and empty in roughly 6-10 seconds of sprinting, so it cycles many times per match.
- Raise the empty-tank speed to around 75-80% of full.
- Consider letting players see rivals' stamina. They see only their own and team-mates'. This changes the observation size.

Check before a long run: speed and kicks per second should stay about level from first to
last quarter, stamina should rise and fall, and few players should sit near zero. Check
with trained pilots as well as fixed actions, because the policies choose the effort.

Things to watch:

- Resume refuses changed values of existing settings, but only compares settings present in both configs. A newly added stamina field would not be caught.
- Old checkpoints were trained on the old physics. Their recorded replays still render, but re-running them after the change gives different matches. Commit `f9d50f5` keeps the old behaviour.
- Expect a new cast. Use placeholders (`blue`, `red`), then name players from `styles.py` after training: the owner's explicit choice.

## Task 2: visual bugs

Found by inspecting 16 frames of the current video plus goal close-ups, and reading `render.py`.
Times are positions in the video.

**Depth**

1. **Ball in the net is drawn over the post, net and end wall.** `draw_back` paints goals and walls before everything else. Draw goal parts and walls in depth order with players and ball.
2. **Players slide through the goal line after a goal.** The hold in `timeline` extrapolates positions without the pitch limits, so The Wall ends up inside his net. Clamp them.
3. **The ball bounces off thin air.** Walls are drawn 0.75 m high, but the simulator's have no top: 23 of 64 side-wall rebounds in three sampled replays were above the drawn board (0:01, 1:40). It looks as if the ball flies into the crowd and returns. Draw tall glass or netting, and add an impact mark.
4. **The ball trail is always behind players,** even when the ball is nearer (1:00). It also has sharp kinks at bounces and kicks, because replays hold 10 positions a second.
5. **Height is hard to read.** The ball's shadow is small and faint, and nothing links it to the ball.
6. **The crowd is painted flat on the floor.** Spectators look like discs lying down, the stand ends abruptly, and there is empty void behind the goals and near touchline. Build a raked stand.
7. **Players near a corner or end wall appear to stand outside it** (0:52), because bodies overhang the low wall and there is no near wall for reference.

**Readability**

8. **Players and ball can disappear under the scoreboard** when play is at the far side (1:00). Keep the action below it when framing.
9. **The yellow ring marks the last kicker, not possession.** It stays on a player long after the ball has gone (3:35).
10. **Stamina bars are a fixed pixel size** and collide with the mohawk and name. Names overlap in crowds (3:10).
11. **Players tilt too much,** often looking as if they are falling over at jogging speed. Check `lean`.
12. **Facing arrows float apart from the feet.**
13. **The small checkpoint label is unreadable over the crowd.** Give it a panel.

**Commentary**

14. "X wins it for Y" fires on any change of kicker, including a keeper's clearance.

Test each fix on the same replay moment, before and after. `clips/final_9034.jsonl` at
77-87 s covers goals, saves and wall shots; `clips/e1400_9029.jsonl` at 56-76 s covers high rebounds.

## What the owner has decided

- **Reward:** win +1, draw 0, loss -1. Goal rewards were tried and showed no clear advantage.
- **Teams:** two teams, six players, one network each, because six names are easier to follow.
- **Names:** placeholders during training, chosen from measured style afterwards.
- **Video:** open by saying plainly what agents see, can do and are rewarded for. Include a full match. Do not cut too much.
- **Working style:** do the work in the repo, make sensible engineering choices without asking about small details, never merge the PR unless asked, and be honest about what was tested. CPU only, no paid compute.

## Open questions

- Should the conceding team take the kickoff, as in real futsal? Today either side can, which made Panenka's six in a row possible. He has not decided.
- Who narrates? A script timed to the video was offered; no answer yet.
- The end card links to this repo, which is private. Viewers get a 404 until he makes it public.

## Suggested order

1. Fix the renderer and redraw a short clip from an existing replay for the owner to check.
2. Change stamina, add tests, and calibrate with short pilot runs.
3. Get his answer on the kickoff rule before the long run, since it also changes the physics.
4. Train with `experiments/exp02.sh 3 SEED OUTPUT`. The last run took 8 hours. Back up checkpoints to a data branch as it goes.
5. Measure styles, name the players, find the story, build the video.

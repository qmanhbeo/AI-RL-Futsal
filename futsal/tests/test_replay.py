import json

import numpy as np
import pytest

from futsal_sim.env import BatchFutsalEnv, GameConfig
from futsal_sim.evaluate import play_matches
from futsal_sim.highlights import goal_events
from futsal_sim.match import write_replay
from futsal_sim.ppo import TeamPolicy


def policies():
    import torch
    torch.manual_seed(0)
    return [TeamPolicy(BatchFutsalEnv.OBSERVATION_SIZE) for _ in range(2)]


def test_same_arguments_replay_the_same_match():
    teams, config = policies(), GameConfig(match_seconds=2.0)
    first = play_matches(teams, [5, 6], config, record=True)[2]
    second = play_matches(teams, [5, 6], config, record=True)[2]
    assert first == second
    assert first[0] != first[1]
    assert len(first[0]) == config.max_steps + 1


def frame(step, score=(0, 0), kicker=-1, ball=(0.0, 0.0, 0.11), velocity=(0.0, 0.0, 0.0)):
    return {"step": step, "time": step * 0.1, "score": list(score), "kicker": kicker, "ball_position": list(ball),
            "ball_velocity": list(velocity), "ball_spin": 0.0, "player_positions": [[0.0, 0.0]] * 6,
            "player_velocities": [[0.0, 0.0]] * 6, "stamina": [1.0] * 6}


def test_goal_events_attribute_assists_and_own_goals():
    frames = [frame(0), frame(1, kicker=0), frame(2, kicker=2, ball=(10.0, 0.0, 0.11), velocity=(12.0, 0, 0)),
              frame(3, (1, 0)), frame(4, (1, 0), kicker=1), frame(5, (1, 1))]
    goal, own = goal_events(frames, GameConfig())
    assert (goal["team"], goal["scorer"], goal["assist"], goal["own_goal"]) == (0, 2, True, False)
    assert goal["distance"] == pytest.approx(5.0)
    assert (own["team"], own["scorer"], own["own_goal"]) == (1, 1, True)


def test_render_timeline_shows_the_ball_crossing_the_line(tmp_path):
    render = pytest.importorskip("futsal_sim.render")
    frames = [frame(0), frame(1, ball=(14.5, 0.3, 0.11), velocity=(10.0, 0, 0)), frame(2, (1, 0))]
    write_replay(tmp_path / "r.jsonl", frames, GameConfig(), 1, [{}, {}])
    header, loaded = render.load_replay(tmp_path / "r.jsonl")
    assert loaded == json.loads(json.dumps(frames))
    states = render.timeline(header, loaded, 0, 1, 1.0, 1.0)
    held = [s for s in states if "goal" in s]
    assert len(held) == render.FPS and held[-1]["ball_position"][0] > 15.0 and held[0]["goal"] == 0
    image = render.MatchRenderer(header, ("ember", "tide")).draw(held[-1], 0)
    assert image.shape == (1080, 1920, 3) and np.ptp(image) > 100


def test_save_is_credited_only_when_a_defender_stops_a_shot_on_target():
    render = pytest.importorskip("futsal_sim.render")
    before = frame(0, ball=(12.0, 0.2, 0.11), velocity=(10.0, 0.0, 0.0))
    after = frame(1, ball=(12.9, 0.2, 0.11), velocity=(-2.0, 1.0, 0.0))
    assert render.saved_by(before, after, 15.0, 1.5) is None  # nobody near: it hit something else
    after["player_positions"] = [[0.0, 0.0]] * 3 + [[13.4, 0.2], [0.0, 0.0], [0.0, 0.0]]
    assert render.saved_by(before, after, 15.0, 1.5) == 3
    wide = frame(0, ball=(12.0, 5.0, 0.11), velocity=(10.0, 0.0, 0.0))
    assert render.saved_by(wide, after, 15.0, 1.5) is None

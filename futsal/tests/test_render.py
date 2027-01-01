import numpy as np
import pytest

from futsal_sim.env import GameConfig

render = pytest.importorskip("futsal_sim.render")
HEADER = {"config": {**GameConfig().__dict__}, "teams": [], "seed": 0}


def state(ball=(0.0, 0.0, 0.11), players=None, velocity=(0.0, 0.0, 0.0), kicker=-1, time=10.0, **extra):
    players = np.array(players if players is not None else [[-12, 0], [-6, -3], [-2, 3], [12, 0], [6, -3], [2, 3]], float)
    return {"player_positions": players, "player_velocities": np.zeros((6, 2)), "ball_position": np.array(ball, float),
            "ball_velocity": np.array(velocity, float), "stamina": np.ones(6), "time": time, "score": [0, 0],
            "kicker": kicker, **extra}


def tick(step, ball, velocity, players=None, kicker=-1, score=(0, 0), player_velocities=None):
    players = players if players is not None else [[-12, 0], [-6, -3], [-2, 3], [12, 0], [6, -3], [2, 3]]
    return {"step": step, "time": step * 0.1, "score": list(score), "kicker": kicker, "ball_position": list(ball),
            "ball_velocity": list(velocity), "player_positions": players,
            "player_velocities": player_velocities or [[0.0, 0.0]] * 6, "stamina": [1.0] * 6}


def test_ball_in_the_net_is_drawn_behind_the_posts_and_on_the_pitch_in_front(monkeypatch):
    order = []
    painter = render.MatchRenderer(HEADER, ("blue", "red"))
    monkeypatch.setattr(painter, "_ball", lambda *a: order.append("ball"))
    monkeypatch.setattr(painter.arena, "draw_goal_front", lambda *a: order.append("posts"))
    painter.draw(state(ball=(15.6, 0.2, 0.3)), 0)
    assert order.index("ball") < order.index("posts")
    order.clear()
    painter.draw(state(ball=(14.0, 0.2, 0.3)), 1)
    assert order.index("ball") > max(i for i, item in enumerate(order) if item == "posts")


def test_players_stay_on_the_pitch_while_a_goal_is_held():
    running = [[0.0, 0.0]] * 3 + [[6.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    near_line = [[-12, 0], [-6, -3], [-2, 3], [14.5, 0.0], [6, -3], [2, 3]]
    frames = [tick(0, (14.8, 0, 0.11), (12, 0, 0), near_line, player_velocities=running),
              tick(1, (0, 0, 0.11), (0, 0, 0), score=(1, 0))]
    held = render.timeline(HEADER, frames, 0, 1, 1.0, 1.0)
    limit = 15.0 - HEADER["config"]["player_radius"]
    assert max(abs(s["player_positions"][3][0]) for s in held) <= limit + 1e-9


def test_ball_follows_its_arc_between_recorded_ticks():
    g, dt = 9.81, 0.1
    a = tick(0, (0, 0, 1.0), (5, 0, 3.0))
    b = tick(1, (0.5, 0, 1.0 + 0.3 - 0.5 * g * dt * dt), (5, 0, 3.0 - g * dt))
    mid = render._ball_between(a, b, 0.5, dt, 0.11, g)
    assert mid[2] == pytest.approx(1.0 + 3.0 * 0.05 - 0.5 * g * 0.05 ** 2)
    assert mid[2] > (a["ball_position"][2] + b["ball_position"][2]) / 2  # above the straight chord


def test_rebound_above_the_boards_is_marked_on_the_glass():
    half = np.array([15.0, 8.0])
    a = {"ball_position": np.array([2.0, 7.4, 2.2]), "ball_velocity": np.array([1.0, 9.0, 0.5])}
    b = {"ball_position": np.array([2.1, 7.6, 2.2]), "ball_velocity": np.array([1.0, -5.0, 0.0])}
    x, y, z, _ = render.wall_bounce(a, b, half, 1.5, 2.0, 0.1)
    assert y == 8.0 and z > render.Arena.BOARD
    goal = {"ball_position": np.array([14.6, 0.0, 0.5]), "ball_velocity": np.array([9.0, 0.0, 0.0])}
    post = {"ball_position": np.array([14.8, 0.0, 0.5]), "ball_velocity": np.array([-4.0, 0.0, 0.0])}
    assert render.wall_bounce(goal, post, half, 1.5, 2.0, 0.1) is None  # in the goal mouth: not a wall


def test_ring_marks_the_player_on_the_ball_not_the_last_kicker():
    painter = render.MatchRenderer(HEADER, ("blue", "red"))
    painter.draw(state(ball=(-2.0, 2.5, 0.11), kicker=2), 0)
    for k in range(1, 12):  # the ball has gone; player 4 now has it at his feet
        painter.draw(state(ball=(6.3, -3.0, 0.11)), k)
    assert painter.ring[2] < 0.1 and painter.ring[4] > 0.9


def test_framing_keeps_a_high_ball_at_the_far_side_below_the_scoreboard():
    painter = render.MatchRenderer(HEADER, ("blue", "red"))
    players = [[-12, 0], [-6, 6], [0, 7.5], [12, 0], [1, 7.0], [2, 3]]
    for k in range(40):
        painter.draw(state(ball=(0.5, 7.6, 2.5), players=players), k)
    top = painter.cam.project([(0.5, 7.6, 2.9)])[0, 1]
    assert top >= render.MatchRenderer.CLEAR_TOP - 1


def test_a_keeper_clearance_is_not_called_winning_the_ball():
    keeper = tick(0, (-13.5, 0.5, 0.11), (-6, 0, 0), [[-14, 0], [-6, -3], [-2, 3], [3, 0], [6, -3], [2, 3]])
    assert render.turnover([keeper], 0, 15.0) == "clear"
    loose = tick(0, (0, 0, 0.11), (-6, 0, 0), [[-1, 0], [-6, -3], [-2, 3], [9, 0], [6, -3], [5, 3]])
    assert render.turnover([loose], 0, 15.0) is None
    tackle = tick(0, (0, 0, 0.11), (0, 0, 0), [[-1, 0], [-6, -3], [-2, 3], [0.6, 0], [6, -3], [5, 3]])
    assert render.turnover([tackle], 0, 15.0) == "tackle"


def test_text_breaks_at_phrase_boundaries_and_never_strands_a_word():
    lines = render.wrap("Our rules never said who takes the kickoff. So he took them all.", 120, 1700)
    assert lines[-1] == "So he took them all."
    assert render.wrap("Nothing for scoring. Nothing for passing. Nothing for touching the ball.", 62, 1700) == [
        "Nothing for scoring. Nothing for passing.", "Nothing for touching the ball."]
    for text in ("The same Blue team, against a newer Red, after three more hours of training on one core",
                 "Six goals in 18 seconds, all straight from kickoff"):
        lines = render.wrap(text, 120, 1200)
        assert all(len(line.split()) > 1 for line in lines)
        assert not any(line.split()[-1] in ("the", "a", "and", "from") for line in lines)
    assert render.wrap("Short line", 120, 1700) == ["Short line"]


def test_cards_stay_up_long_enough_to_read():
    lines = [("THE WALL", 210, (0, 0, 0)), ("Yes, the same player who scored that own goal", 64, (0, 0, 0)),
             ("He now guards his goal about 90% of the time", 54, (0, 0, 0))]
    times = render.card_schedule(lines)
    assert times == sorted(times) and times[2] - times[1] >= 9 / render.WORDS_PER_SECOND * 0.8
    assert render.card_seconds(lines) >= times[-1] + render.reading_seconds(lines[-1][0])


def reserve_tick(step, fast, slow=0.6, players=None, velocities=None, ball=(0.0, 0.0, 0.11)):
    """A tick with the sprint reserve: fast and slow are shares of each part, per player."""
    cfg = GameConfig()
    fast, slow = np.broadcast_to(fast, 6), np.broadcast_to(slow, 6)
    t = tick(step, ball, (0, 0, 0), players, player_velocities=velocities)
    t["reserve_slow"] = list(slow * (1 - cfg.reserve_fast_share))
    t["stamina"] = list(np.array(t["reserve_slow"]) + fast * cfg.reserve_fast_share)
    return t


def test_the_bar_shows_the_sprint_left_with_the_reserve_and_stamina_otherwise():
    t = reserve_tick(0, fast=0.25, slow=0.5)
    left, deep = render.sprint_left(HEADER["config"], t, 0)
    assert left == pytest.approx(0.25) and deep == pytest.approx(0.5)
    old = {**HEADER["config"], "stamina_model": "pace"}
    assert render.sprint_left(old, t, 0)[1] is None
    painter = render.MatchRenderer(HEADER, ("blue", "red"))
    states = render.timeline(HEADER, [reserve_tick(0, 0.9), reserve_tick(1, 0.2)], 0.0, 0.1, 1.0, 0.0)
    assert "reserve_slow" in states[0]
    painter.draw(states[-1], 0)  # draws without error, with the deeper line


def test_tiredness_is_called_from_the_recorded_reserve():
    near = [[0.5, 0], [-6, -3], [-2, 3], [12, 0], [6, -3], [2, 3]]
    frames = [reserve_tick(k, fast=[0.9 - 0.1 * k] + [1.0] * 5, players=near) for k in range(8)]
    moments = render.stamina_moments(HEADER, frames)
    assert [(m["kind"], m["player"]) for m in moments] == [("gassed", 0)]
    assert 0.45 < moments[0]["time"] < 0.65  # the tick where 0.9 - 0.1 k reaches 0.4
    later = [reserve_tick(k, fast=[min(0.9, 0.9 - 0.1 * (k - 40))] + [1.0] * 5, players=near) for k in range(50)]
    lines = render.commentate(HEADER, later, ("blue", "red"))  # after the kick-off line has been read
    assert any(text == "Blue 1 is out of gas" for _, text in lines)
    # Far from the ball it goes unremarked.
    far = [reserve_tick(k, fast=[0.9 - 0.1 * k] + [1.0] * 5) for k in range(8)]
    far_moments = render.stamina_moments(HEADER, [{**f, "player_positions": [[-12, 0]] + f["player_positions"][1:]} for f in far])
    assert not far_moments


def test_fresh_legs_past_a_tired_rival_is_a_burst():
    top = GameConfig().player_max_speed * GameConfig().player_drag
    players = [[0.5, 0], [-6, -3], [-2, 3], [1.5, 0], [6, -3], [2, 3]]
    velocities = [[0.95 * top, 0.0]] + [[0.0, 0.0]] * 5
    frames = [reserve_tick(k, fast=[1.0, 1, 1, 0.2, 1, 1], players=players, velocities=velocities) for k in range(2)]
    moments = render.stamina_moments(HEADER, frames)
    assert {"kind": "burst", "player": 0, "rival": 3} == {k: moments[0][k] for k in ("kind", "player", "rival")}


def test_the_crowd_swells_near_goal_and_gasps_at_saves(tmp_path):
    from futsal_sim import montage, sound
    half = GameConfig().pitch_length / 2
    assert montage.excitement(state(ball=(13.5, 0.0, 0.11)), half) > 3 * montage.excitement(state(ball=(0.0, 0.0, 0.11)), half)
    level = sound.excitement(6.0, [(t, 1.0 if 2.0 <= t <= 2.5 else 0.0) for t in np.arange(0, 4, 0.1)])
    second = sound.RATE
    assert level[int(2.6 * second)] > 0.8 and level[int(1.5 * second)] < 0.05 and level[int(3.5 * second)] < level[int(2.6 * second)]
    assert level[int(5.9 * second)] < 0.25  # after the clips it settles back
    sound.mix(4.0, [(1.0, "kick", 0.5), (1.5, "ooh", 1.0), (0.5, "crowd", 0.3), (1.0, "crowd", 0.8)], tmp_path / "a.wav")
    assert (tmp_path / "a.wav").stat().st_size > 4 * sound.RATE


def test_a_moment_scene_finds_its_own_time():
    from futsal_sim import montage
    frames = [tick(k, (0, 0, 0.11), (0, 0, 0), score=(0, 0) if k < 5 else (1, 0)) for k in range(10)]
    assert montage.find_moment(HEADER, frames, "late_goal") == pytest.approx(0.5)
    assert montage.find_moment(HEADER, frames, "burst") is None


def test_a_short_match_gets_no_calls_it_is_too_short_for():
    short = {**HEADER, "config": {**HEADER["config"], "match_seconds": 30.0}}
    frames = [tick(k, (0, 0, 0.11), (0, 0, 0)) for k in range(300)]
    texts = [text for _, text in render.commentate(short, frames, ("blue", "red"))]
    assert "Ten seconds left" in texts and "Thirty seconds left" not in texts and "One minute left" not in texts

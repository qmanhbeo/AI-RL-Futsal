import numpy as np
import pytest

from futsal_sim.env import BatchFutsalEnv, GameConfig


def make_env(n=1, **kwargs):
    return BatchFutsalEnv(n, GameConfig(**{"match_seconds": 1.0, **kwargs}))


def kick(env, player, **controls):
    actions = np.zeros((env.n, 6, 7))
    for name, value in controls.items():
        actions[:, player, ["mx", "my", "x", "y", "power", "lift", "spin"].index(name)] = value
    return actions


def test_shapes_and_finite_observations():
    env = make_env(3)
    assert env.observe().shape == (3, 6, 47)
    rewards, finished = env.step(np.zeros((3, 6, 7)))
    assert rewards.shape == (3, 2) and not finished.any()
    assert np.isfinite(env.observe()).all()
    with pytest.raises(ValueError):
        env.step(np.zeros((3, 6, 6)))


def test_reward_is_only_match_outcome():
    env = make_env(2, match_seconds=0.3)
    env.ball_pos[0, :2] = [14.85, 0.0]
    env.ball_vel[0, 0] = 5.0
    rewards, finished = env.step(np.zeros((2, 6, 7)))
    assert env.score.tolist() == [[1, 0], [0, 0]]
    assert not rewards.any() and not finished.any()  # a goal itself pays nothing
    env.step(np.zeros((2, 6, 7)))
    rewards, finished = env.step(np.zeros((2, 6, 7)))
    assert finished.all() and rewards.tolist() == [[1, -1], [0, 0]]


def test_goal_reward_pays_at_the_goal_and_not_for_the_result():
    env = make_env(1, match_seconds=0.2, reward="goals")
    env.ball_pos[0, :2] = [-14.85, 0.0]
    env.ball_vel[0, 0] = -5.0
    assert env.step(np.zeros((1, 6, 7)))[0].tolist() == [[-1, 1]]
    rewards, finished = env.step(np.zeros((1, 6, 7)))
    assert finished[0] and not rewards.any()


def test_golden_goal_ends_match_once():
    env = make_env(1, golden_goal=True)
    env.ball_pos[0, :2] = [-14.85, 0.0]
    env.ball_vel[0, 0] = -5.0
    rewards, finished = env.step(np.zeros((1, 6, 7)))
    assert finished[0] and rewards.tolist() == [[-1, 1]]
    rewards, finished = env.step(np.zeros((1, 6, 7)))
    assert not finished[0] and not rewards.any()


def test_goal_restarts_from_kickoff_positions():
    env = make_env()
    env.player_pos[0] += 1.0
    env.ball_pos[0, :2] = [14.88, 0.0]
    env.ball_vel[0, 0] = 5.0
    env._update_ball()
    assert np.allclose(env.ball_pos[0], [0.0, 0.0, env.config.ball_radius])
    assert np.all(env.player_pos[0, :3, 0] < 0) and np.all(env.player_pos[0, 3:, 0] > 0)
    assert env.kickoff_timer[0] == 1.0


def test_end_wall_rebounds_outside_goal_mouth():
    env = make_env()
    env.ball_pos[0, :2] = [14.88, 5.0]
    env.ball_vel[0, 0] = 5.0
    env._update_ball()
    assert not env.score.any() and env.ball_vel[0, 0] < 0


def test_lofted_kick_leaves_the_ground_then_bounces():
    env = make_env(match_seconds=5.0)
    env.player_pos[0, 3:, 1] = 7.0
    env.ball_pos[0, :2] = env.player_pos[0, 0] + [0.5, 0.0]
    env.step(kick(env, 0, x=1.0, power=0.6, lift=0.8))
    heights, speeds = [], []
    for _ in range(25):
        env.step(np.zeros((1, 6, 7)))
        heights.append(env.ball_pos[0, 2])
        speeds.append(env.ball_vel[0, 2])
    assert max(heights) > 1.0
    assert any(b > a + 0.5 for a, b in zip(speeds, speeds[1:]))  # rebounded
    assert min(heights) >= env.config.ball_radius


def test_high_ball_cannot_be_kicked():
    env = make_env()
    env.ball_pos[0] = [*env.player_pos[0, 2], 1.5]
    env._apply_kick(kick(env, 2, x=1.0, power=1.0))
    assert not env.ball_vel.any() and env.kicker[0] == -1


def test_fast_shot_cannot_pass_through_a_body():
    env = make_env()
    env.player_pos[0] = [[-10, 5], [-10, -5], [-10, 0], [5, 0], [10, 5], [10, -5]]
    env.ball_pos[0, :2] = [2.0, 0.0]
    env.ball_vel[0, 0] = env.config.kick_speed_max
    for _ in range(4):
        env.step(np.zeros((1, 6, 7)))
    assert env.ball_pos[0, 0] < 5.0


def test_stamina_drains_with_effort_and_slows_players():
    env = make_env(2)
    env.stamina[1] = 0.0
    before = env.stamina.copy()
    env.step(kick(env, slice(None), mx=1.0))
    assert np.all(env.stamina[0] < before[0])
    assert np.all(np.abs(env.player_vel[1, :, 0]) < np.abs(env.player_vel[0, :, 0]))


def test_seed_fixes_a_match_regardless_of_batch():
    config = {"random_start": True, "chance_fraction": 0.5}
    batch, single = make_env(4, **config), make_env(1, **config)
    batch.reset([10, 11, 12, 13])
    single.reset([12])
    assert np.array_equal(batch.player_pos[2], single.player_pos[0])
    assert not np.array_equal(batch.player_pos[1], batch.player_pos[2])


def test_teams_are_mirror_images():
    """Swapping sides must give identical observations and physics, so any policy can play either side."""
    env = make_env(2, match_seconds=20.0)
    rng = np.random.default_rng(0)
    env.player_vel[0] = rng.normal(size=(6, 2))
    env.ball_spin[0] = 6.0
    env.player_pos[0, :, 1] += rng.normal(size=6)
    swap = [3, 4, 5, 0, 1, 2]
    mirror = np.array([-1.0, 1.0])
    env.player_pos[1] = env.player_pos[0, swap] * mirror
    env.player_vel[1] = env.player_vel[0, swap] * mirror
    env.ball_pos[1] = env.ball_pos[0] * [-1, 1, 1]
    env.ball_spin[1] = -env.ball_spin[0]
    for _ in range(3):
        observations = env.observe()
        assert np.allclose(observations[0], observations[1, swap], atol=1e-6)
        actions = rng.uniform(-1, 1, size=(6, 7))
        env.step(np.stack([actions, actions[swap]]))

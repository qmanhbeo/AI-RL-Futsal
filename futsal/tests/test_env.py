import numpy as np
import pytest

from futsal_sim.env import FutsalEnv, GameConfig


def tiny_env(**kwargs):
    cfg = GameConfig(match_seconds=kwargs.pop("match_seconds", 1.0), dt=0.1, **kwargs)
    return FutsalEnv(cfg)


def test_observation_and_action_shapes():
    env = tiny_env()
    obs = env.reset(seed=12)
    assert obs.shape == (6, 38)
    assert np.isfinite(obs).all()
    _, _, done, _ = env.step(np.zeros((6, 7)))
    assert not done


def test_reward_is_only_match_outcome():
    env = tiny_env(match_seconds=0.2)
    actions = np.zeros((6, 7))
    _, rewards, done, _ = env.step(actions)
    assert not done
    assert np.array_equal(rewards, np.zeros(2))
    _, rewards, done, info = env.step(actions)
    assert done
    assert np.array_equal(rewards, np.zeros(2))
    assert info["reward_source"] == "match_outcome_only"


def test_goal_crossing_scores_and_restarts():
    env = tiny_env()
    env.ball_pos[:] = [19.85, 0.0, env.config.ball_radius]
    env.ball_vel[:] = [5.0, 0.0, 0.0]
    env._update_ball()
    assert env.score.tolist() == [1, 0]
    assert np.allclose(env.ball_pos, [0.0, 0.0, env.config.ball_radius])
    assert env.kickoff_timer == 1.0


def test_end_wall_rebounds_outside_goal_mouth():
    env = tiny_env()
    env.ball_pos[:] = [19.85, 5.0, env.config.ball_radius]
    env.ball_vel[:] = [5.0, 0.0, 0.0]
    env._update_ball()
    assert env.score.tolist() == [0, 0]
    assert env.ball_vel[0] < 0


def test_airborne_ball_falls_and_bounces():
    env = tiny_env()
    env.ball_pos[:] = [0.0, 0.0, 1.0]
    env.ball_vel[:] = [4.0, 0.0, 0.0]
    for _ in range(20):
        env._update_ball()
    assert env.ball_pos[2] >= env.config.ball_radius
    assert env.ball_vel[2] >= 0.0 or env.ball_pos[2] > env.config.ball_radius


def test_invalid_action_shape_fails_loudly():
    env = tiny_env()
    with pytest.raises(ValueError):
        env.step(np.zeros((6, 6)))


def test_stamina_changes_with_effort():
    env = tiny_env()
    actions = np.zeros((6, 7))
    actions[:, 0] = 1.0
    before = env.stamina.copy()
    env.step(actions)
    assert np.all(env.stamina < before)


def test_reset_is_reproducible_and_seed_changes_start():
    env = tiny_env()
    env.reset(seed=41)
    state_a = env.state_dict()
    env.reset(seed=41)
    state_b = env.state_dict()
    assert state_a["player_positions"] == state_b["player_positions"]
    assert state_a["ball_position"] == state_b["ball_position"]
    env.reset(seed=42)
    state_c = env.state_dict()
    assert state_c["ball_position"] != state_a["ball_position"]


def test_high_ball_cannot_be_kicked_at_foot_level():
    env = tiny_env()
    player_id = 2
    env.ball_pos[:] = [*env.player_pos[player_id], 1.5]
    actions = np.zeros((6, 7))
    actions[player_id, 2] = 1.0
    actions[player_id, 4] = 1.0
    env._apply_kick(actions)
    assert np.allclose(env.ball_vel, 0.0)


def test_positive_lift_control_creates_aerial_kick():
    env = tiny_env()
    player_id = 2
    env.ball_pos[:] = [*env.player_pos[player_id], env.config.ball_radius]
    actions = np.zeros((6, 7))
    actions[player_id, 2] = 1.0
    actions[player_id, 4] = 1.0
    actions[player_id, 5] = 0.8
    env._apply_kick(actions)
    assert env.ball_vel[0] > 0.0
    assert env.ball_vel[2] > 0.0

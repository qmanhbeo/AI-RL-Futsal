import numpy as np
import pytest

from futsal_sim.env import BatchFutsalEnv, GameConfig


def make_env(n=1, kickoff=False, **kwargs):
    """A fresh env; unless kickoff is set, the opening kick-off is waived so the ball is free."""
    env = BatchFutsalEnv(n, GameConfig(**{"match_seconds": 1.0, **kwargs}))
    if not kickoff:
        env.kickoff_team[:] = -1
    return env


def kick(env, player, **controls):
    actions = np.zeros((env.n, 6, 7))
    for name, value in controls.items():
        actions[:, player, ["mx", "my", "x", "y", "power", "lift", "spin"].index(name)] = value
    return actions


def test_shapes_and_finite_observations():
    env = make_env(3)
    assert env.observe().shape == (3, 6, BatchFutsalEnv.OBSERVATION_SIZE) == (3, 6, 52)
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


def run(env, steps, mx):
    actions = np.zeros((env.n, 6, 7))
    actions[:, :, 0] = -mx  # each team runs towards its own goal, away from the other
    speeds = []
    for _ in range(steps):
        env.step(actions)
        speeds.append(np.linalg.norm(env.player_vel, axis=2).copy())
    return np.array(speeds)


def test_pace_model_sprinting_empties_stamina_in_about_eight_seconds():
    env = make_env(1, match_seconds=60.0, pitch_length=200.0, stamina_model="pace")
    env.player_pos[0] = [[-95, -6], [-95, 0], [-95, 6], [95, -6], [95, 0], [95, 6]]  # the two teams run apart
    steps = 0
    while env.stamina[0, 0] > 0.05 and steps < 400:  # it settles just above zero
        run(env, 1, 1.0)
        steps += 1
    assert 6.0 < steps * env.config.dt < 11.0


def test_pace_model_jogging_refills_and_a_cruise_roughly_breaks_even():
    cfg = GameConfig()
    top = cfg.player_max_speed * cfg.player_drag
    rate = lambda speed: cfg.stamina_recovery - cfg.stamina_sprint_cost * (speed / top) ** cfg.stamina_exponent
    assert 1 / rate(0.0) < 12  # standing still refills from empty in about ten seconds
    assert 10 < 1 / rate(0.5 * top) < 20  # so does a jog, a little slower
    assert -0.02 < rate(0.75 * top) < 0.02  # three-quarter pace costs about nothing
    assert 6 < -1 / rate(top) < 10  # flat out empties it in six to ten seconds


def test_pace_model_empty_players_are_slowed_not_stopped():
    env = make_env(2, match_seconds=20.0, stamina_model="pace")
    env.player_pos[:] = [[-10, -6], [-10, 0], [-10, 6], [10, -6], [10, 0], [10, 6]]
    env.stamina[1] = 0.0
    speeds = run(env, 15, 1.0)
    empty = speeds[-1, 1, :3].mean()
    assert empty == pytest.approx(env.config.stamina_empty_speed * env.top_speed, rel=0.03)
    assert env.stamina[0, 0] < 1.0  # sprinting cost something


def test_pace_model_standing_still_recovers_stamina():
    env = make_env(1, match_seconds=20.0, stamina_model="pace")
    env.stamina[:] = 0.2
    run(env, 50, 0.0)
    assert np.allclose(env.stamina, 0.2 + 50 * env.config.dt * env.config.stamina_recovery)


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
    env.stamina[0] = rng.uniform(0.2, 1.0, size=6)
    env.stamina[1] = env.stamina[0, swap]
    env.reserve_slow[0] = env.stamina[0] * 0.5
    env.reserve_slow[1] = env.reserve_slow[0, swap]
    for _ in range(3):
        observations = env.observe()
        assert np.allclose(observations[0], observations[1, swap], atol=1e-6)
        actions = rng.uniform(-1, 1, size=(6, 7))
        env.step(np.stack([actions, actions[swap]]))


def concede(env, scorer=0):
    """Put the ball over a goal line so `scorer` scores in the next step."""
    end = 14.85 if scorer == 0 else -14.85
    env.ball_pos[0, :2] = [end, 0.0]
    env.ball_vel[0, 0] = 5.0 if scorer == 0 else -5.0
    env.step(np.zeros((env.n, 6, 7)))


def test_the_team_that_concedes_kicks_off():
    env = make_env(1, match_seconds=30.0)
    concede(env, scorer=0)
    assert env.score[0].tolist() == [1, 0] and env.kickoff_team[0] == 1
    obs = env.observe()
    assert (obs[0, 3:, 41] == 1.0).all() and (obs[0, :3, 41] == -1.0).all()
    concede_back = make_env(1, match_seconds=30.0)
    concede(concede_back, scorer=1)
    assert concede_back.kickoff_team[0] == 0


def test_only_the_kicking_team_may_play_a_kickoff_and_rivals_keep_their_distance():
    env = make_env(1, match_seconds=30.0)
    concede(env, scorer=0)  # red (team 1) kicks off
    for _ in range(10):  # wait out the restart pause
        env.step(np.zeros((1, 6, 7)))
    # Blue charges the ball and tries to shoot; red stands still.
    actions = np.zeros((1, 6, 7))
    for i in range(3):
        actions[0, i] = [1.0, -env.player_pos[0, i, 1] / 8, 1.0, 0.0, 1.0, 0.0, 0.0]
    for _ in range(25):
        env.step(actions)
        blue = env.player_pos[0, :3]
        assert (blue[:, 0] <= 1e-9).all()  # in their own half
        assert (np.linalg.norm(blue - env.kickoff_spot[0], axis=1) >= env.config.kickoff_distance - 1e-6).all()
    assert np.allclose(env.ball_pos[0, :2], 0.0) and env.kickoff_team[0] == 1


def test_a_kickoff_ends_when_the_kicking_team_plays_the_ball():
    env = make_env(1, match_seconds=30.0)
    concede(env, scorer=0)
    for _ in range(10):
        env.step(np.zeros((1, 6, 7)))
    env.player_pos[0, 5] = [0.5, 0.0]  # a red player at the ball, in his own half
    actions = np.zeros((1, 6, 7))
    actions[0, 5] = [0, 0, 1.0, 0.0, 1.0, 0.0, 0.0]
    env.step(actions)
    assert env.kicker[0] == 5 and env.kickoff_team[0] == -1


def test_a_kickoff_not_taken_in_time_passes_to_the_other_team():
    env = make_env(1, match_seconds=30.0)
    concede(env, scorer=0)
    seconds = 0.0
    while env.kickoff_team[0] == 1 and seconds < 10:
        env.step(np.zeros((1, 6, 7)))
        seconds += env.config.dt
    assert env.kickoff_team[0] == 0
    assert seconds == pytest.approx(1.0 + env.config.kickoff_time_limit, abs=0.15)


def test_coin_toss_decides_the_opening_kickoff():
    env = make_env(40, kickoff=True)
    assert set(env.kickoff_team.tolist()) == {0, 1}
    assert (make_env(4, kickoff=True, random_start=True).kickoff_team == -1).all()
    either = make_env(4, kickoff=True, kickoff_rule="either")
    assert (either.kickoff_team == -1).all()
    concede(either, scorer=0)
    assert either.kickoff_team[0] == -1


# The sprint reserve (default stamina model).

def far_apart(env):
    env.player_pos[0] = [[-95, -6], [-95, 0], [-95, 6], [95, -6], [95, 0], [95, 6]]


def test_running_at_critical_speed_costs_nothing_and_above_it_costs():
    env = make_env(1, match_seconds=60.0, pitch_length=200.0)
    far_apart(env)
    critical = env.config.critical_speed * env.top_speed
    for speed, spends in ((critical * 0.98, False), (critical * 1.3, True)):
        env.stamina[:], env.reserve_slow[:] = 1.0, 1.0 - env.config.reserve_fast_share
        env.player_vel[0] = [[speed, 0.0]] * 6
        env.smooth_speed[:] = speed
        before = env.player_vel[0, 0, 0] ** 2
        # Replace the step's movement with a steady run: same speed before and after.
        env._update_reserve(np.full((1, 6), before))
        assert (env.stamina[0, 0] < 1.0) == spends


def test_flat_out_drain_follows_distance_above_critical_speed():
    env = make_env(1)
    cfg = env.config
    env.player_vel[0] = [[env.top_speed, 0.0]] * 6
    env.smooth_speed[:] = env.top_speed
    env._update_reserve(np.full((1, 6), env.top_speed ** 2))
    expected = (1 - cfg.critical_speed) * env.top_speed * cfg.dt / cfg.reserve_distance
    assert 1.0 - env.stamina[0, 0] == pytest.approx(expected)
    # Both parts are spent in proportion to what they hold.
    assert env.reserve_slow[0, 0] / env.stamina[0, 0] == pytest.approx(1 - cfg.reserve_fast_share)


def test_speeding_up_costs_more_than_cruising():
    env = make_env(1, reserve_smoothing=0.0)
    cfg = env.config
    env.player_vel[0] = [[env.top_speed, 0.0]] * 6
    env._update_reserve(np.zeros((1, 6)))  # standstill to top speed in one go
    start_cost = 1.0 - env.stamina[0, 0]
    cruise_cost = (1 - cfg.critical_speed) * env.top_speed * cfg.dt / cfg.reserve_distance
    assert start_cost == pytest.approx(cfg.reserve_acceleration_cost + cruise_cost)


def test_smoothed_acceleration_cost_charges_real_speed_ups_not_jitter():
    def cost(speeds):
        env = make_env(1)
        for v in speeds:
            env.player_vel[0] = [[v, 0.0]] * 6
            env._update_reserve(np.zeros((1, 6)))
        return 1.0 - env.stamina[0, 0], env
    _, env = cost([0.0])
    critical = env.config.critical_speed * env.top_speed
    start, _ = cost(np.linspace(0.0, critical, 10).tolist() + [critical] * 30)
    assert 0.6 * env.config.reserve_acceleration_cost * 0.6 ** 2 < start  # most of the speed-up is charged
    steady = [0.5 * critical] * 60
    jitter = [0.5 * critical + (0.4 if k % 2 else -0.4) for k in range(60)]
    assert cost(jitter)[0] < cost(steady)[0] + 0.01  # wobbling around a pace is about free


def test_flat_out_sprint_slows_towards_critical_speed_but_not_to_a_stop():
    env = make_env(1, match_seconds=60.0, pitch_length=200.0)
    far_apart(env)
    speeds = run(env, 300, 1.0)[:, 0, 0]
    critical = env.config.critical_speed * env.top_speed
    assert speeds[10] > 0.85 * env.top_speed  # a fresh burst reaches near top speed
    assert critical * 0.9 < speeds[-1] < critical * 1.1  # 30 s later: about critical speed
    assert 0.1 < env.stamina[0, 0] < 0.4  # flat out, it settles low but above empty


def test_empty_players_reach_the_empty_speed_and_still_recover_running():
    env = make_env(1, match_seconds=60.0, pitch_length=200.0)
    far_apart(env)
    env.stamina[:], env.reserve_slow[:] = 0.0, 0.0
    speeds = run(env, 3, 1.0)[:, 0, 0]
    assert speeds[-1] < env.config.reserve_empty_speed * env.top_speed * 1.05
    assert env.stamina[0, 0] > 0.0  # below critical speed, even flat out refills it


def test_standing_refills_the_fast_part_first_and_faster_than_jogging():
    def rest(mx, seconds):
        env = make_env(1, match_seconds=60.0, pitch_length=200.0)
        far_apart(env)
        env.stamina[:], env.reserve_slow[:] = 0.0, 0.0
        run(env, int(seconds / env.config.dt), mx)
        return env
    cfg = GameConfig()
    standing = rest(0.0, 10.0)
    fast = standing.stamina[0, 0] - standing.reserve_slow[0, 0]
    assert fast > 0.8 * cfg.reserve_fast_share  # ten seconds bring back most of a burst
    assert standing.reserve_slow[0, 0] < 0.5 * (1 - cfg.reserve_fast_share)  # but not full freshness
    jogging = rest(0.15, 10.0)  # about a third of critical speed
    assert 0.0 < jogging.stamina[0, 0] < standing.stamina[0, 0]
    assert rest(0.0, 120.0).stamina[0, 0] > 0.98


def test_observation_shows_own_slow_reserve():
    env = make_env(1)
    env.reserve_slow[0, 0] = 0.5 * (1 - env.config.reserve_fast_share)
    assert env.observe()[0, 0, 51] == pytest.approx(0.5)
    assert env.observe()[0, 1, 51] == pytest.approx(1.0)


def test_pace_model_is_still_available_and_unknown_models_are_refused():
    env = make_env(1, stamina_model="pace")
    env.stamina[:] = 0.2
    run(env, 10, 0.0)
    assert np.allclose(env.stamina, 0.2 + 10 * env.config.dt * env.config.stamina_recovery)
    with pytest.raises(ValueError):
        make_env(1, stamina_model="magic")


def test_a_breather_restores_top_speed_but_deep_tiredness_shortens_the_burst():
    def burst(slow_full):
        env = make_env(1, match_seconds=60.0, pitch_length=200.0)
        far_apart(env)
        cfg = env.config
        env.reserve_slow[:] = slow_full * (1 - cfg.reserve_fast_share)
        env.stamina[:] = env.reserve_slow + cfg.reserve_fast_share  # fast part full
        speeds = run(env, 100, 1.0)[:, 0, 0]
        return speeds, int((speeds > 0.8 * env.top_speed).sum())  # steps spent sprinting
    fresh, fresh_burst = burst(1.0)
    tired, tired_burst = burst(0.1)
    assert tired.max() > 0.95 * fresh.max()  # the same top speed ...
    assert tired_burst < 0.8 * fresh_burst  # ... held for less long


def test_whole_reserve_speed_part_is_still_available():
    env = make_env(1, reserve_speed_part="whole")
    env.stamina[:], env.reserve_slow[:] = 0.4, 0.0  # fast part full, whole reserve low
    assert env.speed_factor()[0, 0] == pytest.approx(0.5 + 0.5 * 0.4)
    assert make_env(1).speed_factor()[0, 0] == 1.0
    with pytest.raises(ValueError):
        make_env(1, reserve_speed_part="legs")


def test_movement_input_chooses_a_pace_and_push_movement_is_still_available():
    def settle(mx, **kwargs):
        env = make_env(1, match_seconds=60.0, pitch_length=200.0, **kwargs)
        far_apart(env)
        return run(env, 30, mx)[-1, 0, 0], env
    half, env = settle(0.5, movement_curve=1.0)
    assert half == pytest.approx(0.5 * env.top_speed, rel=0.02)  # half input, half pace
    curved, env = settle(0.4)  # 0.4 ** 0.6 is 58% pace, just below critical speed
    assert curved == pytest.approx(0.4 ** env.config.movement_curve * env.top_speed, rel=0.02)
    eased, env = settle(0.3)
    assert eased < env.config.critical_speed * env.top_speed  # a small input still eases off
    assert half < env.config.critical_speed * env.top_speed  # which is sustainable
    pushed, env = settle(0.5, movement="push")
    assert pushed > 0.8 * env.top_speed  # the old push reaches near top speed at half input
    with pytest.raises(ValueError):
        make_env(1, movement="teleport")


def shot_at_player(height=0.11, speed=16.0, **kwargs):
    """A ball fired along +x at Blue 2, standing in its path; returns whether it got past him."""
    env = make_env(1, **kwargs)
    env.player_pos[0] = [[-14, 7], [0.0, 0.0], [-10, 7], [14, -7], [10, -7], [10, 7]]
    env.ball_pos[0] = [-3.0, 0.03, height]
    env.ball_vel[0] = [speed, 0.0, 0.0]
    env.ball_vel[0, 2] = 0.0
    for _ in range(4):
        env.step(np.zeros((1, 6, 7)))
        if env.ball_pos[0, 2] > height:  # keep a lofted ball at its height for the test
            pass
    return env.ball_pos[0, 0] > 0.5


def test_a_fast_low_shot_cannot_skip_through_a_player():
    assert not shot_at_player(speed=16.0)


def test_the_whole_body_blocks_a_lofted_ball_but_not_one_over_his_head():
    def through(z0, **kwargs):
        env = make_env(1, **kwargs)
        env.player_pos[0] = [[-14, 7], [0.0, 0.0], [-10, 7], [14, -7], [10, -7], [10, 7]]
        env.ball_pos[0] = [-1.0, 0.0, z0]
        env.ball_vel[0] = [8.0, 0.0, 9.81 * 0.1]  # about level flight over the next few substeps
        for _ in range(3):
            env.step(np.zeros((1, 6, 7)))
        return env.ball_pos[0, 0] > 0.5
    assert not through(1.5)  # chest height: blocked
    assert through(1.5, ball_block_height=1.0, swept_contacts=False)  # the old physics let it through
    assert through(2.2)  # over his head


def test_a_kick_is_not_blocked_by_its_own_kicker():
    env = make_env(1)
    env.player_pos[0] = [[-14, 7], [0.0, 0.0], [-10, 7], [14, -7], [10, -7], [10, 7]]
    env.ball_pos[0] = [0.6, 0.0, 0.11]
    env.step(kick(env, 1, x=1.0, y=0.0, power=1.0))
    assert env.kicker[0] == 1
    env.step(np.zeros((1, 6, 7)))
    assert env.ball_pos[0, 0] > 2.0

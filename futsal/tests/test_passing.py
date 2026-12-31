import numpy as np

from futsal_sim.passing import score_player


def rows(aim_at_mate: bool, n: int = 400) -> np.ndarray:
    rng = np.random.default_rng(1)
    origin = rng.normal(0, 1, (n, 2))
    first = rng.uniform(-6, 6, (n, 2)) + [8, 0]
    second = np.full((n, 2), [-10.0, 0.0])
    target = first if aim_at_mate else np.full((n, 2), [15.0, 0.0])
    direction = target - origin + rng.normal(0, 0.3, (n, 2))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    return np.hstack([origin, direction, first, second])


def test_detects_real_aim_but_not_a_fixed_shooting_habit():
    assert score_player(rows(True))["z"] > 8
    assert abs(score_player(rows(False))["z"]) < 3

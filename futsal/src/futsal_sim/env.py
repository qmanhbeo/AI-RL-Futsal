from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class GameConfig:
    """Physical and match settings. Distances are metres; time is seconds."""

    pitch_length: float = 40.0
    pitch_width: float = 20.0
    goal_width: float = 3.0
    goal_height: float = 2.0
    dt: float = 0.1
    match_seconds: float = 120.0
    player_radius: float = 0.36
    player_max_speed: float = 6.0
    player_acceleration: float = 13.0
    player_drag: float = 0.90
    ball_radius: float = 0.11
    ball_gravity: float = 9.81
    ball_restitution: float = 0.56
    ball_air_drag: float = 0.997
    ball_ground_drag: float = 0.985
    spin_curve: float = 0.045
    kick_range: float = 0.78
    kick_height_limit: float = 0.85
    kick_cooldown: float = 0.25
    kick_min_power: float = 0.55
    kick_speed_min: float = 3.0
    kick_speed_max: float = 16.0
    kick_lift_max: float = 7.5
    stamina_drain: float = 0.0014
    stamina_recovery: float = 0.00065
    kickoff_position_noise: float = 0.2
    ball_start_noise: float = 0.4
    seed: int = 0

    @property
    def max_steps(self) -> int:
        return int(round(self.match_seconds / self.dt))


class FutsalEnv:
    """A compact CPU futsal simulator.

    Players are planar rigid discs. The ball is genuinely 3D (x, y, height),
    with gravity, ground bounce, wall rebounds, air drag and a simple Magnus-
    like curve term from vertical-axis spin. No player ever owns or teleports
    the ball: dribbling and control must emerge from movement and contact.

    One shared policy controls the three players on each team. Team 0 attacks
    +x; team 1 attacks -x. Each player's action is seven continuous values in
    [-1, 1]: move-x, move-y, kick-x, kick-y, kick-power, kick-lift, kick-spin.
    Kick power is physically activated only above the configured threshold.
    """

    TEAM_SIZE = 3
    N_PLAYERS = 6
    ACTION_SIZE = 7

    def __init__(self, config: GameConfig | None = None):
        self.config = config or GameConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.elapsed = 0.0
        self.steps = 0
        self.score = np.zeros(2, dtype=np.int64)
        self.player_pos = np.zeros((self.N_PLAYERS, 2), dtype=np.float64)
        self.player_vel = np.zeros((self.N_PLAYERS, 2), dtype=np.float64)
        self.stamina = np.ones(self.N_PLAYERS, dtype=np.float64)
        self.kick_timer = np.zeros(self.N_PLAYERS, dtype=np.float64)
        self.ball_pos = np.zeros(3, dtype=np.float64)
        self.ball_vel = np.zeros(3, dtype=np.float64)
        self.ball_spin = 0.0
        self.kickoff_timer = 0.0
        self.done = False
        self.last_goal: int | None = None
        self.reset(seed=self.config.seed)

    @property
    def observation_size(self) -> int:
        # own(5) + ball(7) + two teammates(10) + three opponents(12)
        # + score/time/possession/restart(4) = 38
        return 38

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.elapsed = 0.0
        self.steps = 0
        self.score[:] = 0
        self.stamina[:] = 1.0
        self.kick_timer[:] = 0.0
        self.player_vel[:] = 0.0
        start_xy = self.rng.uniform(-self.config.ball_start_noise, self.config.ball_start_noise, size=2)
        self.ball_pos[:] = (start_xy[0], start_xy[1], self.config.ball_radius)
        self.ball_vel[:] = 0.0
        self.ball_spin = 0.0
        self.kickoff_timer = 0.0
        self.done = False
        self.last_goal = None
        self._place_players()
        return self.observe_all()

    def _place_players(self) -> None:
        half = self.config.pitch_length / 2
        # These are kickoff/start locations, not movement constraints or roles.
        offsets = np.array([[-half + 2.0, 0.0], [-half * 0.48, -3.0], [-half * 0.12, 3.0]])
        noise = self.rng.uniform(-self.config.kickoff_position_noise, self.config.kickoff_position_noise, size=offsets.shape)
        offsets = offsets + noise
        self.player_pos[:3] = offsets
        self.player_pos[3:] = offsets * np.array([-1.0, 1.0])

    def _attack_sign(self, team: int) -> float:
        return 1.0 if team == 0 else -1.0

    @staticmethod
    def _unit(vec: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        if norm < 1e-8:
            return np.zeros_like(vec)
        return vec / norm

    def observe_team(self, team: int) -> np.ndarray:
        """Return three shared-policy observations, one for each team member."""
        if team not in (0, 1):
            raise ValueError("team must be 0 or 1")
        sign = self._attack_sign(team)
        own_ids = np.arange(team * self.TEAM_SIZE, (team + 1) * self.TEAM_SIZE)
        opp_ids = np.arange((1 - team) * self.TEAM_SIZE, (2 - team) * self.TEAM_SIZE)
        rows: list[np.ndarray] = []
        for player_id in own_ids:
            origin = self.player_pos[player_id]
            own_pos = self.player_pos[player_id] * np.array([sign, 1.0])
            own_vel = self.player_vel[player_id] * np.array([sign, 1.0])
            own = np.array([
                own_pos[0] / (self.config.pitch_length / 2),
                own_pos[1] / (self.config.pitch_width / 2),
                own_vel[0] / self.config.player_max_speed,
                own_vel[1] / self.config.player_max_speed,
                self.stamina[player_id],
            ])
            ball = np.array([
                (self.ball_pos[0] - origin[0]) * sign / self.config.pitch_length,
                (self.ball_pos[1] - origin[1]) / self.config.pitch_width,
                self.ball_pos[2] / self.config.goal_height,
                self.ball_vel[0] * sign / self.config.kick_speed_max,
                self.ball_vel[1] / self.config.kick_speed_max,
                self.ball_vel[2] / self.config.kick_speed_max,
                np.clip(self.ball_spin / 12.0, -1.0, 1.0),
            ])

            mates = [i for i in own_ids if i != player_id]
            mates.sort(key=lambda i: float(np.linalg.norm(self.player_pos[i] - origin)))
            mate_features: list[float] = []
            for i in mates:
                rel = (self.player_pos[i] - origin) * np.array([sign, 1.0])
                vel = self.player_vel[i] * np.array([sign, 1.0])
                mate_features.extend([
                    rel[0] / self.config.pitch_length,
                    rel[1] / self.config.pitch_width,
                    vel[0] / self.config.player_max_speed,
                    vel[1] / self.config.player_max_speed,
                    self.stamina[i],
                ])

            opponents = sorted(opp_ids, key=lambda i: float(np.linalg.norm(self.player_pos[i] - origin)))
            opp_features: list[float] = []
            for i in opponents:
                rel = (self.player_pos[i] - origin) * np.array([sign, 1.0])
                vel = self.player_vel[i] * np.array([sign, 1.0])
                opp_features.extend([
                    rel[0] / self.config.pitch_length,
                    rel[1] / self.config.pitch_width,
                    vel[0] / self.config.player_max_speed,
                    vel[1] / self.config.player_max_speed,
                ])

            score_diff = (self.score[team] - self.score[1 - team]) / 5.0
            time_left = max(0.0, 1.0 - self.elapsed / self.config.match_seconds)
            owner = self._nearest_player_to_ball()
            possession = 0.0 if owner is None else (1.0 if owner // 3 == team else -1.0)
            tail = np.array([score_diff, time_left, possession, float(self.kickoff_timer > 0.0)])
            row = np.concatenate([own, ball, np.asarray(mate_features), np.asarray(opp_features), tail])
            if row.size != self.observation_size:
                raise RuntimeError(f"observation shape bug: expected {self.observation_size}, got {row.size}")
            rows.append(row.astype(np.float32))
        return np.stack(rows, axis=0)

    def observe_all(self) -> np.ndarray:
        return np.concatenate([self.observe_team(0), self.observe_team(1)], axis=0)

    def _nearest_player_to_ball(self) -> int | None:
        if self.ball_pos[2] > 0.9:
            return None
        d = np.linalg.norm(self.player_pos - self.ball_pos[:2], axis=1)
        idx = int(np.argmin(d))
        return idx if d[idx] <= self.config.kick_range else None

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, dict[str, Any]]:
        """Advance one timestep. Reward is zero until the match ends."""
        if self.done:
            raise RuntimeError("step() called after match termination; call reset()")
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape != (self.N_PLAYERS, self.ACTION_SIZE):
            raise ValueError(f"actions must have shape {(self.N_PLAYERS, self.ACTION_SIZE)}")
        actions = np.nan_to_num(actions, nan=0.0, posinf=1.0, neginf=-1.0)
        actions = np.clip(actions, -1.0, 1.0)
        self.kick_timer = np.maximum(0.0, self.kick_timer - self.config.dt)
        self.kickoff_timer = max(0.0, self.kickoff_timer - self.config.dt)

        self._move_players(actions[:, :2])
        self._resolve_player_collisions()
        self._update_ball()
        self._resolve_player_ball_contacts()
        if self.kickoff_timer <= 0.0:
            self._apply_kick(actions)

        self.elapsed = min(self.config.match_seconds, self.elapsed + self.config.dt)
        self.steps += 1
        terminated = self.elapsed >= self.config.match_seconds - 1e-9
        self.done = bool(terminated)
        rewards = np.zeros(2, dtype=np.float32)
        if terminated:
            if self.score[0] > self.score[1]:
                rewards[:] = (1.0, -1.0)
            elif self.score[1] > self.score[0]:
                rewards[:] = (-1.0, 1.0)
        info = {
            "score": self.score.copy(),
            "elapsed": self.elapsed,
            "last_goal": self.last_goal,
            "reward_source": "match_outcome_only" if terminated else None,
        }
        return self.observe_all(), rewards, terminated, info

    def _move_players(self, move: np.ndarray) -> None:
        cfg = self.config
        mag = np.linalg.norm(move, axis=1, keepdims=True)
        move = move / np.maximum(1.0, mag)
        speed_factor = 0.55 + 0.45 * self.stamina
        acceleration = move * (cfg.player_acceleration * speed_factor[:, None])
        self.player_vel += acceleration * cfg.dt
        speed = np.linalg.norm(self.player_vel, axis=1, keepdims=True)
        max_speed = cfg.player_max_speed * speed_factor[:, None]
        self.player_vel *= np.minimum(1.0, max_speed / np.maximum(speed, 1e-8))
        self.player_vel *= cfg.player_drag
        self.player_pos += self.player_vel * cfg.dt

        effort = np.linalg.norm(move, axis=1)
        moving = effort > 0.2
        self.stamina[moving] = np.maximum(0.0, self.stamina[moving] - cfg.stamina_drain * effort[moving])
        self.stamina[~moving] = np.minimum(1.0, self.stamina[~moving] + cfg.stamina_recovery)

        px = cfg.pitch_length / 2 - cfg.player_radius
        py = cfg.pitch_width / 2 - cfg.player_radius
        self.player_pos[:, 0] = np.clip(self.player_pos[:, 0], -px, px)
        self.player_pos[:, 1] = np.clip(self.player_pos[:, 1], -py, py)

    def _resolve_player_collisions(self) -> None:
        min_dist = 2.0 * self.config.player_radius
        for i in range(self.N_PLAYERS):
            for j in range(i + 1, self.N_PLAYERS):
                delta = self.player_pos[j] - self.player_pos[i]
                dist = float(np.linalg.norm(delta))
                if 1e-9 < dist < min_dist:
                    normal = delta / dist
                    overlap = min_dist - dist
                    self.player_pos[i] -= normal * (overlap * 0.5)
                    self.player_pos[j] += normal * (overlap * 0.5)
                    relative = float(np.dot(self.player_vel[j] - self.player_vel[i], normal))
                    if relative < 0.0:
                        impulse = 0.45 * relative
                        self.player_vel[i] += normal * impulse
                        self.player_vel[j] -= normal * impulse

    def _update_ball(self) -> None:
        cfg = self.config
        if self.ball_pos[2] > cfg.ball_radius + 1e-6:
            vx, vy = self.ball_vel[:2]
            self.ball_vel[0] += -vy * self.ball_spin * cfg.spin_curve * cfg.dt
            self.ball_vel[1] += vx * self.ball_spin * cfg.spin_curve * cfg.dt
            self.ball_vel[:2] *= cfg.ball_air_drag
            self.ball_vel[2] -= cfg.ball_gravity * cfg.dt
        else:
            self.ball_vel[:2] *= cfg.ball_ground_drag
            self.ball_vel[2] = 0.0
        self.ball_pos += self.ball_vel * cfg.dt

        if self.ball_pos[2] < cfg.ball_radius:
            self.ball_pos[2] = cfg.ball_radius
            if self.ball_vel[2] < -0.7:
                self.ball_vel[2] = -self.ball_vel[2] * cfg.ball_restitution
                self.ball_vel[:2] *= 0.92
            else:
                self.ball_vel[2] = 0.0
                self.ball_vel[:2] *= 0.965

        half_w = cfg.pitch_width / 2
        if abs(self.ball_pos[1]) > half_w - cfg.ball_radius:
            self.ball_pos[1] = np.sign(self.ball_pos[1]) * (half_w - cfg.ball_radius)
            self.ball_vel[1] *= -cfg.ball_restitution

        half_l = cfg.pitch_length / 2
        crossed_end = abs(self.ball_pos[0]) > half_l - cfg.ball_radius
        if crossed_end:
            inside_goal = abs(self.ball_pos[1]) <= cfg.goal_width / 2 and self.ball_pos[2] <= cfg.goal_height
            if inside_goal:
                scoring_team = 0 if self.ball_pos[0] > 0 else 1
                self.score[scoring_team] += 1
                self.last_goal = scoring_team
                self._restart_after_goal()
            else:
                self.ball_pos[0] = np.sign(self.ball_pos[0]) * (half_l - cfg.ball_radius)
                self.ball_vel[0] *= -cfg.ball_restitution

        # Spin decays over time; it cannot grow without a kick.
        self.ball_spin *= 0.992

    def _restart_after_goal(self) -> None:
        self.ball_pos[:] = (0.0, 0.0, self.config.ball_radius)
        self.ball_vel[:] = 0.0
        self.ball_spin = 0.0
        self.kickoff_timer = 1.0

    def _resolve_player_ball_contacts(self) -> None:
        cfg = self.config
        for i in range(self.N_PLAYERS):
            delta = self.ball_pos[:2] - self.player_pos[i]
            dist = float(np.linalg.norm(delta))
            if dist < cfg.player_radius + cfg.ball_radius and self.ball_pos[2] <= 1.0:
                normal = self._unit(delta)
                if not np.any(normal):
                    normal = np.array([1.0, 0.0])
                self.ball_pos[:2] = self.player_pos[i] + normal * (cfg.player_radius + cfg.ball_radius)
                approach = float(np.dot(self.ball_vel[:2] - self.player_vel[i], normal))
                if approach < 0.0:
                    self.ball_vel[:2] -= 1.25 * approach * normal
                self.ball_vel[:2] += self.player_vel[i] * 0.08

    def _apply_kick(self, actions: np.ndarray) -> None:
        cfg = self.config
        distances = np.linalg.norm(self.player_pos - self.ball_pos[:2], axis=1)
        if self.ball_pos[2] > cfg.kick_height_limit:
            return
        candidates = np.flatnonzero((distances <= cfg.kick_range) & (self.kick_timer <= 0.0))
        if candidates.size == 0:
            return
        # Only the nearest player can make contact this frame: no simultaneous
        # multi-player teleporting or arbitrary possession selection.
        player_id = int(candidates[np.argmin(distances[candidates])])
        action = actions[player_id]
        power = (float(action[4]) + 1.0) * 0.5
        if power < cfg.kick_min_power:
            return
        direction = self._unit(action[2:4])
        if not np.any(direction):
            return
        kick_fraction = (power - cfg.kick_min_power) / (1.0 - cfg.kick_min_power)
        strength = cfg.kick_speed_min + (cfg.kick_speed_max - cfg.kick_speed_min) * kick_fraction
        self.ball_vel[:2] = direction * strength + self.player_vel[player_id] * 0.2
        # Zero/negative lift means a ground kick; positive values create loft.
        self.ball_vel[2] = cfg.kick_lift_max * max(0.0, float(action[5]))
        self.ball_spin = float(action[6]) * 12.0
        self.kick_timer[player_id] = cfg.kick_cooldown

    def state_dict(self) -> dict[str, Any]:
        """JSON-serialisable physical state for faithful trajectory replay."""
        return {
            "step": self.steps,
            "time": self.elapsed,
            "player_positions": self.player_pos.tolist(),
            "player_velocities": self.player_vel.tolist(),
            "stamina": self.stamina.tolist(),
            "ball_position": self.ball_pos.tolist(),
            "ball_velocity": self.ball_vel.tolist(),
            "ball_spin": float(self.ball_spin),
            "score": self.score.tolist(),
            "kick_cooldowns": self.kick_timer.tolist(),
            "config": asdict(self.config),
        }

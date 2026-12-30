from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class GameConfig:
    """Physical and match settings. Distances are metres; time is seconds."""

    # A 5v5 futsal pitch is 40 x 20 m; this keeps its 80 m^2 per player for 3v3.
    pitch_length: float = 30.0
    pitch_width: float = 16.0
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
    # Ball motion and body contacts are integrated in substeps: at 16 m/s a
    # single 0.1 s step would carry a shot straight through a defender.
    ball_substeps: int = 4
    seed: int = 0
    # "result" pays +1/0/-1 once, when the match ends. "goals" pays +1 for scoring
    # and -1 for conceding, at the goal, and nothing for the result itself.
    reward: str = "result"
    # Match format. These change how a match starts and ends, never the reward.
    golden_goal: bool = False
    random_start: bool = False
    # Share of random starts with a player on the ball near the goal they attack.
    chance_fraction: float = 0.0

    @property
    def max_steps(self) -> int:
        return int(round(self.match_seconds / self.dt))


class BatchFutsalEnv:
    """Compact CPU futsal simulator stepping many independent matches at once.

    Players are planar rigid discs. The ball is genuinely 3D (x, y, height),
    with gravity, ground bounce, wall rebounds, air drag and a simple Magnus-
    like curve term from vertical-axis spin. No player ever owns or teleports
    the ball: dribbling and control must emerge from movement and contact.

    Team 0 attacks +x; team 1 attacks -x. Each player's action is seven values in
    [-1, 1]: move-x, move-y, kick-x, kick-y, kick-power, kick-lift, kick-spin.
    Observations and actions are both in the acting team's attacking frame (+x is
    always towards the opponent's goal), so any policy can play on either side.

    Every match has its own random generator, so its seed alone fixes its starts.
    """

    TEAM_SIZE = 3
    N_PLAYERS = 6
    ACTION_SIZE = 7
    # own(5) + ball(7) + two teammates(10) + three opponents(12)
    # + score/time/possession/restart(4)
    # + direction and closeness of ball, opponent goal and own goal(9) = 47
    OBSERVATION_SIZE = 47
    SIDE = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])

    def __init__(self, n_matches: int, config: GameConfig | None = None):
        self.config = config or GameConfig()
        if self.config.reward not in ("result", "goals"):
            raise ValueError(f"unknown reward: {self.config.reward}")
        self.n = n = n_matches
        self.rngs = [np.random.default_rng(self.config.seed + i) for i in range(n)]
        self.steps = 0
        self.score = np.zeros((n, 2), dtype=np.int64)
        self.player_pos = np.zeros((n, 6, 2))
        self.player_vel = np.zeros((n, 6, 2))
        self.stamina = np.ones((n, 6))
        self.kick_timer = np.zeros((n, 6))
        self.ball_pos = np.zeros((n, 3))
        self.ball_vel = np.zeros((n, 3))
        self.ball_spin = np.zeros(n)
        self.kickoff_timer = np.zeros(n)
        self.done = np.zeros(n, dtype=bool)
        self.last_goal = np.full(n, -1)
        self.kicker = np.full(n, -1)  # who kicked in the latest step, for replays
        teams = np.arange(6) // 3
        self._mates = np.array([[j for j in range(6) if j != i and teams[j] == teams[i]] for i in range(6)])
        self._opponents = np.array([[j for j in range(6) if teams[j] != teams[i]] for i in range(6)])
        self.reset()

    @property
    def elapsed(self) -> float:
        return min(self.config.match_seconds, self.steps * self.config.dt)

    def reset(self, seeds: Sequence[int] | None = None) -> None:
        """Start every match; generators continue their streams unless seeded."""
        if seeds is not None:
            if len(seeds) != self.n:
                raise ValueError(f"expected {self.n} seeds, got {len(seeds)}")
            self.rngs = [np.random.default_rng(int(seed)) for seed in seeds]
        cfg = self.config
        self.steps = 0
        self.score[:] = 0
        self.stamina[:] = 1.0
        self.kick_timer[:] = 0.0
        self.player_vel[:] = 0.0
        self.ball_vel[:] = 0.0
        self.ball_spin[:] = 0.0
        self.kickoff_timer[:] = 0.0
        self.done[:] = False
        self.last_goal[:] = -1
        self.kicker[:] = -1
        for m, rng in enumerate(self.rngs):
            self.ball_pos[m, 2] = cfg.ball_radius
            if cfg.random_start:
                extent = np.array([cfg.pitch_length / 2 - 1.0, cfg.pitch_width / 2 - 1.0])
                self.ball_pos[m, :2] = rng.uniform(-extent, extent)
                self.player_pos[m] = rng.uniform(-extent, extent, size=(6, 2))
                kind = rng.random()
                if kind < cfg.chance_fraction + (1.0 - cfg.chance_fraction) / 2:
                    # The ball starts at a random player's feet or a short run away ...
                    i = int(rng.integers(6))
                    if kind < cfg.chance_fraction:  # ... close to the goal that player attacks.
                        goal = np.array([self.SIDE[i] * cfg.pitch_length / 2, 0.0])
                        angle = rng.uniform(-0.45 * np.pi, 0.45 * np.pi)
                        away = rng.uniform(1.5, 8.0) * np.array([-self.SIDE[i] * np.cos(angle), np.sin(angle)])
                        self.player_pos[m, i] = np.clip(goal + away, -extent, extent)
                    angle = rng.uniform(0.0, 2.0 * np.pi)
                    gap = 0.6 if rng.random() < 0.4 else rng.uniform(0.6, 5.0)
                    self.ball_pos[m, :2] = self.player_pos[m, i] + gap * np.array([np.cos(angle), np.sin(angle)])
                    self.ball_pos[m, :2] = np.clip(self.ball_pos[m, :2], -extent, extent)
            else:
                self.ball_pos[m, :2] = rng.uniform(-cfg.ball_start_noise, cfg.ball_start_noise, size=2)
                self._place_players(m)

    def _place_players(self, m: int) -> None:
        cfg = self.config
        half = cfg.pitch_length / 2
        # These are kickoff/start locations, not movement constraints or roles.
        offsets = np.array([[-half + 2.0, 0.0], [-half * 0.48, -3.0], [-half * 0.12, 3.0]])
        offsets = offsets + self.rngs[m].uniform(-cfg.kickoff_position_noise, cfg.kickoff_position_noise, size=(3, 2))
        self.player_pos[m, :3] = offsets
        self.player_pos[m, 3:] = offsets * np.array([-1.0, 1.0])
        self.player_vel[m] = 0.0

    def observe(self) -> np.ndarray:
        """Observations shaped [match, player, feature], in each player's attacking frame."""
        cfg, n = self.config, self.n
        side = self.SIDE
        flip = np.stack([side, np.ones(6)], axis=1)
        pitch = np.array([cfg.pitch_length, cfg.pitch_width])
        out = np.empty((n, 6, self.OBSERVATION_SIZE), dtype=np.float32)
        out[:, :, 0:2] = self.player_pos * flip / (pitch / 2)
        out[:, :, 2:4] = self.player_vel * flip / cfg.player_max_speed
        out[:, :, 4] = self.stamina
        to_ball = self.ball_pos[:, None, :2] - self.player_pos
        out[:, :, 5:7] = to_ball * flip / pitch
        out[:, :, 7] = self.ball_pos[:, 2, None] / cfg.goal_height
        out[:, :, 8:10] = self.ball_vel[:, None, :2] * flip / cfg.kick_speed_max
        out[:, :, 10] = self.ball_vel[:, 2, None] / cfg.kick_speed_max
        # Mirroring the pitch reverses the sense of rotation.
        out[:, :, 11] = np.clip(self.ball_spin / 12.0, -1.0, 1.0)[:, None] * side

        rel = self.player_pos[:, None] - self.player_pos[:, :, None]  # [match, observer, other, xy]
        dist = np.einsum("...k,...k->...", rel, rel)
        rows = np.arange(n)[:, None, None]
        observers = np.arange(6)[None, :, None]
        start = 12
        for table, with_stamina in ((self._mates, True), (self._opponents, False)):
            order = np.argsort(dist[:, np.arange(6)[:, None], table], axis=2, kind="stable")
            ids = table[observers, order]
            features = [rel[rows, observers, ids] * flip[None, :, None] / pitch,
                        self.player_vel[rows, ids] * flip[None, :, None] / cfg.player_max_speed]
            if with_stamina:
                features.append(self.stamina[rows, ids][..., None])
            block = np.concatenate(features, axis=3)
            width = block.shape[2] * block.shape[3]
            out[:, :, start:start + width] = block.reshape(n, 6, width)
            start += width

        lead = (self.score[:, 0] - self.score[:, 1]) / 5.0
        out[:, :, 34] = lead[:, None] * side
        out[:, :, 35] = max(0.0, 1.0 - self.elapsed / cfg.match_seconds)
        ball_dist = np.linalg.norm(to_ball, axis=2)
        nearest = np.argmin(ball_dist, axis=1)
        near = (ball_dist[np.arange(n), nearest] <= cfg.kick_range) & (self.ball_pos[:, 2] <= 0.9)
        out[:, :, 36] = np.where(near, side[nearest], 0.0)[:, None] * side
        out[:, :, 37] = (self.kickoff_timer > 0.0)[:, None]
        # Pitch-scaled offsets make a ball one step away look almost like zero, so
        # the same facts are repeated as unit directions and a 0-1 closeness.
        goal = np.array([cfg.pitch_length / 2, 0.0])
        own = self.player_pos * flip
        for k, offset in enumerate((to_ball * flip, goal - own, -goal - own)):
            reach = np.linalg.norm(offset, axis=2)
            out[:, :, 38 + 3 * k:40 + 3 * k] = offset / np.maximum(reach, 1e-6)[..., None]
            out[:, :, 40 + 3 * k] = np.exp(-reach / 3.0)
        return out

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Advance all matches. Returns (rewards [match, team], newly finished).

        See GameConfig.reward for what is paid and when.
        Finished matches keep moving physically but can no longer score.
        """
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape != (self.n, 6, self.ACTION_SIZE):
            raise ValueError(f"actions must have shape {(self.n, 6, self.ACTION_SIZE)}")
        actions = np.clip(np.nan_to_num(actions, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
        actions[:, :, [0, 2, 6]] *= self.SIDE[None, :, None]  # attacking frame -> world frame
        dt = self.config.dt
        np.maximum(0.0, self.kick_timer - dt, out=self.kick_timer)
        np.maximum(0.0, self.kickoff_timer - dt, out=self.kickoff_timer)

        before = self.score.copy()
        self._move_players(actions[:, :, :2])
        self._resolve_player_collisions()
        for _ in range(self.config.ball_substeps):
            self._update_ball()
            self._resolve_player_ball_contacts()
        self._apply_kick(actions)

        self.steps += 1
        ended = np.full(self.n, self.steps >= self.config.max_steps)
        if self.config.golden_goal:
            ended |= self.score.sum(axis=1) > 0
        finished = ended & ~self.done
        self.done |= ended
        if self.config.reward == "goals":
            result = (self.score - before) @ np.array([1, -1])
        else:
            result = np.sign(self.score[:, 0] - self.score[:, 1]) * finished
        return np.stack([result, -result], axis=1).astype(np.float32), finished

    def _move_players(self, move: np.ndarray) -> None:
        cfg = self.config
        move = move / np.maximum(1.0, np.linalg.norm(move, axis=2, keepdims=True))
        speed_factor = (0.55 + 0.45 * self.stamina)[:, :, None]
        self.player_vel += move * (cfg.player_acceleration * speed_factor) * cfg.dt
        speed = np.linalg.norm(self.player_vel, axis=2, keepdims=True)
        self.player_vel *= np.minimum(1.0, cfg.player_max_speed * speed_factor / np.maximum(speed, 1e-8))
        self.player_vel *= cfg.player_drag
        self.player_pos += self.player_vel * cfg.dt

        effort = np.linalg.norm(move, axis=2)
        change = np.where(effort > 0.2, -cfg.stamina_drain * effort, cfg.stamina_recovery)
        np.clip(self.stamina + change, 0.0, 1.0, out=self.stamina)

        limit = np.array([cfg.pitch_length / 2, cfg.pitch_width / 2]) - cfg.player_radius
        np.clip(self.player_pos, -limit, limit, out=self.player_pos)

    def _resolve_player_collisions(self) -> None:
        min_dist = 2.0 * self.config.player_radius
        rel = self.player_pos[:, None] - self.player_pos[:, :, None]
        # Resolving one pair can push a player into another, so scan with a margin.
        close = np.einsum("...k,...k->...", rel, rel) < (min_dist * 2.0) ** 2
        for i in range(self.N_PLAYERS):
            for j in range(i + 1, self.N_PLAYERS):
                m = np.flatnonzero(close[:, i, j])
                if m.size == 0:
                    continue
                delta = self.player_pos[m, j] - self.player_pos[m, i]
                dist = np.linalg.norm(delta, axis=1)
                hit = (dist > 1e-9) & (dist < min_dist)
                m, delta, dist = m[hit], delta[hit], dist[hit, None]
                if m.size == 0:
                    continue
                normal = delta / dist
                push = normal * (min_dist - dist) * 0.5
                self.player_pos[m, i] -= push
                self.player_pos[m, j] += push
                relative = np.einsum("ij,ij->i", self.player_vel[m, j] - self.player_vel[m, i], normal)
                impulse = normal * (0.45 * np.minimum(0.0, relative))[:, None]
                self.player_vel[m, i] += impulse
                self.player_vel[m, j] -= impulse

    def _update_ball(self) -> None:
        """Advance the ball by one substep. Drag constants are per full step."""
        cfg = self.config
        part = 1.0 / cfg.ball_substeps
        dt = cfg.dt * part
        pos, vel = self.ball_pos, self.ball_vel
        air = pos[:, 2] > cfg.ball_radius + 1e-6
        curve = np.where(air, self.ball_spin * cfg.spin_curve * dt, 0.0)
        vx = vel[:, 0].copy()
        vel[:, 0] -= vel[:, 1] * curve
        vel[:, 1] += vx * curve
        vel[:, :2] *= np.where(air, cfg.ball_air_drag ** part, cfg.ball_ground_drag ** part)[:, None]
        # A grounded ball with upward velocity has just been lofted by a kick.
        flying = air | (vel[:, 2] > 0.0)
        vel[:, 2] = np.where(flying, vel[:, 2] - cfg.ball_gravity * dt, 0.0)
        pos += vel * dt

        landed = pos[:, 2] < cfg.ball_radius
        pos[landed, 2] = cfg.ball_radius
        bounce = landed & (vel[:, 2] < -0.7)
        settle = landed & ~bounce
        vel[bounce, 2] *= -cfg.ball_restitution
        vel[bounce, :2] *= 0.92
        vel[settle, 2] = 0.0
        vel[settle, :2] *= 0.965

        side_limit = cfg.pitch_width / 2 - cfg.ball_radius
        wall = np.abs(pos[:, 1]) > side_limit
        outward = wall & (vel[:, 1] * pos[:, 1] > 0.0)
        pos[wall, 1] = np.sign(pos[wall, 1]) * side_limit
        vel[outward, 1] *= -cfg.ball_restitution

        end_limit = cfg.pitch_length / 2 - cfg.ball_radius
        end = np.abs(pos[:, 0]) > end_limit
        goal = end & (np.abs(pos[:, 1]) <= cfg.goal_width / 2) & (pos[:, 2] <= cfg.goal_height)
        rebound = end & ~goal
        outward = rebound & (vel[:, 0] * pos[:, 0] > 0.0)
        pos[rebound, 0] = np.sign(pos[rebound, 0]) * end_limit
        vel[outward, 0] *= -cfg.ball_restitution
        # Spin decays over time; it cannot grow without a kick.
        self.ball_spin *= 0.992 ** part

        for m in np.flatnonzero(goal):
            team = 0 if pos[m, 0] > 0 else 1
            if not self.done[m]:
                self.score[m, team] += 1
                self.last_goal[m] = team
            self._restart_after_goal(m)

    def _restart_after_goal(self, m: int) -> None:
        self.ball_pos[m] = (0.0, 0.0, self.config.ball_radius)
        self.ball_vel[m] = 0.0
        self.ball_spin[m] = 0.0
        self.kickoff_timer[m] = 1.0
        self._place_players(m)

    def _resolve_player_ball_contacts(self) -> None:
        cfg = self.config
        reach = cfg.player_radius + cfg.ball_radius
        for i in range(self.N_PLAYERS):
            delta = self.ball_pos[:, :2] - self.player_pos[:, i]
            dist = np.linalg.norm(delta, axis=1)
            m = np.flatnonzero((dist < reach) & (self.ball_pos[:, 2] <= 1.0))
            if m.size == 0:
                continue
            normal = np.where(dist[m, None] < 1e-8, [1.0, 0.0], delta[m] / np.maximum(dist[m, None], 1e-8))
            self.ball_pos[m, :2] = self.player_pos[m, i] + normal * reach
            approach = np.einsum("ij,ij->i", self.ball_vel[m, :2] - self.player_vel[m, i], normal)
            self.ball_vel[m, :2] -= 1.25 * np.minimum(0.0, approach)[:, None] * normal
            self.ball_vel[m, :2] += self.player_vel[m, i] * (0.08 / cfg.ball_substeps)

    def _apply_kick(self, actions: np.ndarray) -> None:
        """Let the nearest ready player in range strike the ball (world-frame actions)."""
        cfg = self.config
        self.kicker[:] = -1
        distances = np.linalg.norm(self.player_pos - self.ball_pos[:, None, :2], axis=2)
        distances[(distances > cfg.kick_range) | (self.kick_timer > 0.0)] = np.inf
        # Only the nearest player can make contact this frame: no simultaneous
        # multi-player teleporting or arbitrary possession selection.
        nearest = np.argmin(distances, axis=1)
        rows = np.arange(self.n)
        action = actions[rows, nearest]
        power = (action[:, 4] + 1.0) * 0.5
        aim = np.linalg.norm(action[:, 2:4], axis=1)
        m = np.flatnonzero(
            np.isfinite(distances[rows, nearest]) & (self.ball_pos[:, 2] <= cfg.kick_height_limit)
            & (self.kickoff_timer <= 0.0) & (power >= cfg.kick_min_power) & (aim >= 1e-8)
        )
        if m.size == 0:
            return
        who, action = nearest[m], action[m]
        fraction = (power[m] - cfg.kick_min_power) / (1.0 - cfg.kick_min_power)
        strength = cfg.kick_speed_min + (cfg.kick_speed_max - cfg.kick_speed_min) * fraction
        direction = action[:, 2:4] / aim[m, None]
        self.ball_vel[m, :2] = direction * strength[:, None] + self.player_vel[m, who] * 0.2
        # Zero/negative lift means a ground kick; positive values create loft.
        self.ball_vel[m, 2] = cfg.kick_lift_max * np.maximum(0.0, action[:, 5])
        self.ball_spin[m] = action[:, 6] * 12.0
        self.kick_timer[m, who] = cfg.kick_cooldown
        self.kicker[m] = who

    def state_dict(self, m: int = 0) -> dict[str, Any]:
        """JSON-serialisable physical state of one match for faithful replay."""
        return {
            "step": self.steps,
            "time": self.elapsed,
            "player_positions": self.player_pos[m].tolist(),
            "player_velocities": self.player_vel[m].tolist(),
            "stamina": self.stamina[m].tolist(),
            "ball_position": self.ball_pos[m].tolist(),
            "ball_velocity": self.ball_vel[m].tolist(),
            "ball_spin": float(self.ball_spin[m]),
            "score": self.score[m].tolist(),
            "kick_cooldowns": self.kick_timer[m].tolist(),
            "kickoff_timer": float(self.kickoff_timer[m]),
            "kicker": int(self.kicker[m]),
        }

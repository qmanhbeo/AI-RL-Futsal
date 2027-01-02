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
    # Stamina. "reserve" (default) is a sprint reserve above critical speed, after
    # exercise physiology; "pace" is the earlier model of commit c7cfb69, kept so its
    # runs can be reproduced. Times are compressed: a match lasts two minutes, not forty.
    stamina_model: str = "reserve"
    # Reserve model. Running at or below critical speed is sustainable. Effort above
    # it spends a reserve of reserve_distance metres (D', the running form of W'),
    # and speeding up costs extra, as accelerating is like running uphill: a start
    # from standstill to top speed spends reserve_acceleration_cost of a full reserve.
    # Below critical speed the reserve refills exponentially, faster the further
    # below it a player runs: standing refills quickest, cruising near it hardly at all
    # (time constant tau / (1 - effort / critical speed), as in Skiba's W'bal). The
    # reserve has a fast part (reserve_fast_share, like phosphocreatine, tau
    # reserve_fast_tau standing) and a slow part (tau reserve_slow_tau), both spent in
    # proportion to what is left in each, after Chorley's bi-exponential model, so a
    # short breather brings back a burst but full freshness takes a real rest.
    # The top speed and acceleration a player can reach fall in a straight line with
    # the fast part (reserve_speed_part="fast": peak sprint power recovers as
    # phosphocreatine does, Bogdanis 1995) or with the whole reserve ("whole", as in
    # Morton's 3-parameter model), to reserve_empty_speed of the fresh values when it
    # is empty; then he cannot quite reach critical speed and so still recovers while
    # running flat out, slowly. With "fast", a short breather restores a full-speed
    # burst, and deep tiredness shows as shorter bursts: with the slow part low, a
    # sprint drains the fast part sooner.
    critical_speed: float = 0.6  # share of top speed
    reserve_distance: float = 24.0  # metres above critical speed
    reserve_acceleration_cost: float = 0.1
    reserve_fast_share: float = 0.4
    reserve_fast_tau: float = 3.0
    reserve_slow_tau: float = 15.0
    reserve_empty_speed: float = 0.5
    reserve_speed_part: str = "fast"
    # The acceleration cost is charged on speed smoothed over this many seconds, as
    # metabolic power is estimated from smoothed tracking data: step-to-step jitter
    # from exploration noise costs nothing, a real speed-up does. 0 charges raw speed.
    reserve_smoothing: float = 0.4
    # Pace model, per second. It refills at stamina_recovery and drains at
    # stamina_sprint_cost * pace ** stamina_exponent, where pace is speed as a
    # share of the top speed the player can reach now. A jog refills, about
    # three-quarter pace breaks even and only sprints cost: about 8 s flat out
    # empties it and about 15 s of jogging refills it. An empty player keeps
    # stamina_empty_speed of his top speed and acceleration: slowed, not stopped.
    stamina_recovery: float = 0.094
    stamina_sprint_cost: float = 0.219
    stamina_exponent: float = 3.0
    stamina_empty_speed: float = 0.75
    # "target": the length of the movement input chooses a pace, a share of the top
    # speed the player can reach now, and he accelerates towards it, so easing off is
    # as easy to choose as sprinting. "push" (commit c7cfb69): the input is a push, and
    # any input over about half reaches top speed.
    movement: str = "target"
    # With "target", the pace is the input's length to this power: below 1, a
    # moderate input already means a fast pace, so a sprint is easy to choose while
    # easing off below critical speed stays a clear choice (0.6: an input of 0.43 is
    # critical speed, 0.69 is 80% of top speed). 1.0 is a straight line.
    movement_curve: float = 0.6
    kickoff_position_noise: float = 0.2
    ball_start_noise: float = 0.4
    # Players block the ball up to this height: their whole body, as drawn. Commit
    # c7cfb69 and the runs up to 2f20cdc used 1.0 m, so a lofted ball passed through
    # chests and heads. With swept_contacts a ball is also stopped by any player it
    # crosses between substeps, instead of only one it ends a substep inside, so a
    # fast shot cannot skip through a body (the player who just kicked is exempt,
    # so a kick is never blocked by its own kicker).
    ball_block_height: float = 1.8
    swept_contacts: bool = True
    # Ball motion and body contacts are integrated in substeps: at 16 m/s a
    # single 0.1 s step would carry a shot straight through a defender.
    ball_substeps: int = 4
    seed: int = 0
    # "result" pays +1/0/-1 once, when the match ends. "goals" pays +1 for scoring
    # and -1 for conceding, at the goal, and nothing for the result itself.
    reward: str = "result"
    # "conceding": as in futsal, the team that concedes kicks off; the opening
    # kick-off goes to a coin toss. Until the kick, everyone stays in his own
    # half and the defending team stays kickoff_distance from the ball; only the
    # kicking team may play it. A kick-off not taken within kickoff_time_limit
    # passes to the other team. "either" is the old free-for-all restart.
    kickoff_rule: str = "conceding"
    kickoff_distance: float = 3.0
    kickoff_time_limit: float = 4.0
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
    # own(5) + ball(7) + two teammates(10) + three opponents with stamina(15)
    # + score/time/possession/restart/whose kick-off(5)
    # + direction and closeness of ball, opponent goal and own goal(9)
    # + the slow part of its own reserve(1) = 52
    OBSERVATION_SIZE = 52
    SIDE = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])

    def __init__(self, n_matches: int, config: GameConfig | None = None):
        self.config = config or GameConfig()
        if self.config.reward not in ("result", "goals"):
            raise ValueError(f"unknown reward: {self.config.reward}")
        if self.config.kickoff_rule not in ("conceding", "either"):
            raise ValueError(f"unknown kickoff rule: {self.config.kickoff_rule}")
        if self.config.stamina_model not in ("reserve", "pace"):
            raise ValueError(f"unknown stamina model: {self.config.stamina_model}")
        if self.config.movement not in ("target", "push"):
            raise ValueError(f"unknown movement: {self.config.movement}")
        if self.config.reserve_speed_part not in ("fast", "whole"):
            raise ValueError(f"unknown reserve speed part: {self.config.reserve_speed_part}")
        self.n = n = n_matches
        self.rngs = [np.random.default_rng(self.config.seed + i) for i in range(n)]
        self.steps = 0
        self.score = np.zeros((n, 2), dtype=np.int64)
        self.player_pos = np.zeros((n, 6, 2))
        self.player_vel = np.zeros((n, 6, 2))
        self.stamina = np.ones((n, 6))  # the whole reserve, 0-1
        self.reserve_slow = np.zeros((n, 6))  # its slow part, 0 to 1 - reserve_fast_share
        self.smooth_speed = np.zeros((n, 6))  # for the acceleration cost
        self.kick_timer = np.zeros((n, 6))
        self.ball_pos = np.zeros((n, 3))
        self.ball_vel = np.zeros((n, 3))
        self.ball_spin = np.zeros(n)
        self.kickoff_timer = np.zeros(n)
        self.kickoff_team = np.full(n, -1)  # team that must take the pending kick-off, or -1
        self.kickoff_wait = np.zeros(n)  # seconds the pending kick-off has been takeable
        self.kickoff_spot = np.zeros((n, 2))
        self.done = np.zeros(n, dtype=bool)
        self.last_goal = np.full(n, -1)
        self.kicker = np.full(n, -1)  # who kicked in the latest step, for replays
        teams = np.arange(6) // 3
        self._mates = np.array([[j for j in range(6) if j != i and teams[j] == teams[i]] for i in range(6)])
        self._opponents = np.array([[j for j in range(6) if teams[j] != teams[i]] for i in range(6)])
        self.reset()

    @property
    def top_speed(self) -> float:
        """Fastest a fresh player actually moves: the speed cap after one step of drag."""
        return self.config.player_max_speed * self.config.player_drag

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
        self.reserve_slow[:] = 1.0 - cfg.reserve_fast_share
        self.smooth_speed[:] = 0.0
        self.kick_timer[:] = 0.0
        self.player_vel[:] = 0.0
        self.ball_vel[:] = 0.0
        self.ball_spin[:] = 0.0
        self.kickoff_timer[:] = 0.0
        self.kickoff_team[:] = -1
        self.kickoff_wait[:] = 0.0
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
                if cfg.kickoff_rule == "conceding":  # coin toss for the opening kick-off
                    self.kickoff_team[m] = int(rng.integers(2))
                    self.kickoff_spot[m] = self.ball_pos[m, :2]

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
        for table in (self._mates, self._opponents):
            order = np.argsort(dist[:, np.arange(6)[:, None], table], axis=2, kind="stable")
            ids = table[observers, order]
            features = [rel[rows, observers, ids] * flip[None, :, None] / pitch,
                        self.player_vel[rows, ids] * flip[None, :, None] / cfg.player_max_speed,
                        self.stamina[rows, ids][..., None]]
            block = np.concatenate(features, axis=3)
            width = block.shape[2] * block.shape[3]
            out[:, :, start:start + width] = block.reshape(n, 6, width)
            start += width

        lead = (self.score[:, 0] - self.score[:, 1]) / 5.0
        out[:, :, 37] = lead[:, None] * side
        out[:, :, 38] = max(0.0, 1.0 - self.elapsed / cfg.match_seconds)
        ball_dist = np.linalg.norm(to_ball, axis=2)
        nearest = np.argmin(ball_dist, axis=1)
        near = (ball_dist[np.arange(n), nearest] <= cfg.kick_range) & (self.ball_pos[:, 2] <= 0.9)
        out[:, :, 39] = np.where(near, side[nearest], 0.0)[:, None] * side
        out[:, :, 40] = (self.kickoff_timer > 0.0)[:, None]
        # +1 when this player's team must take the pending kick-off, -1 when the rivals must.
        pending = np.where(self.kickoff_team >= 0, 1.0 - 2.0 * self.kickoff_team, 0.0)  # team 0 -> +1
        out[:, :, 41] = pending[:, None] * side
        # Pitch-scaled offsets make a ball one step away look almost like zero, so
        # the same facts are repeated as unit directions and a 0-1 closeness.
        goal = np.array([cfg.pitch_length / 2, 0.0])
        own = self.player_pos * flip
        for k, offset in enumerate((to_ball * flip, goal - own, -goal - own)):
            reach = np.linalg.norm(offset, axis=2)
            out[:, :, 42 + 3 * k:44 + 3 * k] = offset / np.maximum(reach, 1e-6)[..., None]
            out[:, :, 44 + 3 * k] = np.exp(-reach / 3.0)
        # How full the slow part of its own reserve is: a player can feel the
        # difference between a short-term and a deep tiredness, rivals cannot see it.
        if cfg.stamina_model == "reserve":
            out[:, :, 51] = self.reserve_slow / (1.0 - cfg.reserve_fast_share)
        else:
            out[:, :, 51] = self.stamina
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
        self._hold_kickoff_positions()
        for _ in range(self.config.ball_substeps):
            start = self.ball_pos.copy()
            self._update_ball()
            if self.config.swept_contacts:
                self._sweep_player_ball_contacts(start)
            self._resolve_player_ball_contacts()
        self._apply_kick(actions)
        self._update_kickoff(dt)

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

    def speed_factor(self) -> np.ndarray:
        """Share of fresh top speed and acceleration each player can reach now."""
        cfg = self.config
        if cfg.stamina_model == "pace":
            return cfg.stamina_empty_speed + (1.0 - cfg.stamina_empty_speed) * self.stamina
        if cfg.reserve_speed_part == "fast":
            level = np.clip((self.stamina - self.reserve_slow) / cfg.reserve_fast_share, 0.0, 1.0)
        else:
            level = self.stamina
        return cfg.reserve_empty_speed + (1.0 - cfg.reserve_empty_speed) * level

    def _move_players(self, move: np.ndarray) -> None:
        cfg = self.config
        move = move / np.maximum(1.0, np.linalg.norm(move, axis=2, keepdims=True))
        speed_factor = self.speed_factor()[:, :, None]
        before = np.einsum("...k,...k->...", self.player_vel, self.player_vel)
        if cfg.movement == "target":
            # Head for the chosen velocity (before drag), changing by at most the acceleration.
            length = np.linalg.norm(move, axis=2, keepdims=True)
            pace = length ** cfg.movement_curve / np.maximum(length, 1e-8)
            wanted = move * pace * (self.top_speed * speed_factor / cfg.player_drag)
            change = wanted - self.player_vel
            size = np.linalg.norm(change, axis=2, keepdims=True)
            most = cfg.player_acceleration * speed_factor * cfg.dt
            self.player_vel += change * np.minimum(1.0, most / np.maximum(size, 1e-8))
        else:
            self.player_vel += move * (cfg.player_acceleration * speed_factor) * cfg.dt
        speed = np.linalg.norm(self.player_vel, axis=2, keepdims=True)
        self.player_vel *= np.minimum(1.0, cfg.player_max_speed * speed_factor / np.maximum(speed, 1e-8))
        self.player_vel *= cfg.player_drag
        self.player_pos += self.player_vel * cfg.dt

        if cfg.stamina_model == "reserve":
            self._update_reserve(before)
        else:
            # The cost follows how hard a player actually runs, steeply: his speed as a
            # share of the top speed he can reach now. Movement input is no measure of
            # effort, because top speed is reachable with about half of it.
            pace = np.linalg.norm(self.player_vel, axis=2) / (self.top_speed * speed_factor[..., 0])
            change = cfg.stamina_recovery - cfg.stamina_sprint_cost * pace ** cfg.stamina_exponent
            np.clip(self.stamina + change * cfg.dt, 0.0, 1.0, out=self.stamina)

        limit = np.array([cfg.pitch_length / 2, cfg.pitch_width / 2]) - cfg.player_radius
        np.clip(self.player_pos, -limit, limit, out=self.player_pos)

    def effort(self, speed_squared_before: np.ndarray) -> np.ndarray:
        """Effort this step as an equivalent steady speed, m/s.

        Running speed plus the cost of any gain in speed: metabolic power is
        energy cost times speed, and accelerating raises the cost as running
        uphill does (di Prampero 2005). Here the gain in kinetic energy, of the
        smoothed speed, is charged so that a standing start to top speed spends
        reserve_acceleration_cost of a full reserve. Slowing down costs nothing
        beyond the running itself.
        """
        cfg = self.config
        speed = np.linalg.norm(self.player_vel, axis=2)
        if cfg.reserve_smoothing > 0.0:
            before = self.smooth_speed ** 2
            self.smooth_speed += (speed - self.smooth_speed) * min(1.0, cfg.dt / cfg.reserve_smoothing)
            after = self.smooth_speed ** 2
        else:
            before, after = speed_squared_before, speed ** 2
        gain = np.maximum(0.0, after - before) / self.top_speed ** 2
        return speed + gain * cfg.reserve_acceleration_cost * cfg.reserve_distance / cfg.dt

    def _update_reserve(self, speed_squared_before: np.ndarray) -> None:
        cfg = self.config
        critical = cfg.critical_speed * self.top_speed
        effort = self.effort(speed_squared_before)
        slow_cap = 1.0 - cfg.reserve_fast_share
        slow, fast = self.reserve_slow, self.stamina - self.reserve_slow
        # Above critical speed: spend the reserve, from each part in proportion to what is left in it.
        spend = np.maximum(0.0, effort - critical) * cfg.dt / cfg.reserve_distance
        keep = np.where(self.stamina > 1e-12, np.maximum(0.0, 1.0 - spend / np.maximum(self.stamina, 1e-12)), 0.0)
        # Below it: each part refills towards full, faster the further below critical speed.
        ease = np.maximum(0.0, 1.0 - effort / critical) * cfg.dt
        fast = np.where(spend > 0.0, fast * keep, cfg.reserve_fast_share - (cfg.reserve_fast_share - fast) * np.exp(-ease / cfg.reserve_fast_tau))
        slow = np.where(spend > 0.0, slow * keep, slow_cap - (slow_cap - slow) * np.exp(-ease / cfg.reserve_slow_tau))
        self.reserve_slow[:] = np.clip(slow, 0.0, slow_cap)
        self.stamina[:] = np.clip(self.reserve_slow + np.clip(fast, 0.0, cfg.reserve_fast_share), 0.0, 1.0)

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
            self._restart_after_goal(m, team)

    def _restart_after_goal(self, m: int, scorer: int) -> None:
        self.ball_pos[m] = (0.0, 0.0, self.config.ball_radius)
        self.ball_vel[m] = 0.0
        self.ball_spin[m] = 0.0
        self.kickoff_timer[m] = 1.0
        self._place_players(m)
        if self.config.kickoff_rule == "conceding":
            self.kickoff_team[m] = 1 - scorer
            self.kickoff_wait[m] = 0.0
            self.kickoff_spot[m] = 0.0

    def _hold_kickoff_positions(self) -> None:
        """Before a kick-off is taken: everyone in his own half, defenders clear of the ball."""
        m = np.flatnonzero(self.kickoff_team >= 0)
        if m.size == 0:
            return
        cfg = self.config
        own = -self.SIDE  # team 0 defends -x
        x = self.player_pos[m, :, 0]
        outside = x * own[None] < 0.0
        self.player_pos[m, :, 0] = np.where(outside, 0.0, x)
        self.player_vel[m, :, 0] = np.where(outside, 0.0, self.player_vel[m, :, 0])
        defending = (np.arange(6)[None] // 3) != self.kickoff_team[m, None]
        gap = self.player_pos[m] - self.kickoff_spot[m, None]
        dist = np.linalg.norm(gap, axis=2)
        close = defending & (dist < cfg.kickoff_distance)
        if close.any():
            # Push straight back towards their own goal side of the circle.
            direction = np.where(dist[..., None] > 1e-6, gap / np.maximum(dist[..., None], 1e-6),
                                 np.stack([own[None].repeat(m.size, 0), np.zeros((m.size, 6))], axis=2))
            direction[..., 0] = np.where(direction[..., 0] * own[None] < 0.0, 0.0, direction[..., 0])
            norm = np.linalg.norm(direction, axis=2, keepdims=True)
            direction = np.where(norm > 1e-6, direction / np.maximum(norm, 1e-6),
                                 np.stack([np.zeros((m.size, 6)), np.ones((m.size, 6))], axis=2))
            target = self.kickoff_spot[m, None] + direction * cfg.kickoff_distance
            self.player_pos[m] = np.where(close[..., None], target, self.player_pos[m])
            self.player_vel[m] = np.where(close[..., None], 0.0, self.player_vel[m])

    def _update_kickoff(self, dt: float) -> None:
        """End a kick-off once the ball is played; hand it over if it is not taken in time."""
        m = np.flatnonzero(self.kickoff_team >= 0)
        if m.size == 0:
            return
        moved = np.linalg.norm(self.ball_pos[m, :2] - self.kickoff_spot[m], axis=1) > 0.3
        taken = moved | (self.kicker[m] >= 0)
        self.kickoff_team[m[taken]] = -1
        waiting = m[~taken & (self.kickoff_timer[m] <= 0.0)]
        self.kickoff_wait[waiting] += dt
        late = waiting[self.kickoff_wait[waiting] >= self.config.kickoff_time_limit]
        self.kickoff_team[late] = 1 - self.kickoff_team[late]
        self.kickoff_wait[late] = 0.0

    def _resolve_player_ball_contacts(self) -> None:
        cfg = self.config
        reach = cfg.player_radius + cfg.ball_radius
        for i in range(self.N_PLAYERS):
            delta = self.ball_pos[:, :2] - self.player_pos[:, i]
            dist = np.linalg.norm(delta, axis=1)
            m = np.flatnonzero((dist < reach) & (self.ball_pos[:, 2] <= cfg.ball_block_height))
            if m.size == 0:
                continue
            normal = np.where(dist[m, None] < 1e-8, [1.0, 0.0], delta[m] / np.maximum(dist[m, None], 1e-8))
            self.ball_pos[m, :2] = self.player_pos[m, i] + normal * reach
            approach = np.einsum("ij,ij->i", self.ball_vel[m, :2] - self.player_vel[m, i], normal)
            self.ball_vel[m, :2] -= 1.25 * np.minimum(0.0, approach)[:, None] * normal
            self.ball_vel[m, :2] += self.player_vel[m, i] * (0.08 / cfg.ball_substeps)

    def _sweep_player_ball_contacts(self, start: np.ndarray) -> None:
        """Stop a ball that crossed a player's body during the substep but ended outside it."""
        cfg = self.config
        reach = cfg.player_radius + cfg.ball_radius
        end = self.ball_pos
        path = end[:, :2] - start[:, :2]
        length2 = np.maximum(np.einsum("ij,ij->i", path, path), 1e-12)
        flew = length2 < 1.5 ** 2  # a jump further than any shot in one substep is a restart after a goal
        best_t = np.full(self.n, np.inf)
        who = np.full(self.n, -1)
        for i in range(self.N_PLAYERS):
            rel = start[:, :2] - self.player_pos[:, i]
            b = np.einsum("ij,ij->i", rel, path)
            c = np.einsum("ij,ij->i", rel, rel) - reach ** 2
            disc = b * b - length2 * c
            t = (-b - np.sqrt(np.maximum(disc, 0.0))) / length2  # first touch along the path, 0-1
            z = start[:, 2] + t * (end[:, 2] - start[:, 2])
            ends_inside = np.linalg.norm(end[:, :2] - self.player_pos[:, i], axis=1) < reach
            hit = ((disc > 0) & (c > 0) & (t >= 0) & (t <= 1) & (z <= cfg.ball_block_height) & ~ends_inside
                   & (self.kicker != i) & flew & (t < best_t))
            best_t = np.where(hit, t, best_t)
            who = np.where(hit, i, who)
        m = np.flatnonzero(who >= 0)
        if m.size == 0:
            return
        i, t = who[m], best_t[m]
        self.ball_pos[m] = start[m] + t[:, None] * (end[m] - start[m])
        normal = self.ball_pos[m, :2] - self.player_pos[m, i]
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
        self.ball_pos[m, :2] = self.player_pos[m, i] + normal * (reach + 1e-4)
        approach = np.einsum("ij,ij->i", self.ball_vel[m, :2] - self.player_vel[m, i], normal)
        self.ball_vel[m, :2] -= 1.25 * np.minimum(0.0, approach)[:, None] * normal
        self.ball_vel[m, :2] += self.player_vel[m, i] * (0.08 / cfg.ball_substeps)

    def _apply_kick(self, actions: np.ndarray) -> None:
        """Let the nearest ready player in range strike the ball (world-frame actions)."""
        cfg = self.config
        self.kicker[:] = -1
        distances = np.linalg.norm(self.player_pos - self.ball_pos[:, None, :2], axis=2)
        distances[(distances > cfg.kick_range) | (self.kick_timer > 0.0)] = np.inf
        # Only the team taking a pending kick-off may play the ball.
        pending = self.kickoff_team >= 0
        distances[pending[:, None] & ((np.arange(6)[None] // 3) != self.kickoff_team[:, None])] = np.inf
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
            "reserve_slow": self.reserve_slow[m].tolist(),
            "ball_position": self.ball_pos[m].tolist(),
            "ball_velocity": self.ball_vel[m].tolist(),
            "ball_spin": float(self.ball_spin[m]),
            "score": self.score[m].tolist(),
            "kick_cooldowns": self.kick_timer[m].tolist(),
            "kickoff_timer": float(self.kickoff_timer[m]),
            "kickoff_team": int(self.kickoff_team[m]),
            "kicker": int(self.kicker[m]),
        }

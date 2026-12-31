"""Draw recorded matches. Reads replay files only: it cannot influence a result.

Positions, kicks, stamina and scores come from the replay. Faces, running legs,
dust and trails are decoration derived from that recorded motion.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1920, 1080, 30
INK, PAPER, YELLOW = (24, 20, 34), (250, 246, 236), (255, 214, 92)
# name, kit, dark kit, three players with their head style
TEAMS = {
    "ember": ("EMBER", (244, 84, 60), (150, 34, 30), (("CINDER", "cap"), ("BLAZE", "mohawk"), ("SOOT", "band"))),
    "tide": ("TIDE", (52, 142, 240), (18, 66, 150), (("REEF", "cap"), ("SQUALL", "mohawk"), ("BRINE", "band"))),
    "volt": ("VOLT", (250, 202, 40), (168, 112, 0), (("OHM", "cap"), ("ZAP", "mohawk"), ("FUSE", "band"))),
    "grove": ("GROVE", (60, 184, 112), (16, 98, 62), (("BARK", "cap"), ("FERN", "mohawk"), ("MOSS", "band"))),
    # Placeholders: names wait until each player's style is known.
    "blue": ("BLUE", (52, 142, 240), (18, 66, 150), (("BLUE 1", "cap"), ("BLUE 2", "mohawk"), ("BLUE 3", "band"))),
    "red": ("RED", (244, 84, 60), (150, 34, 30), (("RED 1", "cap"), ("RED 2", "mohawk"), ("RED 3", "band"))),
    # Experiment 02's cast. Names describe measured behaviour and were chosen after training.
    "sosobad": ("SOSOBAD", (52, 142, 240), (18, 66, 150), (("ROUTE ONE", "cap"), ("WORKHORSE", "mohawk"), ("PANENKA", "band"))),
    "pathetico": ("PATHETICO", (244, 84, 60), (150, 34, 30), (("THE WALL", "cap"), ("BALL HOG", "mohawk"), ("SPOILER", "band"))),
    "rookies": ("ROOKIES", (176, 196, 178), (104, 122, 108), (("BARK", "cap"), ("FERN", "mohawk"), ("MOSS", "band"))),
}
FONTS = [Path("/usr/share/fonts/truetype/google-fonts/ofl/anton/Anton-Regular.ttf")]  # else Pillow's default


@lru_cache(maxsize=64)
def font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONTS:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size)


@lru_cache(maxsize=512)
def text_sprite(text: str, size: int, colour: tuple, stroke: int = 0) -> np.ndarray:
    box = font(size).getbbox(text, stroke_width=stroke)
    image = Image.new("RGBA", (box[2] - box[0] + 4, box[3] - box[1] + 4), (*INK, 0))
    ImageDraw.Draw(image).text((2 - box[0], 2 - box[1]), text, font=font(size), fill=colour,
                               stroke_width=stroke, stroke_fill=INK)
    return np.asarray(image)


def paste(frame: np.ndarray, sprite: np.ndarray, x: float, y: float, anchor: str = "mm", alpha: float = 1.0) -> None:
    h, w = sprite.shape[:2]
    x = int(round(x - {"l": 0, "m": w / 2, "r": w}[anchor[0]]))
    y = int(round(y - {"t": 0, "m": h / 2, "b": h}[anchor[1]]))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    part = sprite[y0 - y:y1 - y, x0 - x:x1 - x]
    a = part[..., 3:].astype(np.float32) / 255.0 * alpha
    region = frame[y0:y1, x0:x1]
    region[:] = (region * (1 - a) + part[..., :3] * a).astype(np.uint8)


def label(frame, text, x, y, size, colour=PAPER, anchor="mm", stroke=0, alpha=1.0):
    paste(frame, text_sprite(text, size, colour, stroke), x, y, anchor, alpha)


def panel(frame, x0, y0, x1, y1, colour, alpha=1.0):
    x0, y0, x1, y1 = (int(v) for v in (x0, y0, x1, y1))
    region = frame[y0:y1, x0:x1]
    region[:] = (region * (1 - alpha) + np.array(colour) * alpha).astype(np.uint8)


class Camera:
    """Pinhole camera on the near touchline, looking down at a point on the pitch."""

    def __init__(self):
        self.x, self.y, self.zoom = 0.0, 0.0, 1.0
        self.update()

    def update(self) -> None:
        eye = np.array([self.x * 0.9, -21.0, 16.5])
        # Closer shots must track the ball's depth more tightly to keep it in frame.
        target = np.array([self.x, self.y * (0.4 + 0.9 * max(0.0, self.zoom - 1.0)) - 0.6, 0.0])
        forward = target - eye
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        self.eye, self.axes = eye, np.stack([right, np.cross(right, forward), forward])
        self.focal = 1560.0 * self.zoom

    def follow(self, x: float, y: float, zoom: float, rate: float = 0.06) -> None:
        self.x += (x - self.x) * rate
        self.y += (y - self.y) * rate
        self.zoom += (zoom - self.zoom) * rate
        self.update()

    def project(self, points) -> np.ndarray:
        """Return screen x, y and pixels-per-metre for each world point."""
        p = (np.atleast_2d(np.asarray(points, dtype=float)) - self.eye) @ self.axes.T
        scale = self.focal / p[:, 2]
        return np.stack([W / 2 + p[:, 0] * scale, H * 0.54 - p[:, 1] * scale, scale], axis=1)


def poly(frame, points, colour, alpha=1.0):
    pts = np.round(points[:, :2] * 16).astype(np.int32)
    if alpha >= 1:
        cv2.fillConvexPoly(frame, pts, colour, cv2.LINE_AA, 4)
        return
    lo = np.maximum(points[:, :2].min(0).astype(int) - 2, 0)
    hi = np.minimum(points[:, :2].max(0).astype(int) + 3, [W, H])
    if (lo >= hi).any():
        return
    region = frame[lo[1]:hi[1], lo[0]:hi[0]]
    layer = region.copy()
    cv2.fillConvexPoly(layer, pts - (lo * 16).astype(np.int32), colour, cv2.LINE_AA, 4)
    region[:] = cv2.addWeighted(layer, alpha, region, 1 - alpha, 0)


def disc(frame, x, y, r, colour, alpha=1.0, squash=1.0):
    angle = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    poly(frame, np.stack([x + r * np.cos(angle), y + r * squash * np.sin(angle)], axis=1), colour, alpha)


def limb(frame, a, b, width, colour):
    cv2.line(frame, tuple(int(v * 16) for v in a[:2]), tuple(int(v * 16) for v in b[:2]), colour,
             max(1, int(round(width))), cv2.LINE_AA, 4)


class Arena:
    TEXTURE = 48  # pixels per metre
    MARGIN = 9.0

    def __init__(self, config: dict):
        self.length, self.width = config["pitch_length"], config["pitch_width"]
        self.goal_w, self.goal_h = config["goal_width"], config["goal_height"]
        self.floor = self._floor()

    def _floor(self) -> np.ndarray:
        k, m = self.TEXTURE, self.MARGIN
        w, h = int((self.length + 2 * m) * k), int((self.width + 2 * m) * k)
        image = np.full((h, w, 3), (36, 30, 52), np.uint8)
        px = lambda x, y: (int((x + self.length / 2 + m) * k), int((y + self.width / 2 + m) * k))
        x0, y0 = px(-self.length / 2, -self.width / 2)
        x1, y1 = px(self.length / 2, self.width / 2)
        rng = np.random.default_rng(4)  # spectators around the court
        shirts = [(92, 78, 128), (120, 92, 140), (84, 104, 146), (142, 108, 112), (70, 62, 104), (168, 140, 124)]
        for row in range(int((h - y1) / (0.8 * k))):
            for seat in range(int(w / (0.62 * k))):
                if rng.random() < 0.8:
                    x = int((seat + 0.5 * (row % 2) + rng.uniform(0.35, 0.65)) * 0.62 * k)
                    y = int(y1 + (1.5 + row * 0.8) * k)
                    cv2.circle(image, (x, y), int(0.25 * k), shirts[rng.integers(6)], -1, cv2.LINE_AA)
                    cv2.circle(image, (x, y + int(0.3 * k)), int(0.14 * k), (206, 160, 128), -1, cv2.LINE_AA)
        image[y0:y1, x0:x1] = (38, 116, 118)
        for i in range(0, 10, 2):
            a = x0 + (x1 - x0) * i // 10
            image[y0:y1, a:a + (x1 - x0) // 10] = (42, 124, 125)
        line, white = 5, (226, 240, 232)
        cv2.rectangle(image, (x0, y0), (x1, y1), white, line, cv2.LINE_AA)
        cv2.line(image, px(0, -self.width / 2), px(0, self.width / 2), white, line, cv2.LINE_AA)
        cv2.circle(image, px(0, 0), int(2.4 * k), white, line, cv2.LINE_AA)
        cv2.circle(image, px(0, 0), 10, white, -1, cv2.LINE_AA)
        for sign in (-1, 1):
            cv2.ellipse(image, px(sign * self.length / 2, 0), (int(4.5 * k),) * 2, 0, 90, 270 if sign > 0 else -90,
                        white, line, cv2.LINE_AA)
        return image

    def draw_floor(self, frame: np.ndarray, cam: Camera) -> None:
        m = self.MARGIN
        corners = [(-self.length / 2 - m, -self.width / 2 - m), (self.length / 2 + m, -self.width / 2 - m),
                   (self.length / 2 + m, self.width / 2 + m), (-self.length / 2 - m, self.width / 2 + m)]
        h, w = self.floor.shape[:2]
        # Keep the near corners in front of the camera.
        near = -self.width / 2 - 3.0
        corners[0], corners[1] = (corners[0][0], near), (corners[1][0], near)
        top = (near + self.width / 2 + m) * self.TEXTURE
        screen = cam.project([(x, y, 0) for x, y in corners])[:, :2].astype(np.float32)
        source = np.array([(0, top), (w, top), (w, h), (0, h)], np.float32)
        cv2.warpPerspective(self.floor, cv2.getPerspectiveTransform(source, screen), (W, H), dst=frame,
                            flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=(36, 30, 52))

    def draw_board(self, frame, cam, a, b, colour, height=0.75) -> None:
        q = cam.project([(*a, 0), (*b, 0), (*b, height), (*a, height)])
        poly(frame, q, colour)
        limb(frame, q[2], q[3], 4, PAPER)

    def draw_back(self, frame, cam, colours) -> None:
        x, y, g = self.length / 2, self.width / 2, self.goal_w / 2
        for i in range(6):
            a, b = -x + self.length * i / 6, -x + self.length * (i + 1) / 6
            self.draw_board(frame, cam, (a, y), (b, y), ((62, 50, 92), (74, 60, 108))[i % 2])
        for sign, colour in zip((-1, 1), colours):
            self.draw_board(frame, cam, (sign * x, g), (sign * x, y), colour)
            self.draw_board(frame, cam, (sign * x, -y), (sign * x, -g), colour)
            self.draw_goal(frame, cam, sign)

    def draw_goal(self, frame, cam, sign) -> None:
        x, g, h, d = sign * self.length / 2, self.goal_w / 2, self.goal_h, sign * 1.1
        net = (150, 146, 176)
        for t in np.linspace(-g, g, 9):
            p = cam.project([(x, t, h), (x + d, t, h * 0.8), (x + d, t, 0)])
            limb(frame, p[0], p[1], 1, net), limb(frame, p[1], p[2], 1, net)
        for z in np.linspace(0, 1, 6):
            p = cam.project([(x, -g, z * h), (x + d, -g, z * h * 0.8), (x + d, g, z * h * 0.8), (x, g, z * h)])
            for i in range(3):
                limb(frame, p[i], p[i + 1], 1, net)
        p = cam.project([(x, -g, 0), (x, -g, h), (x, g, h), (x, g, 0)])
        for i in range(3):
            limb(frame, p[i], p[i + 1], 0.13 * p[i, 2], PAPER)


def load_replay(path: str | Path) -> tuple[dict, list[dict]]:
    with open(path, encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if rows[0].get("type") != "header":
        raise ValueError(f"{path} has no provenance header; record it again")
    return rows[0], rows[1:]


def timeline(header: dict, frames: list[dict], start: float, end: float, speed: float, goal_hold: float) -> list[dict]:
    """Resample recorded ticks to video frames, holding on each goal.

    The simulator resets positions in the same tick as a goal, so the ball's last
    recorded velocity carries it over the line before the cut to kickoff.
    """
    dt = header["config"]["dt"]
    keys = ("player_positions", "player_velocities", "ball_position", "ball_velocity", "stamina")
    out = []
    first = max(0, int(round(start / dt)))
    last = min(len(frames) - 1, int(round(end / dt)))
    steps = max(1, int(round(dt * FPS / speed)))
    for a, b in zip(frames[first:last], frames[first + 1:last + 1]):
        pa, pb = ({k: np.array(f[k]) for k in keys} for f in (a, b))
        goal = b["score"] != a["score"]
        for i in range(steps):
            u = i / steps
            if goal:
                state = {**pa, "player_positions": pa["player_positions"] + pa["player_velocities"] * u * dt,
                         "ball_position": pa["ball_position"] + pa["ball_velocity"] * u * dt}
            else:
                state = {k: pa[k] * (1 - u) + pb[k] * u for k in keys}
            out.append({**state, "time": a["time"] + u * dt, "score": a["score"], "kicker": a["kicker"] if i == 0 else -1,
                        "actions": b.get("actions")})
        if goal:
            scorer = 0 if b["score"][0] > a["score"][0] else 1
            limit = header["config"]["pitch_length"] / 2 + 0.85
            for i in range(int(goal_hold * FPS)):
                t = dt * 1.0 + i / FPS * speed
                slide = 0.35 * (1 - np.exp(-t / 0.35))
                ball = pa["ball_position"] + pa["ball_velocity"] * t
                ball[0] = np.clip(ball[0], -limit, limit)
                ball[1] = np.clip(ball[1], -header["config"]["goal_width"] / 2 + 0.2, header["config"]["goal_width"] / 2 - 0.2)
                ball[2] = max(0.11, pa["ball_position"][2] + pa["ball_velocity"][2] * t - 4.905 * t * t)
                out.append({**pa, "player_positions": pa["player_positions"] + pa["player_velocities"] * slide,
                            "ball_position": ball, "ball_velocity": np.zeros(3), "time": b["time"], "score": b["score"],
                            "kicker": -1, "goal": scorer, "goal_age": i / FPS, "actions": None})
    return out


class MatchRenderer:
    def __init__(self, header: dict, teams: tuple[str, str], caption: str = "", tag: str = "", note: str = "",
                 commentary: list[tuple[float, str]] | None = None, zoom: float | None = None):
        self.arena = Arena(header["config"])
        self.teams = [TEAMS[t] for t in teams]
        self.caption, self.tag, self.note = caption, tag, note
        self.commentary, self.zoom = commentary, zoom
        self.named = [None, None]  # the one player labelled in each team
        self.owner = None
        self.cam = Camera()
        self.facing = np.array([[1.0, 0]] * 3 + [[-1.0, 0]] * 3)
        self.stride = np.zeros(6)
        self.trail: list[tuple] = []
        self.puffs: list[list] = []
        self.flash = np.zeros(6)
        self.previous = None
        self.duration = header["config"]["match_seconds"]

    def draw(self, s: dict, index: int) -> np.ndarray:
        pos, vel, ball = s["player_positions"], s["player_velocities"], s["ball_position"]
        jumped = self.previous is not None and np.abs(pos - self.previous).max() > 1.5
        if jumped:
            self.trail.clear(), self.puffs.clear()
        frame = np.empty((H, W, 3), np.uint8)
        reach = np.linalg.norm(pos - ball[:2], axis=1)
        crowd = np.sort(reach)[2]  # pull back when the ball leaves the players
        zoom = self.zoom or float(np.interp(crowd, (4, 13), (1.4, 1.0)))
        for team in (0, 1):
            nearest = 3 * team + int(np.argmin(reach[3 * team:3 * team + 3]))
            if self.named[team] is None or reach[nearest] < reach[self.named[team]] - 0.6:
                self.named[team] = nearest
        if s["kicker"] >= 0:
            self.owner = s["kicker"]
        if self.commentary:
            said = [line for line in self.commentary if line[0] <= s["time"] + 1e-6]
            self.caption = said[-1][1] if said and ("goal" in s or s["time"] - said[-1][0] < 3.2) else ""
        self.cam.follow(np.clip(ball[0], -10, 10) * (0.5 + 0.8 * max(0.0, self.cam.zoom - 1.0)), np.clip(ball[1], -6, 6), zoom, 1.0 if self.previous is None or jumped else 0.06)
        cam = self.cam
        self.arena.draw_floor(frame, cam)
        self.arena.draw_back(frame, cam, [t[2] for t in self.teams])

        speed = np.linalg.norm(vel, axis=1)
        for i in range(6):
            if speed[i] > 0.6:
                self.facing[i] = self.facing[i] * 0.75 + vel[i] / speed[i] * 0.25
                self.facing[i] /= max(1e-6, np.linalg.norm(self.facing[i]))
            if speed[i] > 4.2 and index % 4 == i % 4:
                self.puffs.append([*pos[i], 0.0])
        if s["kicker"] >= 0:
            self.flash[s["kicker"]] = 1.0
        self.stride += (speed / FPS * 3.4) * ("goal" not in s)
        for puff in self.puffs:
            puff[2] += 1 / 14
            q = cam.project([(puff[0], puff[1], 0.05)])[0]
            disc(frame, q[0], q[1], (0.12 + 0.28 * puff[2]) * q[2], (214, 226, 220), 0.32 * (1 - min(1, puff[2])), 0.6)
        self.puffs = [p for p in self.puffs if p[2] < 1]

        self.trail.append((ball.copy(), float(np.linalg.norm(s["ball_velocity"]))))
        self.trail = self.trail[-14:]
        for i in range(6):
            q = cam.project([(*pos[i], 0.0)])[0]
            if i == self.owner:
                disc(frame, q[0], q[1], 0.66 * q[2], YELLOW, 0.9, 0.62)
            disc(frame, q[0] + 0.1 * q[2], q[1], 0.46 * q[2], (16, 52, 60), 0.5, 0.62)
            side = np.array([-self.facing[i][1], self.facing[i][0]])
            a = pos[i] + self.facing[i] * 0.55
            cone = [(*(pos[i] + self.facing[i] * 0.95), 0), (*(a + side * 0.22), 0), (*(a - side * 0.22), 0)]
            poly(frame, cam.project(cone), self.teams[i // 3][1])
        q = cam.project([(ball[0], ball[1], 0.0)])[0]
        disc(frame, q[0], q[1], 0.17 * q[2], (12, 40, 48), 0.6, 0.62)
        n = len(self.trail)
        for k in range(n - 1):
            if self.trail[k][1] > 4:
                a, b = cam.project([self.trail[k][0], self.trail[k + 1][0]])
                heat = min(1.0, self.trail[k][1] / 14)
                limb(frame, a, b, 0.2 * a[2] * (k + 1) / n, (255, int(240 - 110 * heat), int(200 - 150 * heat)))

        # Painter's order: far objects first.
        for depth, i in sorted([(-pos[i][1], i) for i in range(6)] + [(-ball[1], 6)]):
            if i == 6:
                q = cam.project([ball])[0]
                r = max(5.0, 0.17 * q[2])  # drawn slightly larger than its 0.11 m radius to stay visible
                disc(frame, q[0], q[1], r + 2, INK)
                disc(frame, q[0], q[1], r, (255, 255, 255))
                disc(frame, q[0] - r * 0.25, q[1] + r * 0.1, r * 0.33, (70, 64, 90))
            else:
                self._player(frame, i, pos[i], speed[i], s["stamina"][i])
        self.flash *= 0.86
        self._hud(frame, s)
        self.previous = pos.copy()
        return frame

    def _player(self, frame, i, xy, speed, stamina) -> None:
        _, kit, dark, people = self.teams[i // 3]
        name, style = people[i % 3]
        f = self.facing[i]
        side = np.array([-f[1], f[0]])
        at = lambda along, across, z: (*(xy + f * along + side * across), z)
        lean = 0.05 * min(speed, 5)
        swing = np.sin(self.stride[i]) * min(0.38, speed * 0.1)
        kick = self.flash[i] * 0.5
        p = self.cam.project([at(0, 0.13, 0.62), at(swing + kick, 0.14, 0.06 + max(0, swing) * 0.3),
                              at(0, -0.13, 0.62), at(-swing, -0.14, 0.06 + max(0, -swing) * 0.3),
                              at(0, 0, 0.72), at(lean, 0, 1.2), at(lean * 1.3, 0, 1.68), at(lean * 1.3 + 0.13, 0, 1.68),
                              at(lean, 0.3, 1.2), at(-swing * 0.8, 0.36, 0.8), at(lean, -0.3, 1.2), at(swing * 0.8, -0.36, 0.8)])
        m = p[4, 2]
        skin = ((236, 184, 140), (156, 100, 66), (206, 146, 100))[i % 3]
        for a, b in ((0, 1), (2, 3)):
            limb(frame, p[a], p[b], 0.2 * m, INK)
            limb(frame, p[a], p[b], 0.13 * m, dark)
            disc(frame, *p[b][:2], 0.1 * m, PAPER)
        for a, b in ((8, 9), (10, 11)):
            limb(frame, p[a], p[b], 0.17 * m, INK)
            limb(frame, p[a], p[b], 0.11 * m, skin)
        limb(frame, p[4], p[5], 0.66 * m, INK)
        limb(frame, p[4], p[5], 0.57 * m, kit)
        label(frame, str(i % 3 + 1), (p[4, 0] + p[5, 0]) / 2, (p[4, 1] + p[5, 1]) / 2, max(10, int(0.42 * m)), PAPER)
        x, y = p[6, :2]
        r = 0.23 * m
        disc(frame, x, y, r + 2.5, INK)
        disc(frame, x, y, r, skin)
        if style == "cap":
            poly(frame, np.array([(x + r * 1.05 * np.cos(t), y - r * 0.15 - r * 0.95 * np.sin(t)) for t in np.linspace(0, np.pi, 12)]), dark)
            limb(frame, (x, y - r * 0.2), (x + (p[7, 0] - x) * 2.4, y - r * 0.2 + (p[7, 1] - y) * 1.2), r * 0.35, dark)
        elif style == "mohawk":
            poly(frame, np.array([(x - r * 0.75, y - r * 0.6), (x - r * 0.45, y - r * 1.75), (x + r * 0.45, y - r * 1.75), (x + r * 0.75, y - r * 0.6)]), INK)
        else:
            limb(frame, (x - r * 0.9, y - r * 0.35), (x + r * 0.9, y - r * 0.35), r * 0.42, PAPER)
        if f[1] < 0.45:  # the near touchline is -y, so this player faces the camera
            for eye in (-0.36, 0.36):
                disc(frame, x + r * (eye + 0.4 * f[0]), y + r * 0.18, max(1.5, r * 0.13), INK)
        top = y - r * 2.2
        if i in self.named:
            label(frame, name, x, top - 15, 30, PAPER, stroke=3)
        w = 30
        panel(frame, max(0, x - w - 2), max(0, top), max(0, min(W, x + w + 2)), max(0, top + 9), INK)
        colour = (110, 224, 130) if stamina > 0.6 else (250, 200, 60) if stamina > 0.3 else (244, 84, 60)
        panel(frame, max(0, x - w), max(0, top + 2), max(0, min(W, x - w + 2 * w * stamina)), max(0, top + 7), colour)

    def _hud(self, frame, s) -> None:
        cx, y0, y1 = W // 2, 34, 108
        for sign, team, score in ((-1, self.teams[0], s["score"][0]), (1, self.teams[1], s["score"][1])):
            a, b = sorted((cx + sign * 74, cx + sign * 400))
            panel(frame, a, y0, b, y1, team[1])
            label(frame, team[0], cx + sign * 285, (y0 + y1) / 2, 54, INK if team[0] == "VOLT" else PAPER)
            a, b = sorted((cx + sign * 74, cx + sign * 160))
            panel(frame, a, y0, b, y1, PAPER)
            label(frame, str(score), cx + sign * 117, (y0 + y1) / 2, 64, INK)
        panel(frame, cx - 74, y0, cx + 74, y1, INK)
        left = max(0, int(np.ceil(self.duration - s["time"] - 1e-6)))
        label(frame, f"{left // 60}:{left % 60:02d}", cx, (y0 + y1) / 2, 48, PAPER)
        if self.note:
            label(frame, self.note, W - 48, (y0 + y1) / 2, 28, PAPER, "rm", stroke=2)
        if self.tag:
            sprite = text_sprite(self.tag, 44, INK)
            panel(frame, 48, y0, 48 + sprite.shape[1] + 44, y1, (255, 214, 92))
            paste(frame, sprite, 70, (y0 + y1) / 2, "lm")
        if self.caption:
            sprite = text_sprite(self.caption, 56, PAPER)
            panel(frame, cx - sprite.shape[1] / 2 - 36, 962, cx + sprite.shape[1] / 2 + 36, 1044, INK, 0.88)
            paste(frame, sprite, cx, 1003)
        if "goal" in s:
            grow = min(1.0, s["goal_age"] / 0.12)
            team = self.teams[s["goal"]]
            panel(frame, cx - 400 * grow, 116, cx + 400 * grow, 236, team[1])
            if grow == 1:
                label(frame, f"{team[0]} GOAL", cx, 176, 92, INK if team[0] == "VOLT" else PAPER)


def names_of(teams: tuple[str, str]) -> list[str]:
    return [person[0] for team in teams for person in TEAMS[team][3]]


def saved_by(before: dict, now: dict, half: float, mouth: float) -> int | None:
    """The defender who stopped a ball that was on course for goal, if any did in this tick."""
    (x, y, z), (vx, vy, vz) = before["ball_position"], before["ball_velocity"]
    if abs(vx) < 4.0:
        return None
    side = 1 if vx > 0 else -1  # the end the ball is heading for
    away = half - side * x
    if not 0 < away < 5.0 or abs(y + vy * away / abs(vx)) > mouth:
        return None
    flight = away / abs(vx)
    if z + vz * flight - 4.9 * flight**2 > 2.0 or side * now["ball_velocity"][0] > 0.3 * abs(vx):
        return None
    defenders = range(3, 6) if side > 0 else range(3)
    gaps = {i: float(np.hypot(now["player_positions"][i][0] - now["ball_position"][0],
                              now["player_positions"][i][1] - now["ball_position"][1])) for i in defenders}
    nearest = min(gaps, key=gaps.get)
    return nearest if gaps[nearest] < 1.0 else None


def commentate(header: dict, frames: list[dict], teams: tuple[str, str]) -> list[tuple[float, str]]:
    """Caption a match from its recorded kicks and goals; nothing here is written by hand."""
    names, clubs = names_of(teams), [TEAMS[t][0].title() for t in teams]
    half, mouth = header["config"]["pitch_length"] / 2, header["config"]["goal_width"] / 2
    total = header["config"]["match_seconds"]
    lines = [(0.0, f"Kick-off! {clubs[0]} attack right, {clubs[1]} attack left")]
    busy = 2.5  # do not replace a line before viewers can read it
    last, restart, direct, last_save = -1, False, False, -9.0
    calls = {total - 60: "One minute left", total - 30: "Thirty seconds left", total - 10: "Ten seconds left"}
    for before, now in zip(frames, frames[1:]):
        t = now["time"]
        if now["score"] != before["score"]:
            team = 0 if now["score"][0] > before["score"][0] else 1
            a, b = now["score"]
            state = f"{a}-{b}, all square" if a == b else f"{clubs[a < b]} lead {max(a, b)}-{min(a, b)}"
            who = names[last].title() if last >= 0 else clubs[team]
            text = f"{who} scores in his own net! {state}" if last >= 0 and last // 3 != team else (
                f"Straight from kickoff! {state}" if direct else f"{who} scores! {state}")
            lines.append((before["time"], text))
            busy, restart, direct, last = t + 1.2, True, False, -1
            continue
        stopper = saved_by(before, now, half, mouth)
        if stopper is not None and t >= last_save + 1.0:
            lines.append((t, f"{names[stopper].title()} saves it!"))
            busy = last_save = t + 1.4
        if now["kicker"] >= 0:
            who = now["kicker"]
            side = 1 if who < 3 else -1
            (x, y, _), (vx, vy, vz) = now["ball_position"], now["ball_velocity"]
            distance = float(np.hypot(half - side * x, y))
            on_target = side * vx > 1 and abs(y + vy * (half - side * x) / (side * vx)) < mouth
            direct = restart
            if on_target and distance > 6 and (t >= busy or restart):
                verb = "chips" if vz > 2 else "shoots"
                text = f"{names[who].title()} {verb} from kickoff" if restart else f"{names[who].title()} {verb} from {distance:.0f} metres"
                lines.append((t, text))
                busy = t + 1.6
            elif last >= 0 and last // 3 != who // 3 and t >= busy:
                lines.append((t, f"{names[who].title()} wins it for {clubs[who // 3]}"))
                busy = t + 1.6
            restart, last = False, who
        for at, text in list(calls.items()):
            if t >= at and t >= busy:
                lines.append((t, text))
                busy = t + 1.6
                del calls[at]
    a, b = frames[-1]["score"]
    lines.append((total - 0.05, f"Full time! {clubs[0]} {a}, {clubs[1]} {b}"))
    return lines


def draw_controls(frame: np.ndarray, action: list[float], name: str) -> None:
    """Show one player's seven recorded control values."""
    x0, y0 = 60, 170
    panel(frame, x0, y0, x0 + 430, y0 + 700, INK, 0.9)
    label(frame, f"{name}'S CONTROLS", x0 + 215, y0 + 42, 44, YELLOW)
    for k, title in enumerate(("RUN", "AIM")):
        cx, cy, r = x0 + 115 + 200 * k, y0 + 200, 78
        disc(frame, cx, cy, r, (62, 54, 84))
        dx, dy = action[2 * k], action[2 * k + 1]
        dx, dy = np.array([dx, dy]) / max(1.0, float(np.hypot(dx, dy)))
        limb(frame, (cx, cy), (cx + dx * r, cy - dy * r), 12, YELLOW)
        disc(frame, cx + dx * r, cy - dy * r, 17, PAPER)
        label(frame, title, cx, cy + 112, 38, PAPER)
    values = (("KICK POWER", (action[4] + 1) / 2, 0.0), ("LIFT", max(0.0, action[5]), 0.0), ("SPIN", (action[6] + 1) / 2, 0.5))
    for k, (title, value, base) in enumerate(values):
        y = y0 + 380 + 108 * k
        label(frame, title, x0 + 35, y, 38, PAPER, "lm")
        panel(frame, x0 + 35, y + 30, x0 + 395, y + 56, (62, 54, 84))
        lo, hi = sorted((base, value))
        panel(frame, x0 + 35 + 360 * lo, y + 30, x0 + 35 + 360 * hi, y + 56, YELLOW)
        if title == "KICK POWER":  # below this the player does not kick
            panel(frame, x0 + 33 + 360 * 0.55, y + 24, x0 + 37 + 360 * 0.55, y + 62, PAPER)


def draw_senses(frame: np.ndarray, painter: "MatchRenderer", s: dict, me: int, age: float) -> None:
    """Overlay the groups of numbers one player receives, one group at a time."""
    pos, ball = s["player_positions"], s["ball_position"]
    half = painter.arena.length / 2
    mates = [i for i in range(6) if i // 3 == me // 3 and i != me]
    rivals = [i for i in range(6) if i // 3 != me // 3]
    groups = [("Itself: position, speed and stamina", [], PAPER),
              ("The ball: where, how fast, how high, how much spin", [ball], (255, 255, 255)),
              ("Team-mates: where, how fast, how tired", [(*pos[i], 0.8) for i in mates], painter.teams[me // 3][1]),
              ("Rivals: where and how fast", [(*pos[i], 0.8) for i in rivals], painter.teams[1 - me // 3][1]),
              ("Both goals, the score and the clock", [(-half, 0, 0.8), (half, 0, 0.8)], YELLOW)]
    step = min(len(groups) - 1, int(age / 2.0))
    origin = painter.cam.project([(*pos[me], 0.9)])[0]
    pulse = 1 + 0.08 * np.sin(age * 6)
    for k in range(step + 1):
        _, targets, colour = groups[k]
        for target in targets:
            q = painter.cam.project([target])[0]
            grow = min(1.0, (age - 2.0 * k) / 0.4)
            end = origin[:2] + (q[:2] - origin[:2]) * grow
            limb(frame, origin, end, 9 if k == step else 4, INK)
            limb(frame, origin, end, 6 if k == step else 2, colour)
            if grow == 1:
                cv2.circle(frame, (int(q[0]), int(q[1])), int(34 * pulse), colour, 5, cv2.LINE_AA)
    cv2.circle(frame, (int(origin[0]), int(origin[1])), int(58 * pulse), PAPER, 7, cv2.LINE_AA)
    sprite = text_sprite(groups[step][0], 60, INK)
    panel(frame, W / 2 - sprite.shape[1] / 2 - 36, 952, W / 2 + sprite.shape[1] / 2 + 36, 1048, groups[step][2] if step else PAPER)
    paste(frame, sprite, W / 2, 1000)


def reward_card(age: float) -> np.ndarray:
    frame = np.full((H, W, 3), (36, 30, 52), np.uint8)
    panel(frame, 0, 0, W, 18, YELLOW)
    label(frame, "WHAT THEY'RE REWARDED FOR", W / 2, 150, 96, PAPER)
    for k, (title, value, colour) in enumerate((("WIN", "+1", (60, 184, 112)), ("DRAW", "0", (110, 100, 140)), ("LOSE", "-1", (244, 84, 60)))):
        if age > 0.5 + 0.45 * k:
            x = W / 2 + (k - 1) * 440
            panel(frame, x - 190, 270, x + 190, 570, colour)
            label(frame, title, x, 345, 76, PAPER)
            label(frame, value, x, 475, 150, PAPER)
    if age > 2.6:
        label(frame, "That's all, paid once when the match ends.", W / 2, 670, 66, YELLOW)
    if age > 4.4:
        label(frame, "Nothing for scoring. Nothing for passing. Nothing for touching the ball.", W / 2, 775, 62, PAPER)
    if age > 6.4:
        label(frame, "Early practice games were sudden death: the first goal wins.", W / 2, 880, 46, (190, 182, 214))
    return frame


def cast_card(teams: tuple[str, str], notes: list[str], age: float) -> np.ndarray:
    """Both line-ups, one player at a time, with a measured fact about each."""
    frame = np.full((H, W, 3), (36, 30, 52), np.uint8)
    for side, key in enumerate(teams):
        club, kit, dark, people = TEAMS[key]
        x0, x1 = 60 + side * 920, 940 + side * 920
        panel(frame, x0, 70, x1, 190, kit)
        label(frame, club, (x0 + x1) / 2, 130, 84, PAPER)
        for i, (name, _) in enumerate(people):
            if age > 0.6 + 0.8 * (2 * i + side):
                y = 230 + 260 * i
                panel(frame, x0, y, x1, y + 230, (52, 44, 74))
                panel(frame, x0, y, x0 + 130, y + 230, dark)
                label(frame, str(i + 1), x0 + 65, y + 115, 110, PAPER)
                label(frame, name, x0 + 165, y + 80, 76, YELLOW, "lm")
                label(frame, notes[3 * side + i], x0 + 165, y + 168, 42, PAPER, "lm")
    return frame


def title_card(lines: list[tuple[str, int, tuple]], accent: tuple, age: float, background: np.ndarray | None = None) -> np.ndarray:
    """Centred lines of (text, size, colour) that rise into place."""
    if background is None:
        frame = np.full((H, W, 3), (36, 30, 52), np.uint8)
    else:
        frame = (background * 0.28).astype(np.uint8)
    total = sum(size * 1.3 for _, size, _ in lines)
    y = H / 2 - total / 2
    panel(frame, 0, 0, W * min(1.0, age / 0.35), 18, accent)
    for i, (text, size, colour) in enumerate(lines):
        ease = 1 - (1 - np.clip((age - 0.12 * i) / 0.3, 0, 1)) ** 3
        if ease > 0:
            label(frame, text, W / 2, y + size * 0.65 + 40 * (1 - ease), size, colour, alpha=float(ease))
        y += size * 1.3
    return frame


class VideoWriter:
    """Encode RGB frames; the file only gets its final name once ffmpeg succeeds."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.temporary = self.path.with_name(self.path.stem + ".part.mp4")
        self.process = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
             "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(self.temporary)],
            stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        self.process.stdin.write(frame.tobytes())

    def close(self) -> None:
        self.process.stdin.close()
        if self.process.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {self.path}")
        self.temporary.replace(self.path)


def render_clip(replay: str | Path, out: str | Path, teams=("ember", "tide"), start=0.0, end=1e9, speed=1.0,
                caption="", tag="", goal_hold=1.6) -> int:
    header, frames = load_replay(replay)
    states = timeline(header, frames, start, end, speed, goal_hold)
    renderer, writer = MatchRenderer(header, teams, caption, tag), VideoWriter(out)
    for index, state in enumerate(states):
        writer.write(renderer.draw(state, index))
    writer.close()
    return len(states)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a recorded match to MP4 (needs ffmpeg and the 'video' extra).")
    parser.add_argument("--replay", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--teams", nargs=2, default=["ember", "tide"], choices=sorted(TEAMS))
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=1e9)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--caption", default="")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    count = render_clip(args.replay, args.out, tuple(args.teams), args.start, args.end, args.speed, args.caption, args.tag)
    print(json.dumps({"video": args.out, "frames": count, "seconds": count / FPS}))


if __name__ == "__main__":
    main()

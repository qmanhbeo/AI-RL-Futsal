"""Draw recorded matches. Reads replay files only: it cannot influence a result.

Positions, kicks, stamina and scores come from the replay. Faces, running legs,
dust and trails are decoration derived from that recorded motion.
"""

from __future__ import annotations

import argparse
import json
import re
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


# Pacing. Viewers read about three words a second once they have found the
# text, so every line stays up for at least reading_seconds of it.
WORDS_PER_SECOND = 3.2
JOINERS = {"and", "but", "or", "so", "then", "from", "with", "because", "while", "when", "after", "before", "until",
           "against", "than", "that", "which", "who"}


def reading_seconds(text: str) -> float:
    return max(1.8, 1.0 + len(text.split()) / WORDS_PER_SECOND)


def wrap(text: str, size: int, width: float) -> list[str]:
    """Break text into lines at phrase boundaries rather than wherever it overflows.

    Prefers a break after punctuation, then before a joining word such as "and"
    or "from", keeps lines about even and never leaves one word alone.
    """
    words = text.split()
    if len(words) < 4 or text_sprite(text, size, PAPER).shape[1] <= width:
        return [text]
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) > 1:  # a full stop is the best place to break; short sentences share a line
        lines: list[str] = []
        for sentence in sentences:
            joined = f"{lines[-1]} {sentence}" if lines else sentence
            if lines and text_sprite(joined, size, PAPER).shape[1] <= width and lines[-1][-1] in ".!?":
                lines[-1] = joined
            else:
                lines += wrap(sentence, size, width)
        return lines
    best, best_cost = None, float("inf")
    for k in range(2, len(words) - 1):
        first, rest = " ".join(words[:k]), " ".join(words[k:])
        a, b = (text_sprite(part, size, PAPER).shape[1] for part in (first, rest))
        cost = abs(a - b) / width + 4.0 * (max(a, b) > width)
        if words[k - 1][-1] in ",.;:!?" or words[k - 1].endswith("..."):
            cost -= 0.6
        elif words[k].lower() in JOINERS:
            cost -= 0.3
        if words[k - 1].lower() in JOINERS or words[k - 1].lower() in ("a", "an", "the", "his", "their", "no"):
            cost += 0.5  # do not end a line on a word that leads into the next
        if cost < best_cost:
            best, best_cost = k, cost
    first, rest = " ".join(words[:best]), " ".join(words[best:])
    return wrap(first, size, width) + wrap(rest, size, width)  # either half may still be too wide


def text_block(frame, text, x, y, size, colour=PAPER, width=1600, anchor="mm", stroke=0, alpha=1.0, spacing=1.15):
    """Draw wrapped text centred on (x, y); returns the block's height in pixels."""
    lines = wrap(text, size, width)
    height = size * spacing * len(lines)
    top = y - height / 2 if anchor[1] == "m" else y
    for i, line in enumerate(lines):
        label(frame, line, x, top + size * spacing * (i + 0.5), size, colour, anchor[0] + "m", stroke, alpha)
    return height


class Camera:
    """Pinhole camera on the near touchline, looking down at a point on the pitch."""

    def __init__(self):
        self.x, self.y, self.zoom = 0.0, 0.0, 1.0
        self.lift = 0.0  # extra look-ahead, metres, that keeps play clear of the scoreboard
        self.update()

    def update(self) -> None:
        eye = np.array([self.x * 0.9, -21.0, 16.5])
        # Closer shots must track the ball's depth more tightly to keep it in frame.
        target = np.array([self.x, self.y * (0.4 + 0.9 * max(0.0, self.zoom - 1.0)) - 0.6 + self.lift, 0.0])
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
    BOARD = 0.75  # painted boards
    # The simulator's walls have no top, so the ball rebounds at any height. Glass
    # above the boards shows where that happens; a kick cannot climb much above 3 m.
    GLASS = 3.4
    SURROUND = (44, 38, 62)
    NET = (150, 146, 176)

    def __init__(self, config: dict):
        self.length, self.width = config["pitch_length"], config["pitch_width"]
        self.goal_w, self.goal_h = config["goal_width"], config["goal_height"]
        self.floor = self._floor()
        self.rows, self.fans = self._stands()

    def _floor(self) -> np.ndarray:
        k, m = self.TEXTURE, self.MARGIN
        w, h = int((self.length + 2 * m) * k), int((self.width + 2 * m) * k)
        image = np.full((h, w, 3), self.SURROUND, np.uint8)
        px = lambda x, y: (int((x + self.length / 2 + m) * k), int((y + self.width / 2 + m) * k))
        x0, y0 = px(-self.length / 2, -self.width / 2)
        x1, y1 = px(self.length / 2, self.width / 2)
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

    def _stands(self):
        """Raked seating behind the far touchline and both ends, as 3D rows of steps and fans."""
        rng = np.random.default_rng(4)
        shirts = np.array([(92, 78, 128), (120, 92, 140), (84, 104, 146), (142, 108, 112), (70, 62, 104), (168, 140, 124),
                           (78, 116, 178), (176, 90, 84)])
        skins = np.array([(236, 184, 140), (156, 100, 66), (206, 146, 100)])
        L, Wd, depth, rise, count = self.length / 2, self.width / 2, 0.9, 0.5, 9
        rows, fans = [], []
        # (along-axis start, end, first row offset, which axis is "outward", sign)
        stands = [("far", -L - 2.6, L + 2.6, Wd + 1.0, 1, 1.0)] + [("end", -Wd - 0.6, Wd + 0.6, L + 2.0, 0, s) for s in (-1.0, 1.0)]
        for stand, (kind, a0, a1, first, axis, sign) in enumerate(stands):
            for r in range(count - 1, -1, -1):  # back rows first: front rows hide their feet
                out0, out1 = first + r * depth, first + (r + 1) * depth
                z0 = r * rise + 0.9

                def at(along, out, z):
                    return (along, sign * out, z) if axis == 1 else (sign * out, along, z)

                tread = np.array([at(a0, out0, z0), at(a1, out0, z0), at(a1, out1, z0), at(a0, out1, z0)])
                zb = 0.0 if r == 0 else z0 - rise
                riser = np.array([at(a0, out0, zb), at(a1, out0, zb), at(a1, out0, z0), at(a0, out0, z0)])
                shade = (52 + 4 * (r % 2), 44 + 4 * (r % 2), 74 + 5 * (r % 2))
                seats = np.arange(a0 + 0.3, a1 - 0.3, 0.62) + 0.31 * (r % 2)
                seats = seats[rng.random(len(seats)) < 0.82]
                body = np.array([at(t, out0 + 0.45, z0 + 0.45) for t in seats]).reshape(-1, 3)
                rows.append((riser, (34, 28, 48), tread, shade, len(fans), len(fans) + len(body)))
                for b in body:
                    fans.append((*b, *shirts[rng.integers(len(shirts))], *skins[rng.integers(3)], rng.uniform(0, 6.28)))
        return rows, np.array(fans, dtype=float)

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
                            flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=(28, 23, 40))

    def draw_stands(self, frame, cam, cheer: float | None = None) -> None:
        fans = self.fans
        bounce = np.zeros(len(fans)) if cheer is None else 0.18 * np.abs(np.sin(cheer * 9 + fans[:, 9]))
        body = cam.project(np.stack([fans[:, 0], fans[:, 1], fans[:, 2] + bounce], axis=1))
        head = cam.project(np.stack([fans[:, 0], fans[:, 1], fans[:, 2] + 0.42 + bounce], axis=1))
        visible = (body[:, 0] > -40) & (body[:, 0] < W + 40) & (body[:, 1] > -40) & (body[:, 1] < H + 40)
        for riser, dark, tread, shade, i0, i1 in self.rows:
            q = cam.project(riser)
            if q[:, 1].max() < -40 or q[:, 1].min() > H + 40:
                continue
            poly(frame, q, dark)
            poly(frame, cam.project(tread), shade)
            for i in range(i0, i1):
                if visible[i]:
                    r = body[i, 2]
                    cv2.circle(frame, (int(body[i, 0]), int(body[i, 1])), max(1, int(0.24 * r)), tuple(int(c) for c in fans[i, 3:6]), -1, cv2.LINE_AA)
                    cv2.circle(frame, (int(head[i, 0]), int(head[i, 1])), max(1, int(0.13 * r)), tuple(int(c) for c in fans[i, 6:9]), -1, cv2.LINE_AA)

    def draw_board(self, frame, cam, a, b, colour, alpha=1.0) -> None:
        q = cam.project([(*a, 0), (*b, 0), (*b, self.BOARD), (*a, self.BOARD)])
        poly(frame, q, colour, alpha)
        limb(frame, q[2], q[3], 4, PAPER)

    def draw_glass(self, frame, cam, a, b, bottom=None) -> None:
        bottom = self.BOARD if bottom is None else bottom
        q = cam.project([(*a, bottom), (*b, bottom), (*b, self.GLASS), (*a, self.GLASS)])
        poly(frame, q, (196, 226, 246), 0.13)
        limb(frame, q[2], q[3], 2, (196, 214, 236))
        span = np.hypot(b[0] - a[0], b[1] - a[1])
        for t in np.linspace(0, 1, max(2, int(span / 2.5) + 1)):
            p = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            q = cam.project([(*p, bottom), (*p, self.GLASS)])
            limb(frame, q[0], q[1], 1, (150, 168, 196))

    def draw_back(self, frame, cam, colours) -> None:
        """Everything that is always behind play: the far and end walls, glass and the inside of both goals."""
        x, y, g = self.length / 2, self.width / 2, self.goal_w / 2
        for i in range(6):
            a, b = -x + self.length * i / 6, -x + self.length * (i + 1) / 6
            self.draw_board(frame, cam, (a, y), (b, y), ((62, 50, 92), (74, 60, 108))[i % 2])
        self.draw_glass(frame, cam, (-x, y), (x, y))
        for sign, colour in zip((-1, 1), colours):
            self.draw_board(frame, cam, (sign * x, g), (sign * x, y), colour)
            self.draw_board(frame, cam, (sign * x, -y), (sign * x, -g), colour)
            self.draw_glass(frame, cam, (sign * x, -y), (sign * x, -g))
            self.draw_glass(frame, cam, (sign * x, g), (sign * x, y))
            self.draw_glass(frame, cam, (sign * x, -g), (sign * x, g), self.goal_h)
            self.draw_goal_back(frame, cam, sign)

    def draw_near(self, frame, cam) -> None:
        """The near boards, in front of everything; see-through so play behind them stays visible."""
        x, y = self.length / 2, self.width / 2
        q = cam.project([(-x, -y, 0), (x, -y, 0), (x, -y, self.BOARD), (-x, -y, self.BOARD)])
        poly(frame, q, (62, 50, 92), 0.42)
        limb(frame, q[2], q[3], 3, PAPER)
        for sign in (-1, 1):
            q = cam.project([(sign * x, -y, 0), (sign * x, -y, self.BOARD)])
            limb(frame, q[0], q[1], 3, PAPER)

    def draw_goal_back(self, frame, cam, sign) -> None:
        """Back net, roof and far side net: behind a ball that is in the goal."""
        x, g, h, d = sign * self.length / 2, self.goal_w / 2, self.goal_h, sign * 1.1
        for t in np.linspace(-g, g, 9):
            p = cam.project([(x, t, h), (x + d, t, h * 0.8), (x + d, t, 0)])
            limb(frame, p[0], p[1], 1, self.NET), limb(frame, p[1], p[2], 1, self.NET)
        for z in np.linspace(0, 1, 6):
            p = cam.project([(x + d, -g, z * h * 0.8), (x + d, g, z * h * 0.8), (x, g, z * h)])
            limb(frame, p[0], p[1], 1, self.NET), limb(frame, p[1], p[2], 1, self.NET)
        for t in np.linspace(0, 1, 4):  # far side net
            p = cam.project([(x + d * t, g, 0), (x + d * t, g, h * (1 - 0.2 * t))])
            limb(frame, p[0], p[1], 1, self.NET)

    def draw_goal_front(self, frame, cam, sign) -> None:
        """Near side net, posts and crossbar: in front of a ball that is in the goal."""
        x, g, h, d = sign * self.length / 2, self.goal_w / 2, self.goal_h, sign * 1.1
        for z in np.linspace(0, 1, 6):
            p = cam.project([(x, -g, z * h), (x + d, -g, z * h * 0.8)])
            limb(frame, p[0], p[1], 1, self.NET)
        for t in np.linspace(0, 1, 4):
            p = cam.project([(x + d * t, -g, 0), (x + d * t, -g, h * (1 - 0.2 * t))])
            limb(frame, p[0], p[1], 1, self.NET)
        p = cam.project([(x, -g, 0), (x, -g, h), (x, g, h), (x, g, 0)])
        for i in range(3):
            limb(frame, p[i], p[i + 1], 0.13 * p[i, 2] + 2, INK)
            limb(frame, p[i], p[i + 1], 0.13 * p[i, 2], PAPER)


def load_replay(path: str | Path) -> tuple[dict, list[dict]]:
    with open(path, encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if rows[0].get("type") != "header":
        raise ValueError(f"{path} has no provenance header; record it again")
    return rows[0], rows[1:]


def _ball_between(a: dict, b: dict, u: float, dt: float, radius: float, gravity: float = 9.81) -> np.ndarray:
    """Ball position a fraction u through a recorded tick, following its flight instead of a straight chord.

    Forward from the tick's start and backward from its end are each exact for
    free flight, so blending them keeps arcs smooth at 10 recorded ticks a second.
    A kick sets the velocity at the very end of a tick, so then only the forward
    path is used, corrected to arrive where the ball was recorded.
    """
    pa, va = np.asarray(a["ball_position"], float), np.asarray(a["ball_velocity"], float)
    pb, vb = np.asarray(b["ball_position"], float), np.asarray(b["ball_velocity"], float)
    t, s = u * dt, (1 - u) * dt
    ga = gravity if pa[2] > radius + 1e-3 or va[2] > 0 else 0.0
    gb = gravity if pb[2] > radius + 1e-3 or vb[2] < 0 else 0.0
    forward = pa + va * t - np.array([0, 0, 0.5 * ga * t * t])
    if b.get("kicker", -1) >= 0:
        end = pa + va * dt - np.array([0, 0, 0.5 * ga * dt * dt])
        out = forward + (pb - end) * u
    else:
        backward = pb - vb * s - np.array([0, 0, 0.5 * gb * s * s])
        out = forward * (1 - u) + backward * u
    out[2] = max(radius, out[2])
    return out


def timeline(header: dict, frames: list[dict], start: float, end: float, speed: float, goal_hold: float) -> list[dict]:
    """Resample recorded ticks to video frames, holding on each goal.

    The simulator resets positions in the same tick as a goal, so the ball's last
    recorded velocity carries it over the line before the cut to kickoff. Wall
    rebounds are marked so the renderer can show where the ball struck.
    """
    cfg = header["config"]
    dt, radius = cfg["dt"], cfg["ball_radius"]
    half = np.array([cfg["pitch_length"] / 2, cfg["pitch_width"] / 2])
    inside = half - cfg.get("player_radius", 0.36)  # players never leave the pitch
    keys = ("player_positions", "player_velocities", "ball_position", "ball_velocity", "stamina")
    if frames and "reserve_slow" in frames[0]:  # the sprint reserve's slow part, recorded since commit 80b075f
        keys += ("reserve_slow",)
    out = []
    first = max(0, int(round(start / dt)))
    last = min(len(frames) - 1, int(round(end / dt)))
    steps = max(1, int(round(dt * FPS / speed)))
    for a, b in zip(frames[first:last], frames[first + 1:last + 1]):
        pa, pb = ({k: np.array(f[k]) for k in keys} for f in (a, b))
        goal = b["score"] != a["score"]
        bounce = None if goal else wall_bounce(pa, pb, half, cfg["goal_width"] / 2, cfg["goal_height"], dt)
        for i in range(steps):
            u = i / steps
            if goal:
                state = {**pa, "player_positions": np.clip(pa["player_positions"] + pa["player_velocities"] * u * dt, -inside, inside),
                         "ball_position": pa["ball_position"] + pa["ball_velocity"] * u * dt}
            else:
                state = {k: pa[k] * (1 - u) + pb[k] * u for k in keys}
                state["ball_position"] = _ball_between(a, b, u, dt, radius, cfg["ball_gravity"])
            out.append({**state, "time": a["time"] + u * dt, "score": a["score"], "kicker": a["kicker"] if i == 0 else -1,
                        "actions": b.get("actions")})
        if bounce is not None:
            out[-steps + max(0, min(steps - 1, int(bounce[3] * steps)))]["bounce"] = bounce[:3]
        if goal:
            scorer = 0 if b["score"][0] > a["score"][0] else 1
            limit = cfg["pitch_length"] / 2 + 0.85
            for i in range(int(goal_hold * FPS)):
                t = dt * 1.0 + i / FPS * speed
                slide = 0.35 * (1 - np.exp(-t / 0.35))
                ball = pa["ball_position"] + pa["ball_velocity"] * t
                ball[0] = np.clip(ball[0], -limit, limit)
                ball[1] = np.clip(ball[1], -cfg["goal_width"] / 2 + 0.2, cfg["goal_width"] / 2 - 0.2)
                ball[2] = max(radius, pa["ball_position"][2] + pa["ball_velocity"][2] * t - 4.905 * t * t)
                players = np.clip(pa["player_positions"] + pa["player_velocities"] * slide, -inside, inside)
                out.append({**pa, "player_positions": players, "ball_position": ball, "ball_velocity": np.zeros(3),
                            "time": b["time"], "score": b["score"], "kicker": -1, "goal": scorer, "goal_age": i / FPS,
                            "actions": None})
    return out


def wall_bounce(a: dict, b: dict, half: np.ndarray, mouth: float, bar: float, dt: float = 0.1):
    """Where the ball struck a wall during a tick, as (x, y, z, fraction of the tick), or None."""
    (x, y, z), (vx, vy, _) = a["ball_position"], a["ball_velocity"]
    (x1, y1, z1), (wx, wy, _) = b["ball_position"], b["ball_velocity"]
    for axis, (p, v, w, q) in enumerate(((x, vx, wx, x1), (y, vy, wy, y1))):
        edge = half[axis] - 0.6
        if v * w < 0 and abs(v) > 1.0 and max(abs(p), abs(q)) > edge and np.sign(v) == np.sign(p if abs(p) > abs(q) else q):
            if axis == 0 and abs(y1) <= mouth and z1 <= bar:
                continue
            span = abs(half[axis] - abs(p))
            frac = float(np.clip(span / max(abs(v) * dt, 1e-6), 0, 1))
            hit = [x + vx * dt * frac, y + vy * dt * frac, max(0.11, z + (z1 - z) * frac)]
            hit[axis] = np.sign(v) * half[axis]
            return (*hit, frac)
    return None


class MatchRenderer:
    # Keep the ball and the players near it between the scoreboard and the caption.
    CLEAR_TOP, CLEAR_BOTTOM = 150, 935

    def __init__(self, header: dict, teams: tuple[str, str], caption: str = "", tag: str = "", note: str = "",
                 commentary: list[tuple[float, str]] | None = None, zoom: float | None = None):
        self.config = header["config"]
        self.arena = Arena(header["config"])
        self.teams = [TEAMS[t] for t in teams]
        self.caption, self.tag, self.note = caption, tag, note
        self.commentary, self.zoom = commentary, zoom
        self.named = [None, None]  # the one player labelled in each team
        self.ring = np.zeros(6)  # how strongly each player's on-the-ball ring shows
        self.cam = Camera()
        self.facing = np.array([[1.0, 0]] * 3 + [[-1.0, 0]] * 3)
        self.stride = np.zeros(6)
        self.trail: list[np.ndarray] = []
        self.puffs: list[list] = []
        self.marks: list[list] = []  # where the ball struck a wall: x, y, z, age
        self.flash = np.zeros(6)
        self.tops: dict[int, tuple] = {}
        self.previous = None
        self.duration = header["config"]["match_seconds"]
        self.reach = header["config"].get("kick_range", 0.78)

    def draw(self, s: dict, index: int) -> np.ndarray:
        pos, vel, ball = s["player_positions"], s["player_velocities"], np.asarray(s["ball_position"], float)
        jumped = self.previous is not None and np.abs(pos - self.previous).max() > 1.5
        if jumped:
            self.trail.clear(), self.puffs.clear(), self.marks.clear()
        frame = np.empty((H, W, 3), np.uint8)
        reach = np.linalg.norm(pos - ball[:2], axis=1)
        crowd = np.sort(reach)[2]  # pull back when the ball leaves the players
        zoom = self.zoom or float(np.interp(crowd, (4, 13), (1.4, 1.0)))
        for team in (0, 1):
            nearest = 3 * team + int(np.argmin(reach[3 * team:3 * team + 3]))
            if self.named[team] is None or reach[nearest] < reach[self.named[team]] - 0.6:
                self.named[team] = nearest
        # The ring marks whoever is on the ball now, not whoever kicked it last.
        nearest = int(np.argmin(reach))
        holder = nearest if reach[nearest] < self.reach + 0.25 and ball[2] < 1.0 and "goal" not in s else -1
        self.ring += ((np.arange(6) == holder) - self.ring) * 0.3
        if self.commentary:
            said = [line for line in self.commentary if line[0] <= s["time"] + 1e-6]
            if said:
                # A line that carries on from the one before ("...and in") is added to it, not swapped in.
                text, k = said[-1][1], len(said) - 1
                while text.startswith("...") and k > 0 and said[k - 1][1].endswith("...") and said[k][0] - said[k - 1][0] < 6:
                    k -= 1
                    text = said[k][1] + " " + text[3:]
                showing = "goal" in s or s["time"] - said[-1][0] < max(3.2, reading_seconds(text))
                self.caption = text if showing else ""
            else:
                self.caption = ""
        snap = self.previous is None or jumped
        self.cam.follow(np.clip(ball[0], -10, 10) * (0.5 + 0.8 * max(0.0, self.cam.zoom - 1.0)), np.clip(ball[1], -6, 6), zoom,
                        1.0 if snap else 0.06)
        self._keep_clear(pos, ball, reach, snap)
        cam, arena = self.cam, self.arena
        arena.draw_floor(frame, cam)
        arena.draw_stands(frame, cam, s.get("goal_age"))
        arena.draw_back(frame, cam, [t[2] for t in self.teams])
        if s.get("bounce") is not None:
            self.marks.append([*s["bounce"], 0.0])
        self._marks(frame, near=False)

        speed = np.linalg.norm(vel, axis=1)
        for i in range(6):
            if speed[i] > 0.6:
                self.facing[i] = self.facing[i] * 0.75 + vel[i] / speed[i] * 0.25
                self.facing[i] /= max(1e-6, np.linalg.norm(self.facing[i]))
            if speed[i] > 4.2 and index % 4 == i % 4:
                self.puffs.append([*pos[i], 0.0])
        if s["kicker"] >= 0:
            self.flash[s["kicker"]] = 1.0
            self.trail.clear()  # a new trail from each kick, instead of a kink in an old one
        self.stride += (speed / FPS * 3.4) * ("goal" not in s)
        for puff in self.puffs:
            puff[2] += 1 / 14
            q = cam.project([(puff[0], puff[1], 0.05)])[0]
            disc(frame, q[0], q[1], (0.12 + 0.28 * puff[2]) * q[2], (214, 226, 220), 0.32 * (1 - min(1, puff[2])), 0.6)
        self.puffs = [p for p in self.puffs if p[2] < 1]
        self.trail.append(ball.copy())
        self.trail = self.trail[-12:]
        ball_speed = float(np.linalg.norm(s["ball_velocity"]))

        for i in range(6):
            q = cam.project([(*pos[i], 0.0)])[0]
            if self.ring[i] > 0.05:
                disc(frame, q[0], q[1], 0.66 * q[2], YELLOW, 0.9 * self.ring[i], 0.62)
            disc(frame, q[0] + 0.1 * q[2], q[1], 0.46 * q[2], (16, 52, 60), 0.5, 0.62)
            side = np.array([-self.facing[i][1], self.facing[i][0]])
            a = pos[i] + self.facing[i] * 0.42
            cone = [(*(pos[i] + self.facing[i] * 0.74), 0), (*(a + side * 0.2), 0), (*(a - side * 0.2), 0)]
            poly(frame, cam.project(cone), self.teams[i // 3][1])

        in_goal = abs(ball[0]) > arena.length / 2
        self._ball_shadow(frame, ball)
        if in_goal:  # behind the posts, crossbar and near side net
            self._ball(frame, ball, ball_speed)
        for sign in (-1, 1):
            arena.draw_goal_front(frame, cam, sign)
        # Painter's order: far objects first, by distance from the camera.
        items = [(cam.project([(*pos[i], 0.9)])[0, 2], i) for i in range(6)]
        if not in_goal:
            items.append((cam.project([ball])[0, 2], 6))
        self.tops = {}
        for _, i in sorted(items):
            if i == 6:
                self._ball(frame, ball, ball_speed)
            else:
                self._player(frame, i, pos[i], speed[i], *self.legs(s, i), index)
        arena.draw_near(frame, cam)
        self._marks(frame, near=True)
        self._names(frame)
        self.flash *= 0.86
        self._hud(frame, s)
        self.previous = pos.copy()
        return frame

    def legs(self, s: dict, i: int) -> tuple[float, float | None]:
        """What the stamina bar shows: the sprint left, and how deep the tiredness goes.

        With the sprint reserve, top speed follows its fast part, so the bar is that
        part; a thin line under it is the slow part. Older replays show stamina alone.
        """
        return sprint_left(self.config, s, i)

    def _keep_clear(self, pos, ball, reach, snap: bool) -> None:
        """Shift the camera so the ball and nearby players stay out from under the scoreboard and caption."""
        close = [i for i in range(6) if reach[i] < 7.0]
        tops = np.array([(*ball[:2], ball[2] + 0.4)] + [(*pos[i], 2.4) for i in close])
        feet = np.array([(*ball[:2], 0.0)] + [(*pos[i], 0.0) for i in close])
        cam = self.cam
        relaxed = cam.lift * (0.0 if snap else 0.96)
        cam.lift = relaxed
        cam.update()
        for _ in range(10):
            top = cam.project(tops)
            bottom = cam.project(feet)[:, 1].max()
            k = int(np.argmin(top[:, 1]))
            if top[k, 1] < self.CLEAR_TOP:
                cam.lift += (self.CLEAR_TOP - top[k, 1] + 4) / top[k, 2] * 1.6
            elif bottom > self.CLEAR_BOTTOM and top[k, 1] > self.CLEAR_TOP + 30:
                cam.lift -= (bottom - self.CLEAR_BOTTOM + 4) / top[k, 2] * 1.6
            else:
                break
            cam.lift = float(np.clip(cam.lift, -5.0, 8.0))
            cam.update()

    def _ball_shadow(self, frame, ball) -> None:
        q = self.cam.project([(ball[0], ball[1], 0.0)])[0]
        height = max(0.0, ball[2] - 0.11)
        fade = 1.0 / (1.0 + 0.5 * height)
        disc(frame, q[0], q[1], (0.2 + 0.06 * height) * q[2], (8, 26, 32), 0.75 * fade, 0.62)

    def _ball(self, frame, ball, ball_speed) -> None:
        cam = self.cam
        n = len(self.trail)
        if n > 1 and ball_speed > 4:
            heat = min(1.0, ball_speed / 14)
            points = cam.project(self.trail)
            for k in range(n - 1):
                limb(frame, points[k], points[k + 1], 0.2 * points[k, 2] * (k + 1) / n,
                     (255, int(240 - 110 * heat), int(200 - 150 * heat)))
        q = cam.project([ball])[0]
        if ball[2] > 0.4:  # a thin line down to the shadow shows how high it is
            g = cam.project([(ball[0], ball[1], 0.0)])[0]
            limb(frame, q, g, 2, (200, 214, 222))
        r = max(5.0, 0.17 * q[2])  # drawn slightly larger than its 0.11 m radius to stay visible
        disc(frame, q[0], q[1], r + 2, INK)
        disc(frame, q[0], q[1], r, (255, 255, 255))
        disc(frame, q[0] - r * 0.25, q[1] + r * 0.1, r * 0.33, (70, 64, 90))

    def _marks(self, frame, near: bool) -> None:
        """A ring that spreads on the boards or glass where the ball hit."""
        half_w = self.arena.width / 2
        for mark in self.marks:
            x, y, z, age = mark
            if (y <= -half_w + 1e-6) != near:
                continue
            radius, alpha = 0.15 + 0.9 * age / 0.5, max(0.0, 1 - age / 0.5)
            angle = np.linspace(0, 2 * np.pi, 20, endpoint=False)
            if abs(abs(y) - half_w) < 1e-6:
                ring = np.stack([x + radius * np.cos(angle), np.full(20, y), z + radius * np.sin(angle)], axis=1)
            else:
                ring = np.stack([np.full(20, x), y + radius * np.cos(angle), z + radius * np.sin(angle)], axis=1)
            ring[:, 2] = np.maximum(ring[:, 2], 0.02)
            q = self.cam.project(ring)
            lo = np.maximum(q[:, :2].min(0).astype(int) - 4, 0)
            hi = np.minimum(q[:, :2].max(0).astype(int) + 5, [W, H])
            if (lo >= hi).any() or (q[:, 2] <= 0).any():
                continue
            region = frame[lo[1]:hi[1], lo[0]:hi[0]]
            layer = region.copy()
            pts = np.round((q[:, :2] - lo) * 16).astype(np.int32)
            cv2.polylines(layer, [pts], True, (255, 255, 255), 3, cv2.LINE_AA, 4)
            region[:] = cv2.addWeighted(layer, alpha, region, 1 - alpha, 0)
        if near:  # called once a frame, after the far marks
            for mark in self.marks:
                mark[3] += 1 / FPS
            self.marks = [m for m in self.marks if m[3] < 0.5]

    def _player(self, frame, i, xy, speed, stamina, deep=None, index=0) -> None:
        _, kit, dark, people = self.teams[i // 3]
        name, style = people[i % 3]
        f = self.facing[i]
        side = np.array([-f[1], f[0]])
        at = lambda along, across, z: (*(xy + f * along + side * across), z)
        lean = 0.022 * min(speed, 6)  # about 10 degrees at a jog, 15 at a sprint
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
            crown = y - r * 1.15
        elif style == "mohawk":
            poly(frame, np.array([(x - r * 0.75, y - r * 0.6), (x - r * 0.45, y - r * 1.75), (x + r * 0.45, y - r * 1.75), (x + r * 0.75, y - r * 0.6)]), INK)
            crown = y - r * 1.8
        else:
            limb(frame, (x - r * 0.9, y - r * 0.35), (x + r * 0.9, y - r * 0.35), r * 0.42, PAPER)
            crown = y - r * 1.1
        if f[1] < 0.45:  # the near touchline is -y, so this player faces the camera
            for eye in (-0.36, 0.36):
                disc(frame, x + r * (eye + 0.4 * f[0]), y + r * 0.18, max(1.5, r * 0.13), INK)
        # The stamina bar scales with the player and sits clear of his hair. It shows
        # the sprint he has left; red means his top speed is down by a third or more,
        # and it pulses when nearly empty. A thin line under it is the deeper tiredness.
        w, h = 0.48 * m, max(6.0, 0.12 * m)
        under = 0.0 if deep is None else max(3.0, 0.04 * m)
        top = crown - 0.1 * m - h - under
        panel(frame, max(0, x - w - 2), max(0, top - 2), max(0, min(W, x + w + 2)), max(0, top + h + under + 2), INK)
        colour = (110, 224, 130) if stamina > 0.6 else (250, 200, 60) if stamina > TIRED else (244, 84, 60)
        alpha = 1.0 if stamina > 0.2 else 0.55 + 0.45 * abs(np.sin(index * 0.35))
        panel(frame, max(0, x - w), max(0, top), max(0, min(W, x - w + 2 * w * stamina)), max(0, top + h), colour, alpha)
        if deep is not None:
            panel(frame, max(0, x - w), max(0, top + h + 1), max(0, min(W, x - w + 2 * w * deep)), max(0, top + h + under),
                  (150, 170, 230))
        self.tops[i] = (x, top - 2, m)

    def _names(self, frame) -> None:
        """Label one player per team, moving a label up when it would cover the other."""
        placed = []
        for i in sorted((i for i in self.named if i in self.tops), key=lambda i: -self.tops[i][2]):
            name = self.teams[i // 3][3][i % 3][0]
            x, top, m = self.tops[i]
            size = int(np.clip(0.5 * m, 22, 40))
            sprite = text_sprite(name, size, PAPER, 3)
            w, h = sprite.shape[1], sprite.shape[0]
            y = top - 4 - h
            for _ in range(4):
                box = (x - w / 2, y, x + w / 2, y + h)
                if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in placed):
                    break
                y -= h + 2
            placed.append((x - w / 2, y, x + w / 2, y + h))
            if y < top - 6 - h:  # moved: a short line ties it back to its player
                limb(frame, (x, y + h), (x, top - 2), 2, PAPER)
            paste(frame, sprite, x, y, "mt")

    def _hud(self, frame, s) -> None:
        cx, y0, y1 = W // 2, 34, 108
        for sign, team, score in ((-1, self.teams[0], s["score"][0]), (1, self.teams[1], s["score"][1])):
            a, b = sorted((cx + sign * 74, cx + sign * 400))
            panel(frame, a, y0, b, y1, team[1])
            size = 54  # shrink a long club name to fit its panel
            while size > 30 and text_sprite(team[0], size, PAPER).shape[1] > 220:
                size -= 4
            label(frame, team[0], cx + sign * 285, (y0 + y1) / 2, size, INK if team[0] == "VOLT" else PAPER)
            a, b = sorted((cx + sign * 74, cx + sign * 160))
            panel(frame, a, y0, b, y1, PAPER)
            label(frame, str(score), cx + sign * 117, (y0 + y1) / 2, 64, INK)
        panel(frame, cx - 74, y0, cx + 74, y1, INK)
        left = max(0, int(np.ceil(self.duration - s["time"] - 1e-6)))
        label(frame, f"{left // 60}:{left % 60:02d}", cx, (y0 + y1) / 2, 48, PAPER)
        if self.note:
            sprite = text_sprite(self.note, 30, PAPER)
            panel(frame, W - 48 - sprite.shape[1] - 20, y0 + 10, W - 28, y1 - 10, INK, 0.82)
            paste(frame, sprite, W - 38, (y0 + y1) / 2, "rm")
        if self.tag:
            sprite = text_sprite(self.tag, 44, INK)
            panel(frame, 48, y0, 48 + sprite.shape[1] + 44, y1, (255, 214, 92))
            paste(frame, sprite, 70, (y0 + y1) / 2, "lm")
        if self.caption:
            lines = wrap(self.caption, 56, 1500)
            widest = max(text_sprite(line, 56, PAPER).shape[1] for line in lines)
            top = 962 - 66 * (len(lines) - 1)
            panel(frame, cx - widest / 2 - 36, top, cx + widest / 2 + 36, 1044, INK, 0.88)
            for i, line in enumerate(lines):
                paste(frame, text_sprite(line, 56, PAPER), cx, top + 41 + 66 * i)
        if "goal" in s:
            grow = min(1.0, s["goal_age"] / 0.12)
            team = self.teams[s["goal"]]
            panel(frame, cx - 400 * grow, 116, cx + 400 * grow, 236, team[1])
            if grow == 1:
                label(frame, f"{team[0]} GOAL", cx, 176, 92, INK if team[0] == "VOLT" else PAPER)


TIRED = 0.4  # sprint left below which a player's top speed is down by about a third or more


def sprint_left(config: dict, s: dict, i: int) -> tuple[float, float | None]:
    """The fast part of player i's reserve as a share of full, and the slow part's, or stamina alone."""
    if config.get("stamina_model") == "reserve" and "reserve_slow" in s:
        fast_share = config["reserve_fast_share"]
        slow = float(s["reserve_slow"][i])
        return (float(np.clip((s["stamina"][i] - slow) / fast_share, 0, 1)),
                float(np.clip(slow / (1 - fast_share), 0, 1)))
    return float(s["stamina"][i]), None


def stamina_moments(header: dict, frames: list[dict]) -> list[dict]:
    """Moments where tiredness shows, from the recorded reserve alone.

    "gassed": a player near the ball runs his sprint down to TIRED (top speed down
    by a third or more). "burst": a player with plenty of sprint left, running near
    top speed, goes past a tired rival near the ball.
    """
    cfg = header["config"]
    if cfg.get("stamina_model") != "reserve" or not frames or "reserve_slow" not in frames[0]:
        return []
    top = cfg["player_max_speed"] * cfg["player_drag"]
    moments, quiet = [], {}
    previous = None
    for f in frames:
        t = f["time"]
        left = np.array([sprint_left(cfg, f, i)[0] for i in range(6)])
        pos, ball = np.array(f["player_positions"]), np.array(f["ball_position"][:2])
        speed = np.linalg.norm(np.array(f["player_velocities"]), axis=1)
        near = np.linalg.norm(pos - ball, axis=1)
        if previous is not None:
            for i in range(6):
                if previous[i] > TIRED >= left[i] and near[i] < 8 and t >= quiet.get(("gassed", i), -1):
                    moments.append({"time": t, "kind": "gassed", "player": i})
                    quiet[("gassed", i)] = t + 20
            for i in range(6):
                for j in range(6):
                    if i // 3 == j // 3 or left[i] < 0.7 or left[j] > TIRED or speed[i] < 0.8 * top:
                        continue
                    if (near[i] < 4 and near[j] < 4 and np.linalg.norm(pos[i] - pos[j]) < 3 and speed[i] > speed[j] + 1.5
                            and t >= quiet.get(("burst", i), -1)):
                        moments.append({"time": t, "kind": "burst", "player": i, "rival": j})
                        quiet[("burst", i)] = t + 8
        previous = left
    return moments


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


def turnover(recent: list[dict], who: int, half: float) -> str | None:
    """How a kick by `who` took the ball from the other team, if it really did.

    "clear" near his own goal, "tackle" when a rival was on the ball moments
    before, else None: a loose ball or an interception is not called a win.
    """
    side = 1 if who < 3 else -1  # the end he attacks
    x, y = recent[-1]["player_positions"][who] if recent else (0.0, 0.0)
    if side * x < -(half - 7.0) and abs(y) < 6.0:
        return "clear"
    rivals = range(3, 6) if who < 3 else range(3)
    for frame in recent:
        ball = np.array(frame["ball_position"][:2])
        if frame["ball_position"][2] < 1.0 and min(np.hypot(*(np.array(frame["player_positions"][i]) - ball)) for i in rivals) < 1.2:
            return "tackle"
    return None


def commentate(header: dict, frames: list[dict], teams: tuple[str, str]) -> list[tuple[float, str]]:
    """Caption a match from its recorded kicks and goals; nothing here is written by hand."""
    names, clubs = names_of(teams), [TEAMS[t][0].title() for t in teams]
    half, mouth = header["config"]["pitch_length"] / 2, header["config"]["goal_width"] / 2
    total = header["config"]["match_seconds"]
    lines = [(0.0, f"Kick-off! {clubs[0]} attack right, {clubs[1]} attack left")]
    busy = 3.0  # do not replace a line before viewers can read it
    last, restart, direct, last_save = -1, False, False, -9.0
    # Time calls only where the match is long enough for them to mean something.
    calls = {total - left: text for left, text in ((60, "One minute left"), (30, "Thirty seconds left"),
                                                   (10, "Ten seconds left")) if total >= 2 * left}
    recent: list[dict] = []

    def called(i: int) -> str:  # "Red's number 2" until a player has earned his name
        return f"{clubs[i // 3]} number {i % 3 + 1}" if names[i].startswith("NO.") else names[i].title()

    tired = {round(m["time"], 3): m for m in stamina_moments(header, frames)}
    for before, now in zip(frames, frames[1:]):
        t = now["time"]
        moment = tired.get(round(t, 3))
        if moment and t >= busy and now["score"] == before["score"]:
            text = (f"{called(moment['player'])} is out of gas" if moment["kind"] == "gassed"
                    else f"Fresh legs! {called(moment['player'])} burns past {called(moment['rival'])}")
            lines.append((t, text))
            busy = t + reading_seconds(text)
        recent = (recent + [before])[-8:]
        if now["score"] != before["score"]:
            team = 0 if now["score"][0] > before["score"][0] else 1
            a, b = now["score"]
            state = f"{a}-{b}, all square" if a == b else f"{clubs[a < b]} lead {max(a, b)}-{min(a, b)}"
            who = names[last].title() if last >= 0 else clubs[team]
            text = f"{who} scores in the wrong net! {state}" if last >= 0 and last // 3 != team else (
                f"Straight from kickoff! {state}" if direct else f"{who} scores! {state}")
            lines.append((before["time"], text))
            busy, restart, direct, last = t + reading_seconds(text) - 1.0, True, False, -1
            continue
        stopper = saved_by(before, now, half, mouth)
        if stopper is not None and t >= last_save + 1.0:
            lines.append((t, f"{names[stopper].title()} saves it!"))
            busy = last_save = t + reading_seconds(lines[-1][1])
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
                busy = t + reading_seconds(lines[-1][1])
            elif last >= 0 and last // 3 != who // 3 and t >= busy:
                change = turnover(recent, who, half)
                if change == "clear":
                    lines.append((t, f"{names[who].title()} clears it"))
                elif change == "tackle":
                    lines.append((t, f"{names[who].title()} wins it for {clubs[who // 3]}"))
                busy = t + reading_seconds(lines[-1][1]) if change else busy
            restart, last = False, who
        for at, text in list(calls.items()):
            if t >= at and t >= busy:
                lines.append((t, text))
                busy = t + reading_seconds(lines[-1][1])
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


def paced(config: dict) -> bool:
    """Whether a replay comes from the simulator with paced stamina and futsal kick-offs."""
    return "kickoff_rule" in config


def observation_count(config: dict) -> int:
    if "stamina_model" in config:  # the sprint reserve added how full its slow part is
        return 52
    return 51 if paced(config) else 47  # experiment 02 and earlier saw 47 numbers


SENSES_INTRO, SENSES_STEP = 3.0, 3.4  # seconds alone for the headline, then for each group


def senses_seconds() -> float:
    return SENSES_INTRO + 5 * SENSES_STEP + 0.6


def draw_senses(frame: np.ndarray, painter: "MatchRenderer", s: dict, me: int, age: float) -> None:
    """Overlay the groups of numbers one player receives, one group at a time, after the headline."""
    pos, ball = s["player_positions"], s["ball_position"]
    half = painter.arena.length / 2
    new = paced(painter.config)
    mates = [i for i in range(6) if i // 3 == me // 3 and i != me]
    rivals = [i for i in range(6) if i // 3 != me // 3]
    groups = [("Itself: position, speed, stamina", [], PAPER),
              ("The ball: position, speed, height, spin", [ball], (255, 255, 255)),
              ("Team-mates: position, speed, stamina", [(*pos[i], 0.8) for i in mates], painter.teams[me // 3][1]),
              ("Rivals: position, speed" + (", stamina" if new else ""), [(*pos[i], 0.8) for i in rivals], painter.teams[1 - me // 3][1]),
              ("The goals, the score, the clock" + (", whose kick-off" if new else ""), [(-half, 0, 0.8), (half, 0, 0.8)], YELLOW)]
    origin = painter.cam.project([(*pos[me], 0.9)])[0]
    pulse = 1 + 0.08 * np.sin(age * 6)
    cv2.circle(frame, (int(origin[0]), int(origin[1])), int(58 * pulse), PAPER, 7, cv2.LINE_AA)
    if age < SENSES_INTRO:
        return
    step = min(len(groups) - 1, int((age - SENSES_INTRO) / SENSES_STEP))
    for k in range(step + 1):
        _, targets, colour = groups[k]
        for target in targets:
            q = painter.cam.project([target])[0]
            grow = min(1.0, (age - SENSES_INTRO - SENSES_STEP * k) / 0.5)
            end = origin[:2] + (q[:2] - origin[:2]) * grow
            limb(frame, origin, end, 9 if k == step else 3, INK)
            limb(frame, origin, end, 6 if k == step else 2, colour if k == step else (150, 142, 176))
            if grow == 1 and k == step:
                cv2.circle(frame, (int(q[0]), int(q[1])), int(34 * pulse), colour, 5, cv2.LINE_AA)
    sprite = text_sprite(groups[step][0], 60, INK)
    fade = float(np.clip((age - SENSES_INTRO - SENSES_STEP * step) / 0.3, 0, 1))
    panel(frame, W / 2 - sprite.shape[1] / 2 - 36, 952, W / 2 + sprite.shape[1] / 2 + 36, 1048, groups[step][2] if step else PAPER, fade)
    paste(frame, sprite, W / 2, 1000, alpha=fade)


REWARD_LINES = [("That's all, paid once when the match ends.", 66, YELLOW),
                ("Nothing for scoring. Nothing for passing. Nothing for touching the ball.", 62, PAPER),
                ("Early practice games were sudden death: the first goal wins.", 46, (190, 182, 214))]


def reward_schedule() -> list[float]:
    """When each reward line appears: the next waits until the one before has been read."""
    times, at = [], 2.4
    for text, _, _ in REWARD_LINES:
        times.append(at)
        at += 0.8 * reading_seconds(text)
    return times


def reward_seconds() -> float:
    return reward_schedule()[-1] + reading_seconds(REWARD_LINES[-1][0]) + 0.8


def reward_card(age: float) -> np.ndarray:
    frame = np.full((H, W, 3), (36, 30, 52), np.uint8)
    panel(frame, 0, 0, W, 18, YELLOW)
    label(frame, "WHAT THEY'RE REWARDED FOR", W / 2, 150, 96, PAPER)
    for k, (title, value, colour) in enumerate((("WIN", "+1", (60, 184, 112)), ("DRAW", "0", (110, 100, 140)), ("LOSE", "-1", (244, 84, 60)))):
        if age > 0.6 + 0.5 * k:
            x = W / 2 + (k - 1) * 440
            panel(frame, x - 190, 270, x + 190, 570, colour)
            label(frame, title, x, 345, 76, PAPER)
            label(frame, value, x, 475, 150, PAPER)
    y = 630
    for (text, size, colour), at in zip(REWARD_LINES, reward_schedule()):
        ease = float(np.clip((age - at) / 0.35, 0, 1))
        height = len(wrap(text, size, 1700)) * size * 1.15
        if ease > 0:
            text_block(frame, text, W / 2, y + 20 * (1 - ease), size, colour, width=1700, anchor="mt", alpha=ease)
        y += height + 30
    return frame


def cast_schedule(k: int) -> float:
    """When the k-th player card appears, left and right alternately: time to read the one before."""
    return 0.8 + 1.9 * k


def cast_seconds() -> float:
    return cast_schedule(5) + 3.2


def cast_card(teams: tuple[str, str], notes: list[str], age: float) -> np.ndarray:
    """Both line-ups, one player at a time, with a measured fact about each."""
    frame = np.full((H, W, 3), (36, 30, 52), np.uint8)
    for side, key in enumerate(teams):
        club, kit, dark, people = TEAMS[key]
        x0, x1 = 60 + side * 920, 940 + side * 920
        panel(frame, x0, 70, x1, 190, kit)
        label(frame, club, (x0 + x1) / 2, 130, 84, PAPER)
        for i, (name, _) in enumerate(people):
            if age > cast_schedule(2 * i + side):
                y = 230 + 260 * i
                panel(frame, x0, y, x1, y + 230, (52, 44, 74))
                panel(frame, x0, y, x0 + 130, y + 230, dark)
                label(frame, str(i + 1), x0 + 65, y + 115, 110, PAPER)
                label(frame, name, x0 + 165, y + 80, 76, YELLOW, "lm")
                label(frame, notes[3 * side + i], x0 + 165, y + 168, 42, PAPER, "lm")
    return frame


def card_schedule(lines: list[tuple[str, int, tuple]]) -> list[float]:
    """When each line of a title card rises: the next waits until the one before has been read."""
    times, at = [], 0.15
    for text, size, _ in lines:
        times.append(at)
        at += 0.4 + len(text.split()) / WORDS_PER_SECOND * (0.6 if size >= 120 else 0.85)
    return times


def card_seconds(lines: list[tuple[str, int, tuple]]) -> float:
    """Long enough to read every line, then a short pause before the cut."""
    return card_schedule(lines)[-1] + reading_seconds(lines[-1][0]) * (0.6 if lines[-1][1] >= 120 else 1.0) + 0.9


def title_card(lines: list[tuple[str, int, tuple]], accent: tuple, age: float, background: np.ndarray | None = None) -> np.ndarray:
    """Centred lines of (text, size, colour) that rise into place one after another, wrapped at phrase breaks."""
    if background is None:
        frame = np.full((H, W, 3), (36, 30, 52), np.uint8)
    else:
        frame = (background * 0.28).astype(np.uint8)
    blocks = [wrap(text, size, 1700) for text, size, _ in lines]
    total = sum(size * 1.3 * len(block) for block, (_, size, _) in zip(blocks, lines))
    y = H / 2 - total / 2
    panel(frame, 0, 0, W * min(1.0, age / 0.35), 18, accent)
    for block, (_, size, colour), at in zip(blocks, lines, card_schedule(lines)):
        ease = 1 - (1 - np.clip((age - at) / 0.35, 0, 1)) ** 3
        for line in block:
            if ease > 0:
                label(frame, line, W / 2, y + size * 0.65 + 40 * (1 - ease), size, colour, alpha=float(ease))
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

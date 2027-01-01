"""Synthesised match audio, timed from the recorded kicks and goals in a clip."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

RATE = 44100


def _noise(seconds: float, low: float, high: float, seed: int) -> np.ndarray:
    n = int(seconds * RATE)
    spectrum = np.fft.rfft(np.random.default_rng(seed).normal(size=n))
    freq = np.fft.rfftfreq(n, 1 / RATE)
    spectrum *= np.exp(-0.5 * (np.log(np.maximum(freq, 1) / np.sqrt(low * high)) / np.log(high / low) * 2) ** 2)
    out = np.fft.irfft(spectrum, n)
    return out / np.abs(out).max()


def kick(strength: float) -> np.ndarray:
    t = np.arange(int(0.16 * RATE)) / RATE
    thump = np.sin(2 * np.pi * (70 * t + 5 * (1 - np.exp(-t * 45)))) * np.exp(-t * 28)
    return (thump + 0.25 * _noise(0.16, 900, 3000, 1) * np.exp(-t * 90)) * (0.35 + 0.5 * strength)


def whistle() -> np.ndarray:
    t = np.arange(int(0.5 * RATE)) / RATE
    tone = np.sin(2 * np.pi * 2350 * t + 5 * np.sin(2 * np.pi * 32 * t))
    return 0.16 * tone * np.minimum(1, t * 60) * np.minimum(1, (0.5 - t) * 30)


def cheer(seconds: float = 2.8) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return 0.55 * _noise(seconds, 350, 1500, 2) * np.minimum(1, t * 5) * np.exp(-np.maximum(0, t - 0.7) * 1.5)


def ooh(seconds: float = 1.6) -> np.ndarray:
    """The crowd's gasp at a save or a near miss: a rise and fall, lower than a cheer."""
    t = np.arange(int(seconds * RATE)) / RATE
    return 0.32 * _noise(seconds, 220, 800, 4) * np.sin(np.pi * np.minimum(1, t / seconds)) ** 1.5


def pulse(seconds: float, bpm: float = 112.0) -> np.ndarray:
    """A quiet bass-and-drum loop under the whole video."""
    out = np.zeros(int(seconds * RATE) + RATE)
    beat = 60 / bpm
    notes = [55.0, 55.0, 65.41, 49.0]
    for i in range(int(seconds / beat * 2) + 1):
        at = int(i * beat / 2 * RATE)
        t = np.arange(int(beat / 2 * RATE)) / RATE
        f = notes[(i // 16) % 4] * (2 if i % 8 in (3, 6) else 1)
        sound = 0.10 * np.tanh(2.5 * np.sin(2 * np.pi * f * t)) * np.exp(-t * 7)
        if i % 4 == 0:
            sound += 0.22 * np.sin(2 * np.pi * (48 * t + 4 * (1 - np.exp(-t * 40)))) * np.exp(-t * 16)
        if i % 2 == 1:
            sound += 0.035 * _noise(beat / 2, 5000, 11000, i % 4)[:len(t)] * np.exp(-t * 60)
        out[at:at + len(t)] += sound
    return out[:int(seconds * RATE)]


def excitement(seconds: float, samples: list[tuple[float, float]]) -> np.ndarray:
    """The crowd's excitement per audio sample: rises within a fraction of a second, settles over two."""
    n = int(seconds * RATE)
    if not samples:
        return np.zeros(n)
    hop = RATE // 50
    times = np.arange(0, n, hop) / RATE
    at, level = np.array(sorted(samples)).T
    raw = np.interp(times, at, level, left=0.0, right=0.0)
    gaps = np.searchsorted(at, times)  # silent where no clip supplied a level nearby
    near = np.minimum(np.abs(times - at[np.clip(gaps - 1, 0, len(at) - 1)]), np.abs(times - at[np.clip(gaps, 0, len(at) - 1)]))
    raw[near > 0.2] = 0.0
    smooth, value = np.zeros_like(raw), 0.0
    for k, target in enumerate(raw):
        value += (target - value) * (0.25 if target > value else 0.01)
        smooth[k] = value
    return np.interp(np.arange(n) / RATE, times, smooth)


def mix(seconds: float, events: list[tuple[float, str, float]], path: str | Path,
        music: list[tuple[float, float, float, float]] | None = None) -> None:
    """Write a WAV. Events are (time, 'kick' | 'goal' | 'whistle' | 'ooh', strength) and (time, 'crowd', level):
    the crowd's excitement from 0 to 1, sampled over the clips and silent between. Music is (start, end, bpm, level)."""
    track = np.zeros(int(seconds * RATE) + 4 * RATE)
    crowd = _noise(8.0, 250, 900, 3)
    murmur = np.resize(np.concatenate([crowd, crowd[::-1]]), int(seconds * RATE))
    track[:int(seconds * RATE)] += murmur * (0.045 + 0.13 * excitement(seconds, [(at, level) for at, kind, level in events if kind == "crowd"]))
    events = [event for event in events if event[1] != "crowd"]
    for start, end, bpm, level in music or [(0.0, seconds, 112.0, 1.0)]:
        loop = pulse(end - start, bpm) * level
        track[int(start * RATE):int(start * RATE) + len(loop)] += loop
    for at, kind, strength in events:
        sound = {"kick": lambda: kick(strength), "goal": cheer, "whistle": whistle, "ooh": ooh}[kind]()
        start = int(at * RATE)
        track[start:start + len(sound)] += sound[:max(0, len(track) - start)]
    track = np.tanh(track[:int(seconds * RATE)] * 1.2)
    fade = int(1.2 * RATE)
    track[-fade:] *= np.linspace(1, 0, fade)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1), stream.setsampwidth(2), stream.setframerate(RATE)
        stream.writeframes((track * 30000).astype("<i2").tobytes())

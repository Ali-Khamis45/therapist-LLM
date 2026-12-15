"""Make the two click sounds for the lamp switch in the web client.

The sounds are synthesised here, so they have no outside source or licence. Each is a
short switch click: a noise transient, two ringing tones from the mechanism, and a low
thump from the body. "On" is brighter, "off" is duller and a little lower.

    uv run python tools/make_lamp_sounds.py      # needs ffmpeg for the MP3 step

Writes web/src/sounds/lamp-on.mp3 and lamp-off.mp3.
"""

from __future__ import annotations

import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

RATE = 44_100
OUT = Path(__file__).resolve().parent.parent / "web" / "src" / "sounds"


def ring(freq: float, decay: float, length: float, start: float = 0.0) -> np.ndarray:
    """A tone that dies away. `decay` is the time, in seconds, to fall to about a third."""
    t = np.arange(int(RATE * length)) / RATE
    tone = np.sin(2 * np.pi * freq * t) * np.exp(-t / decay)
    return np.concatenate([np.zeros(int(RATE * start)), tone])


def burst(decay: float, length: float, seed: int, start: float = 0.0) -> np.ndarray:
    """A very short puff of noise: the contact snapping over."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(RATE * length)) / RATE
    noise = rng.uniform(-1, 1, t.size) * np.exp(-t / decay)
    # Take the harsh top off with a short moving average.
    noise = np.convolve(noise, np.ones(4) / 4, mode="same")
    return np.concatenate([np.zeros(int(RATE * start)), noise])


def mix(length: float, *parts: tuple[float, np.ndarray]) -> np.ndarray:
    out = np.zeros(int(RATE * length))
    for gain, part in parts:
        part = part[: out.size]
        out[: part.size] += gain * part
    # Fade the last 10 ms so the file never ends on a step.
    fade = int(RATE * 0.01)
    out[-fade:] *= np.linspace(1, 0, fade)
    return out / np.max(np.abs(out)) * 0.7


def click_on() -> np.ndarray:
    # Two parts, 38 ms apart: the lever going over, then seating.
    return mix(
        0.2,
        (1.0, burst(0.0012, 0.02, seed=1)),
        (0.55, ring(3150, 0.006, 0.06)),
        (0.35, ring(5200, 0.004, 0.05)),
        (0.5, ring(240, 0.018, 0.12)),
        (0.6, burst(0.0015, 0.02, seed=2, start=0.038)),
        (0.4, ring(2500, 0.008, 0.08, start=0.038)),
        (0.3, ring(180, 0.022, 0.14, start=0.038)),
    )


def click_off() -> np.ndarray:
    return mix(
        0.2,
        (1.0, burst(0.0016, 0.02, seed=3)),
        (0.5, ring(2100, 0.007, 0.07)),
        (0.25, ring(3900, 0.004, 0.05)),
        (0.65, ring(165, 0.024, 0.15)),
        (0.45, burst(0.0018, 0.02, seed=4, start=0.03)),
        (0.3, ring(1700, 0.008, 0.08, start=0.03)),
    )


def save(name: str, samples: np.ndarray) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        wav = Path(folder) / "click.wav"
        with wave.open(str(wav), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(RATE)
            handle.writeframes((samples * 32767).astype("<i2").tobytes())
        target = OUT / f"{name}.mp3"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(wav),
                "-codec:a",
                "libmp3lame",
                "-b:a",
                "128k",
                str(target),
            ],
            check=True,
        )
        print(f"{target.relative_to(OUT.parent.parent.parent)}: {target.stat().st_size} bytes")


if __name__ == "__main__":
    save("lamp-on", click_on())
    save("lamp-off", click_off())

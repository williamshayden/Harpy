"""Reproducible hidden performance for two-second sound matching episodes.

The evaluator draws a performance once, then plays both target and every patch
with those exact settings. Actor observations omit the seed and timing labels.
"""

from dataclasses import dataclass

import numpy as np

from harpy.tasks.sound_match.patch import Patch
from harpy.tasks.sound_match.renderer import (
    FRAME_COUNT,
    SAMPLE_RATE_HZ,
    _envelope,
    _filter_in_place,
    _voice,
)

PERFORMANCE_ID = "harpy-variable-performance-v1"


@dataclass(frozen=True, slots=True)
class Performance:
    onset_ms: int
    hold_ms: int
    phases: tuple[float, float, float]

    def __post_init__(self):
        if (
            type(self.onset_ms) is not int
            or not 0 <= self.onset_ms <= 150
            or type(self.hold_ms) is not int
            or not 760 <= self.hold_ms <= 1090
            or not isinstance(self.phases, tuple)
            or len(self.phases) != 3
            or any(type(p) is not float or not 0 <= p < np.pi * 2 for p in self.phases)
        ):
            raise ValueError("Invalid performance parameters")

    def to_dict(self) -> dict:
        return {
            "id": PERFORMANCE_ID,
            "onset_ms": self.onset_ms,
            "hold_ms": self.hold_ms,
            "phases": list(self.phases),
        }


def performance_for(seed: int) -> Performance:
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Performance seed must be a nonnegative 63-bit integer")
    rng = np.random.Generator(np.random.PCG64(seed))
    return Performance(
        int(rng.integers(151)),
        int(rng.integers(760, 1091)),
        tuple(float(x) for x in rng.uniform(0, 2 * np.pi, 3)),
    )


def render_performance(patch: Patch, performance: Performance) -> np.ndarray:
    if not isinstance(patch, Patch) or not isinstance(performance, Performance):
        raise ValueError("Expected a legal synth patch and performance")
    scale = SAMPLE_RATE_HZ // 1000
    onset = scale * performance.onset_ms
    off = scale * performance.hold_ms
    active = off + scale * patch.release_ms
    samples = np.zeros(active, dtype=np.float64)
    for voice, note in enumerate(patch.notes_cents):
        samples += _voice(
            note, patch.waveform, active, phase_radians=performance.phases[voice]
        ) / len(patch.notes_cents)
    _filter_in_place(samples, patch.brightness_hz)
    samples *= _envelope(patch, active, note_off_frame=off)
    samples *= 0.5 * 10.0 ** (patch.gain_db / 20.0)
    if not np.isfinite(samples).all() or np.max(np.abs(samples)) > 1:
        raise RuntimeError("Renderer produced invalid audio")
    out = np.zeros(FRAME_COUNT, dtype=np.float32)
    out[onset : onset + active] = samples
    return out


def render_episode(patch: Patch, seed: int | None) -> np.ndarray:
    if seed is None:
        from harpy.tasks.sound_match.renderer import render

        return render(patch)
    return render_performance(patch, performance_for(seed))

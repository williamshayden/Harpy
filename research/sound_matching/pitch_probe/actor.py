"""Experimental pitch-only baseline for sustained single notes in sound-match-v1."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from harpy.tasks.sound_match.models import ActorSpec, Observation, Propose, Submit


def _estimate_cents(observation: Observation) -> int | None:
    # The fundamental is the strongest harmonic of these four synth waveforms.
    # Window the held note, excluding release and the silent tail. Zero padding
    # samples the peak more densely for a three-point parabolic interpolation.
    held = observation.target_audio[: observation.note_off_frame]
    size = 8 * len(held)
    spectrum = np.abs(np.fft.rfft(held * np.hanning(len(held)), n=size))
    peak = int(spectrum.argmax())
    if peak == 0 or peak == len(spectrum) - 1:
        return None
    left, center, right = spectrum[peak - 1 : peak + 2]
    curvature = 2 * center - left - right
    offset = 0.5 * (right - left) / curvature if curvature > 0 else 0.0
    frequency = (peak + offset) * observation.sample_rate_hz / size
    cents = round(6900 + 1200 * math.log2(frequency / 440))
    low, high = observation.allowed_values["bounds"]["notes_cents"]
    return max(low, min(cents, high))


class PitchProbe:
    """Propose at most one pitch change, then submit the heard candidate."""

    def __init__(self) -> None:
        self.proposed = False

    def decide(self, observation: Observation) -> Propose | Submit:
        if (
            self.proposed
            or len(observation.patch.notes_cents) != 1
            or observation.editable_fields != ("notes_cents",)
            or observation.render_budget_remaining < 1
            or observation.decision_budget_remaining < 2
        ):
            return Submit(model_calls=0)
        cents = _estimate_cents(observation)
        if cents is None or observation.patch.notes_cents == (cents,):
            return Submit(model_calls=0)
        self.proposed = True
        return Propose(replace(observation.patch, notes_cents=(cents,)), model_calls=0)


def pitch_probe_spec() -> ActorSpec:
    """Opt in explicitly. Unsupported tasks submit the initial candidate."""
    return ActorSpec(
        name="pitch-probe",
        factory=PitchProbe,
        metadata={
            "kind": "untrained-baseline",
            "algorithm": "hann-interpolated-fft-peak",
            "version": 1,
            "scope": "single-note pitch edits only",
            "training": "none",
            "model_calls": 0,
        },
        artifact_paths=(Path(__file__),),
    )

"""Replace only the pitches of the first inverse model proposal."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from harpy.tasks.sound_match.inverse import inverse_actor_spec
from harpy.tasks.sound_match.models import ActorSpec, Observation, Propose


def peak_notes(observation: Observation) -> tuple[int, ...] | None:
    held = observation.target_audio[: observation.note_off_frame]
    size = 8 * len(held)
    magnitudes = np.abs(np.fft.rfft(held * np.hanning(len(held)), n=size))
    peaks = (
        np.flatnonzero((magnitudes[1:-1] > magnitudes[:-2]) & (magnitudes[1:-1] >= magnitudes[2:]))
        + 1
    )
    lo, hi = observation.allowed_values["bounds"]["notes_cents"]
    notes = set()
    for index in peaks[np.argsort(-magnitudes[peaks], kind="stable")]:
        left, center, right = magnitudes[index - 1 : index + 2]
        curve = 2 * center - left - right
        if not np.isfinite(curve) or curve <= 0:
            continue
        frequency = (index + (right - left) / (2 * curve)) * observation.sample_rate_hz / size
        cents = round(6900 + 1200 * math.log2(frequency / 440))
        if lo <= cents <= hi:
            notes.add(cents)
        if len(notes) == len(observation.patch.notes_cents):
            return tuple(sorted(notes))
    return None


class HybridActor:
    def __init__(self, inverse):
        self.inverse = inverse
        self.first = True

    def decide(self, observation):
        proposal = self.inverse.decide(observation)
        if not self.first:
            return proposal
        self.first = False
        if isinstance(proposal, Propose) and "notes_cents" in observation.editable_fields:
            notes = peak_notes(observation)
            if notes is not None:
                return replace(proposal, patch=replace(proposal.patch, notes_cents=notes))
        return proposal


def hybrid_spec(model: Path) -> ActorSpec:
    original = inverse_actor_spec(model, refine=True)
    return ActorSpec(
        name="fft-inverse-refine-0",
        factory=lambda: HybridActor(original.factory()),
        metadata={
            **original.metadata,
            "algorithm": "inverse-with-fft-pitches-then-pattern-search",
            "pitch_initialization": "hann-interpolated-local-peaks-v1",
        },
        artifact_paths=(*original.artifact_paths, Path(__file__)),
    )

"""Public observations and discrete legal edits, shared by training and inference."""

from dataclasses import replace

import numpy as np

from harpy.tasks.sound_match.inverse_features import conditioning, log_spectrogram
from harpy.tasks.sound_match.patch import PARAMETER_BOUNDS, WAVEFORMS, Patch

# An action is one edit, never a list of candidates to render and rank.
STEPS = {
    "attack_ms": (10, 60),
    "decay_ms": (20, 100),
    "sustain_db": (1, 5),
    "release_ms": (25, 150),
    "gain_db": (1, 4),
}
ACTIONS = (
    *(("notes_cents", i, d) for i in range(3) for d in (-100, -25, 25, 100)),
    *(("waveform", 0, v) for v in WAVEFORMS),
    *(("brightness_hz", 0, d) for d in (-1, -0.25, 0.25, 1)),
    *((k, 0, sign * step) for k, steps in STEPS.items() for step in steps for sign in (-1, 1)),
)
N_ACTIONS = len(ACTIONS)
FEATURES = 128 + 64 + 40


def edits(patch: Patch, fields: tuple[str, ...]) -> dict[int, Patch]:
    """Generate valid choices without rendering, consulting labels or scoring."""
    options = {}
    for index, (field, slot, delta) in enumerate(ACTIONS):
        if field not in fields:
            continue
        if field == "waveform":
            if delta != patch.waveform:
                options[index] = replace(patch, waveform=delta)
            continue
        low, high = PARAMETER_BOUNDS[field]
        if field == "notes_cents":
            if slot >= len(patch.notes_cents):
                continue
            notes = list(patch.notes_cents)
            notes[slot] += delta
            if low <= notes[slot] <= high and len(set(notes)) == len(notes):
                options[index] = replace(patch, notes_cents=tuple(notes))
            continue
        if field == "decay_ms" and patch.sustain_db == 0:
            continue
        value = getattr(patch, field)
        proposed = round(value * 2**delta) if field == "brightness_hz" else value + delta
        if low <= proposed <= high and proposed != value:
            options[index] = replace(patch, **{field: proposed})
    return options


def features(audio: np.ndarray) -> np.ndarray:
    """Frequency and time marginals plus a log RMS envelope, without pitch labels."""
    spec = log_spectrogram(audio)
    rms = np.sqrt(np.mean(audio.astype(np.float64).reshape(40, -1) ** 2, axis=1))
    envelope = np.log10(np.maximum(rms, 1e-7)) / 7 + 1
    return np.concatenate((spec.mean(axis=1), spec.mean(axis=0), envelope)).astype(np.float32)


def state(patch, fields, previous_action, evaluations_left, decisions_left):
    last = np.zeros(N_ACTIONS, dtype=np.float32)
    if previous_action is not None:
        last[previous_action] = 1
    budgets = np.array([evaluations_left / 32, decisions_left / 64], dtype=np.float32)
    return np.concatenate((conditioning(patch, fields), last, budgets))


def inputs(target, candidate, public_state):
    return np.concatenate((target, candidate, target - candidate, public_state), axis=-1)

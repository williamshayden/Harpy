"""Magnitude-based matching for shared, unlabelled note timing and phase."""

import math
from dataclasses import replace

import numpy as np

from harpy.tasks.sound_match.matcher_features import _fit_envelope, _legal, _notes
from harpy.tasks.sound_match.models import Observation
from harpy.tasks.sound_match.patch import Patch


def align(obs: Observation) -> Observation | None:
    """Infer timing from measured support, including the current clip's release."""
    current = np.flatnonzero(obs.candidate_audio)
    target = np.flatnonzero(obs.target_audio)
    if not current.size or not target.size:
        return None
    # Both clips share a gate, and the public patch describes *this* release.
    # Round away the attack's zero first sample on the millisecond grid.
    scale = obs.sample_rate_hz // 1000
    start = round(int(target[0]) / scale) * scale
    stop = round((int(current[-1]) + 1) / scale) * scale - obs.patch.release_ms * scale
    if stop - start < 760 * scale or stop > len(obs.target_audio):
        return None
    return replace(
        obs,
        target_audio=obs.target_audio[start:],
        candidate_audio=obs.candidate_audio[start:],
        note_off_frame=stop - start,
        frame_count=len(obs.target_audio) - start,
    )


def _sine_pole(samples: np.ndarray, omega: float) -> float | None:
    """Recover a single sinusoid's filter transient, regardless of its phase.

    Divide out the common linear attack slope up to a constant. A second
    difference at the measured pitch annihilates any sustained sinusoid.
    The two-stage low-pass transient obeys r[n+2]-2*a*r[n+1]+a²*r[n]=0.
    Fit the pole by minimizing this recurrence's squared residual.
    """
    x = samples[1:193].astype(np.float64) / np.arange(1, 193)
    r = x[2:] - 2 * math.cos(omega) * x[1:-1] + x[:-2]
    u, v, w = r[2:], -2 * r[1:-1], r[:-2]
    return _fit_pole(u, v, w)


def _fit_pole(u, v, w):
    """Minimize the squared norm of u + p*v + p²*w over physical poles."""
    roots = np.roots([2 * (w @ w), 3 * (v @ w), v @ v + 2 * (u @ w), u @ v])
    poles = [float(z.real) for z in roots if np.isreal(z) and 0 < z.real < 1]
    return min(poles, key=lambda a: np.linalg.norm(u + a * (v + a * w)), default=None)


def _timbre(obs: Observation, notes: tuple[int, ...]) -> tuple[str, int]:
    """Measure isolated partials and invert their relative low-pass attenuation."""
    held = obs.target_audio[: obs.note_off_frame]
    hz = 440 * 2 ** ((np.asarray(notes) - 6900) / 1200)
    # Skip collisions such as the near-coincident third and second harmonics
    # of a perfect fifth. Use only Fourier magnitudes, never absolute phases.
    partials = np.array([2, 3, 5, 7, 9, 11, 13])
    for other in hz[1:]:
        gap = partials * hz[0] / other
        partials = partials[np.abs(gap - np.rint(gap)) * other > 12]
    freq = np.r_[hz, hz[0] * partials]
    omega = math.tau * freq / obs.sample_rate_hz
    windowed = held * np.hanning(len(held))
    amplitude = np.abs(np.exp(-1j * np.outer(omega, np.arange(len(held)))) @ windowed)
    if amplitude[0] < 1e-12:
        return obs.patch.waveform, obs.patch.brightness_hz
    relative = amplitude / amplitude[0]
    harmonics = relative[len(hz) :]
    if np.any(harmonics[partials == 2] > 0.05):
        families = ("saw",)
    elif np.any(harmonics[partials % 2 == 1] > 0.001):
        families = ("triangle", "square")
    else:
        families = ("sine",)
    if families == ("sine",) and len(hz) == 1:
        pole = _sine_pole(held, omega[0])
        cutoff = (
            -math.log(pole) * obs.sample_rate_hz / math.tau if pole else obs.patch.brightness_hz
        )
        return "sine", _legal(obs, "brightness_hz", cutoff)

    # For two identical low-pass stages, the amplitude transfer is
    # 1/(1+b*(1-cos(w))), b=2*a/(1-a)^2. Eliminate the unknown common level
    # using the lowest fundamental, then solve once per possible harmonic law.
    d = 1 - np.cos(omega)
    fits = []
    for family in families:
        law = np.ones_like(relative)
        if family == "sine":
            law[len(hz) :] = 0
        else:
            law[len(hz) :] = partials.astype(float) ** (-2 if family == "triangle" else -1)
            if family != "saw":
                law[len(hz) :][partials % 2 == 0] = 0
        use = (law > 0) & (d > d[0])
        if not use.any():
            return family, obs.patch.brightness_hz
        ratios = relative[use] / law[use]
        denominator = ratios * d[use] - d[0]
        values = (1 - ratios) / np.maximum(1e-14, denominator)
        b = max(1e-8, float(np.median(values)))
        pole = b / (1 + b + math.sqrt(1 + 2 * b))
        cutoff = _legal(obs, "brightness_hz", -math.log(pole) * obs.sample_rate_hz / math.tau)
        residual = np.log(np.maximum(ratios, 1e-12)) - np.log((1 + b * d[0]) / (1 + b * d[use]))
        fits.append((float(residual @ residual), family, cutoff))
    _, wave, cutoff = min(fits)
    return wave, cutoff


def estimate(obs: Observation) -> Patch:
    """Use only the measured audio pair and available public controls."""
    aligned = align(obs)
    if aligned is None:
        return obs.patch
    editable = set(obs.editable_fields)
    notes = _notes(aligned) if "notes_cents" in editable else obs.patch.notes_cents
    proposed = {"notes_cents": notes}
    if editable & {"waveform", "brightness_hz"}:
        wave, cutoff = _timbre(aligned, notes)
        proposed.update(waveform=wave, brightness_hz=cutoff)
    if editable & {"attack_ms", "decay_ms", "release_ms", "sustain_db"}:
        proposed.update(_fit_envelope(aligned))
    return replace(obs.patch, **{k: v for k, v in proposed.items() if k in editable})


def paired_cutoff(obs: Observation) -> Patch:
    """Estimate the unknown filter pole from a paid same-performance audition.

    During the first 5 ms both attacks are linear. Remove their time slope,
    leaving an unknown scale per channel. When pitches and waveforms match,
    the second differences of the two clips with their respective poles are
    proportional, regardless of oscillator phase. Project out the common
    observed excitation. Reject inconsistent carriers instead of forcing a fit.
    """
    if "brightness_hz" not in obs.editable_fields:
        return obs.patch
    aligned = align(obs)
    if aligned is None:
        return obs.patch
    end = obs.sample_rate_hz // 200
    time = np.arange(1, end, dtype=np.float64)
    x = aligned.target_audio[1:end] / time
    y = aligned.candidate_audio[1:end] / time
    pole = math.exp(-math.tau * obs.patch.brightness_hz / obs.sample_rate_hz)
    shared = y[2:] - 2 * pole * y[1:-1] + pole**2 * y[:-2]
    length = np.linalg.norm(shared)
    if length < 1e-12:
        return obs.patch
    shared /= length
    terms = np.array([x[2:], -2 * x[1:-1], x[:-2]])
    u, v, w = terms - np.outer(terms @ shared, shared)
    candidate = _fit_pole(u, v, w)
    if candidate is None:
        return obs.patch
    residual = np.linalg.norm(u + candidate * (v + candidate * w))
    if residual > 1e-5 * np.linalg.norm(x):
        return obs.patch
    cutoff = -math.log(candidate) * obs.sample_rate_hz / math.tau
    return replace(obs.patch, brightness_hz=_legal(obs, "brightness_hz", cutoff))

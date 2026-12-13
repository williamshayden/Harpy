"""Audio-only measurements for the zero-phase, sustained sound-match-v1 synth.

No synthesis takes place here. The timing and oscillator/filter conventions are
specific to the task. In particular the absolute phase estimator is unsuitable
for arbitrary recordings.
"""

import math
from dataclasses import replace

import numpy as np

from harpy.tasks.sound_match.models import Observation
from harpy.tasks.sound_match.patch import Patch


def _legal(obs: Observation, field: str, value: float) -> int:
    low, high = obs.allowed_values["bounds"][field]
    return max(low, min(high, round(value)))


def _notes(obs: Observation) -> tuple[int, ...]:
    """Find the loudest distinct in-range local maxima to one cent."""
    held = obs.target_audio[: obs.note_off_frame]
    size = 8 * len(held)
    magnitude = np.abs(np.fft.rfft(held * np.hanning(len(held)), n=size))
    lo, hi = obs.allowed_values["bounds"]["notes_cents"]
    peaks = (
        np.flatnonzero((magnitude[1:-1] > magnitude[:-2]) & (magnitude[1:-1] >= magnitude[2:])) + 1
    )
    notes = set()
    for index in peaks[np.argsort(-magnitude[peaks], kind="stable")]:
        left, center, right = magnitude[index - 1 : index + 2]
        offset = (right - left) / (2 * (2 * center - left - right))
        hz = (index + offset) * obs.sample_rate_hz / size
        cents = round(6900 + 1200 * math.log2(hz / 440))
        if lo <= cents <= hi:
            notes.add(cents)
        if len(notes) == len(obs.patch.notes_cents):
            return tuple(sorted(notes))
    return obs.patch.notes_cents


def _timbre(obs: Observation, notes: tuple[int, ...]) -> tuple[str, int]:
    """Estimate both cutoff and waveform from complex sustain harmonics."""
    # All attacks and decays finish by 750 ms. A four-term Blackman-Harris
    # window reduces leakage between different voices in that last quarter.
    stop = obs.note_off_frame
    start = 3 * stop // 4
    time = np.arange(start, stop)
    phase = np.linspace(0, math.tau, len(time))
    window = (
        0.35875
        - 0.48829 * np.cos(phase)
        + 0.14128 * np.cos(2 * phase)
        - 0.01168 * np.cos(3 * phase)
    )
    hz = 440 * 2 ** ((np.asarray(notes) - 6900) / 1200)
    omega = math.tau * np.r_[hz, hz[0] * 2, hz[0] * 3] / obs.sample_rate_hz
    # Narrow-band Fourier coefficients, rotated from cosine to sine convention.
    measured = 1j * (np.exp(-1j * np.outer(omega, time)) @ (obs.target_audio[start:stop] * window))
    fundamentals = measured[:-2]
    # For two identical one-pole stages, each phase lag p satisfies
    # tan(p) = a sin(w)/(1-a cos(w)). Recover the pole then its cutoff.
    lag = -np.angle(fundamentals) / 2
    valid = (lag > 0) & (lag < math.pi / 2 - omega[:-2] / 2)
    if not valid.any():
        return obs.patch.waveform, obs.patch.brightness_hz
    pole = float(np.median(np.sin(lag[valid]) / np.sin(omega[:-2][valid] + lag[valid])))
    cutoff = _legal(obs, "brightness_hz", -math.log(pole) * obs.sample_rate_hz / math.tau)
    # Relative harmonic amplitudes after removing the measured filter response.
    # The second harmonic separates saw from square even near a perfect fifth,
    # where the second harmonic of an upper voice can overlap the third.
    raw = measured * (1 - pole * np.exp(-1j * omega)) ** 2
    if abs(raw[0]) < 1e-12:
        return obs.patch.waveform, cutoff
    second, third = (raw[-2:] / raw[0]).real
    if second < -0.25:
        return "saw", cutoff
    odd = {"sine": 0.0, "triangle": -1 / 9, "square": 1 / 3}
    return min(odd, key=lambda wave: abs(odd[wave] - third)), cutoff


def _fit_envelope(obs: Observation) -> dict[str, int]:
    """Fit a linear attack, decay and sustain to observed 5 ms RMS bins."""
    off = obs.note_off_frame
    per_ms = obs.sample_rate_hz // 1000
    width = 5 * per_ms
    frames = obs.target_audio[: off - off % width].astype(np.float64).reshape(-1, width)
    held = np.sqrt(np.mean(frames**2, axis=1))
    plateau = np.sqrt(np.mean(held[150:] ** 2))
    time = 2.5 + np.arange(150) * 5.0

    def fit(attacks, decays):
        a, d = np.meshgrid(attacks, decays)
        a, d = a.reshape(-1, 1), d.reshape(-1, 1)
        sustain = np.clip((time - a) / d, 0, 1)
        basis = np.minimum(time / a, 1.0) - sustain
        residual = held[:150] - plateau * sustain
        amplitude = np.sum(basis * residual, axis=1) / np.sum(basis**2, axis=1)
        amplitude = np.maximum(amplitude, max(plateau, 1e-12))
        best = np.sum((residual - basis * amplitude[:, None]) ** 2, axis=1).argmin()
        return int(a[best, 0]), int(d[best, 0]), float(amplitude[best])

    attack, decay, _ = fit(np.arange(5, 251, 5), np.arange(20, 501, 10))
    attack, decay, peak = fit(
        np.arange(max(5, attack - 5), min(250, attack + 5) + 1),
        np.arange(max(20, decay - 10), min(500, decay + 10) + 1),
    )
    active = np.flatnonzero(obs.target_audio[off:])
    tail = int(active[-1]) + 1 if len(active) else 0
    return {
        "attack_ms": _legal(obs, "attack_ms", attack),
        "decay_ms": _legal(obs, "decay_ms", decay),
        "sustain_db": _legal(obs, "sustain_db", 20 * math.log10(max(plateau / peak, 1e-12))),
        "release_ms": _legal(obs, "release_ms", tail / per_ms),
    }


def estimate(obs: Observation) -> Patch:
    """Initial analytical proposal, preserving every locked control."""
    editable = set(obs.editable_fields)
    notes = _notes(obs) if "notes_cents" in editable else obs.patch.notes_cents
    changes = {"notes_cents": notes}
    if editable & {"waveform", "brightness_hz"}:
        wave, cutoff = _timbre(obs, notes)
        changes.update(waveform=wave, brightness_hz=cutoff)
    if editable & {"attack_ms", "decay_ms", "release_ms", "sustain_db"}:
        changes.update(_fit_envelope(obs))
    return replace(obs.patch, **{k: v for k, v in changes.items() if k in editable})


def correct_dynamics(obs: Observation, level_error_db: float) -> Patch:
    """Estimate dynamics relative to a charged audition of the same carrier.

    On a matched carrier, multiplying the observed amplitude ratio by the
    candidate's known linear envelope gives the target amplitude. Reject the
    fit if sustained ratios vary. A plain measured gain step remains available
    when the two timbres differ.
    """
    patch = obs.patch
    changes = {"gain_db": _legal(obs, "gain_db", patch.gain_db - level_error_db)}
    stop = obs.note_off_frame
    target = obs.target_audio[:stop].astype(np.float64)
    current = obs.candidate_audio[:stop].astype(np.float64)
    strong = np.abs(current) > max(np.max(np.abs(current)) * 1e-4, 1e-12)
    ratio = np.divide(target, current, out=np.zeros_like(current), where=strong)
    plateau = ratio[3 * stop // 4 :][strong[3 * stop // 4 :]]
    if plateau.size and np.median(plateau) > 0 and np.std(plateau) < 0.001 * np.mean(plateau):
        # Public ADSR units and amplitude, without oscillator samples or filtering.
        time = np.arange(stop) / (obs.sample_rate_hz // 1000)
        a, d = patch.attack_ms, patch.decay_ms
        gain = 10 ** (patch.gain_db / 20)
        sustain = 10 ** (patch.sustain_db / 20)
        amplitude = gain * np.interp(time, [0, a, a + d], [0, 1, sustain])
        observed = ratio * amplitude
        peak = float(np.max(observed))
        if peak > 0:
            gain_db = _legal(obs, "gain_db", 20 * math.log10(peak))
            peak = 10 ** (gain_db / 20)
            held = gain * sustain * np.median(plateau)
            sustain_db = _legal(obs, "sustain_db", 20 * math.log10(held / peak))
            # The first 5 ms always lie in attack. For non-flat decay, its
            # first 20 ms lie entirely in the ramp. Estimate the two slopes.
            early = strong & (time > 1) & (time < 5) & (observed > 0)
            if early.any():
                attack = _legal(obs, "attack_ms", np.median(time[early] * peak / observed[early]))
                changes.update(gain_db=gain_db, sustain_db=sustain_db, attack_ms=attack)
                falling = strong & (time > attack + 2) & (time < attack + 20) & (observed < peak)
                if sustain_db < 0 and falling.any():
                    decay = (time[falling] - attack) * (peak - held) / (peak - observed[falling])
                    changes["decay_ms"] = _legal(obs, "decay_ms", np.median(decay))
    return replace(patch, **{k: v for k, v in changes.items() if k in obs.editable_fields})

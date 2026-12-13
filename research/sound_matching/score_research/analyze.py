"""Decompose the existing 100/700-cent probe, then perturb one factor at a time."""

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np

from harpy._serialization import sha256_file
from harpy.tasks.sound_match.models import EpisodeSpec
from harpy.tasks.sound_match.objective import (
    FFT_SIZES,
    OBJECTIVE_ID,
    SPECTRAL_EPSILON,
    _magnitudes,
    score,
)
from harpy.tasks.sound_match.renderer import SAMPLE_RATE_HZ, render
from research.sound_matching.objective_probe import CASES


def change(a, b):
    """Report b minus a. Negative means the second sound scored better."""
    delta = {k: b[k] - a[k] for k in ("distance", "level_error_db")}
    for k in ("convergence", "log_distance"):
        delta[k] = [y[k] - x[k] for x, y in zip(a["spectral"], b["spectral"], strict=True)]
        delta[f"mean_{k}"] = mean(delta[k])
    if not math.isclose(
        delta["distance"], delta["mean_convergence"] + delta["mean_log_distance"], abs_tol=1e-12
    ):
        raise ValueError("Components do not sum to the change in score")
    return delta


def spectrum_checks(clips, expected):
    """Split log error by band and compute a fixed exploratory transport distance."""
    high_band = []
    for size, delta in zip(FFT_SIZES, expected, strict=True):
        spectra = [_magnitudes(x.astype(np.float64), size) for x in clips]
        t, a, b = (np.log(np.maximum(x, SPECTRAL_EPSILON)) for x in spectra)
        log_delta = np.abs(t - b) - np.abs(t - a)
        if not math.isclose(float(log_delta.mean()), delta, abs_tol=1e-12):
            raise ValueError("Independent log-distance breakdown disagrees")
        frequencies = np.fft.rfftfreq(size, 1 / SAMPLE_RATE_HZ)
        high_band.append(float(log_delta[:, frequencies >= 1000].sum() / log_delta.size))

    # Largest existing FFT. Pool squared magnitudes over time, drop DC and
    # integrate the absolute CDF difference over positive log-frequency bins.
    power = np.array([(x[:, 1:] ** 2).sum(axis=0) for x in spectra])
    cdf = np.cumsum(power / power.sum(axis=1, keepdims=True), axis=1)
    widths = 1200 * np.diff(np.log2(frequencies[1:]))
    costs = np.abs(cdf[1:, :-1] - cdf[0, :-1]) @ widths
    return {
        "mean_log_delta_above_1khz": mean(high_band),
        "energy_transport_100": float(costs[0]),
        "energy_transport_700": float(costs[1]),
    }


def analyze(target, row):
    direction = row["direction"]
    notes = target.notes_cents
    original = render(target)

    def transpose(cents):
        return replace(target, notes_cents=tuple(n + cents * direction for n in notes))

    def match_level(reference, candidate):
        gain = np.linalg.norm(reference.astype(np.float64)) / np.linalg.norm(
            candidate.astype(np.float64)
        )
        return score(reference, (candidate * gain).astype(np.float32))

    a, b = transpose(100), transpose(700)
    ac, bc = render(a), render(b)
    sa, sb = score(original, ac), score(original, bc)
    if sa["distance"] != row["distances"][4] or sb["distance"] != row["distances"][8]:
        raise ValueError("Mismatch with the existing offset probe")
    (shared,) = set(notes) & set(b.notes_cents)
    if set(notes) & set(a.notes_cents):
        raise ValueError("Unexpected overlap at a semitone")

    def perturb(index):
        # Move one note of the fifth-shifted candidate a semitone back toward the target.
        values = list(b.notes_cents)
        values[index] -= 100 * direction
        return score(original, render(replace(b, notes_cents=tuple(values))))["distance"]

    common_index = b.notes_cents.index(shared)
    sine = [render(replace(p, waveform="sine")) for p in (target, a, b)]
    result = {
        "waveform": target.waveform,
        "brightness_hz": target.brightness_hz,
        "direction": direction,
        "shared_note_cents": shared,
        "at_100": sa["distance"],
        "at_700": sb["distance"],
        "fifth_minus_semitone": change(sa, sb),
        "equal_rms_delta": change(match_level(original, ac), match_level(original, bc))["distance"],
        "sine_delta": change(score(sine[0], sine[1]), score(sine[0], sine[2]))["distance"],
        "break_shared_note_minus_100": perturb(common_index) - sa["distance"],
        "move_other_outer_note_minus_100": perturb(2 - common_index) - sa["distance"],
    }
    result.update(
        spectrum_checks((original, ac, bc), result["fifth_minus_semitone"]["log_distance"])
    )
    if row["minus_6db_at_100"] is not None:
        quiet = score(original, render(replace(a, gain_db=a.gain_db - 6)))
        if quiet["distance"] != row["minus_6db_at_100"]["distance"]:
            raise ValueError("Attenuation did not reproduce")
        result["quiet_minus_original_at_100"] = change(sa, quiet)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path)
    path = Path(__file__).parent.parent / "objective_probe.json"
    cases = parser.parse_args().episodes
    probe = json.loads(path.read_bytes())
    if (
        sha256_file(cases) != CASES
        or probe["cases_sha256"] != CASES
        or probe["objective"] != OBJECTIVE_ID
        or probe["offsets_cents"][4:9:4] != [100, 700]
    ):
        raise ValueError("Probe or study identity changed")
    episodes = [EpisodeSpec.from_dict(item) for item in json.loads(cases.read_bytes())["episodes"]]
    rows = {
        e.episode_id: analyze(e.target_patch, probe["cases"][e.episode_id])
        for e in episodes
        if e.voice_count == 3
    }
    report = {
        "objective": OBJECTIVE_ID,
        "fft_sizes": FFT_SIZES,
        "cases_sha256": CASES,
        "probe_sha256": sha256_file(path),
        "rows": rows,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""Generate a separate chord stress panel before running any rankers."""

import json
import math
import random
from pathlib import Path

from harpy._serialization import canonical_json_bytes, sha256_file
from harpy.tasks.sound_match.datasets import structural_patch
from harpy.tasks.sound_match.models import EpisodeSpec
from harpy.tasks.sound_match.patch import WAVEFORMS, Patch
from research.sound_matching.v21_development.cases import GAIN_BANDS, TIME_BANDS, exclusions, hashes

SEED = 2026121206


def draw():
    structures, audio = exclusions()
    ordinary = json.loads(Path(__file__).with_name("episodes.json").read_bytes())
    for row in ordinary["episodes"]:
        e = EpisodeSpec.from_dict(row)
        for p in (e.target_patch, e.initial_patch):
            key, digest = hashes(p)
            structures.add(key)
            audio.add(digest)
    rng = random.Random(SEED)

    def sample(wave, kind, timing, level):
        while True:
            if kind == "close":
                # Two nearly coincident fundamentals, plus a detuned upper partial.
                intervals = (0, rng.randint(7, 58), rng.randint(365, 867))
            elif kind == "octave":
                intervals = (0, rng.randint(267, 781), 1200)
            else:
                intervals = (0, rng.randint(220, 460), rng.randint(520, 805))
            bass = rng.randint(4800, 7200 - max(intervals))
            attack, decay, release = (rng.randint(*band) for band in timing)
            patch = structural_patch(
                Patch(
                    notes_cents=tuple(bass + d for d in intervals),
                    waveform=wave,
                    brightness_hz=round(math.exp(rng.uniform(math.log(200), math.log(12000)))),
                    attack_ms=attack,
                    decay_ms=decay,
                    sustain_db=rng.randint(-24, 0),
                    release_ms=release,
                    gain_db=rng.randint(*level),
                )
            )
            key, digest = hashes(patch)
            if key not in structures and digest not in audio:
                structures.add(key)
                audio.add(digest)
                return patch

    cases = []
    levels = tuple(GAIN_BANDS.values())
    for index, (duration, timing) in enumerate(TIME_BANDS.items()):
        for wave_index, wave in enumerate(WAVEFORMS):
            for slot, kind in enumerate(("close", "octave")):
                level = levels[(index + wave_index + slot) % len(levels)]
                target = sample(wave, kind, timing, level)
                initial = sample(
                    rng.choice(WAVEFORMS), "start", ((5, 250), (20, 500), (20, 750)), (-18, 0)
                )
                cases.append(EpisodeSpec(f"stress-{duration}-{wave}-{kind}", target, initial))
    return cases


if __name__ == "__main__":
    document = {"episodes": [e.to_dict() for e in draw()]}
    path = Path(__file__).with_name("stress.json")
    with path.open("xb") as stream:
        stream.write(canonical_json_bytes(document))
    print(sha256_file(path))

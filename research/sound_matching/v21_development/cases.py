"""Draw development-only cases after excluding all earlier memberships."""

import math
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from harpy._serialization import canonical_json_bytes, sha256_file
from harpy.tasks.sound_match.datasets import (
    HELDOUT_CHORDS,
    SPLIT_COUNTS,
    TRAIN_CHORDS,
    load_manifest,
    structural_hash,
    structural_patch,
)
from harpy.tasks.sound_match.models import EpisodeSpec
from harpy.tasks.sound_match.patch import PARAMETER_BOUNDS, WAVEFORMS, Patch
from harpy.tasks.sound_match.renderer import render
from harpy.tasks.sound_match.results import audio_hash

SEED = 2026121205
PRIOR = {
    "budget": "0630aa5385d9863db768a4e9b2f82f09627a0c57db9d555d46fea387f84b2d4d",
    "confirmation": "96fdb93feb911c8b93b2bcf28245a2547794bac008a37ec7b3393abc50da9105",
    "pitch": "2393d23f13ba291e114bce2cd5016bbfc3ef144848db5fcf7a7cdf1e08e3a231",
    "dynamics": "48f951d978aaa183ff0b7ca8f152a0ac1f9251457cd22729ba7fdf12e775b48e",
}
TIME_BANDS = {
    "short": ((5, 45), (20, 120), (20, 140)),
    "medium": ((46, 139), (121, 299), (141, 449)),
    "long": ((140, 250), (300, 500), (450, 750)),
}
GAIN_BANDS = {"quiet": (-18, -12), "mid": (-11, -6), "loud": (-5, 0)}
TRIADS = tuple((TRAIN_CHORDS | HELDOUT_CHORDS).values())


def hashes(patch):
    return structural_hash(patch), audio_hash(render(patch))


def exclusions():
    import json

    structures, audio = set(), set()
    for split, count in SPLIT_COUNTS.items():
        manifest = load_manifest(split)
        if len(manifest.entries) != count:
            raise ValueError("Incomplete manifest")
        for row in manifest.entries:
            structures.add(row["structural_sha256"])
            audio.add(row["target_audio_sha256"])
    previous = []
    for name, expected in PRIOR.items():
        path = Path("runs/v2-20261212") / name / "episodes.json"
        if sha256_file(path) != expected:
            raise ValueError(f"Changed membership in {name}")
        for row in json.loads(path.read_bytes())["episodes"]:
            episode = EpisodeSpec.from_dict(row)
            previous.extend((episode.initial_patch, episode.target_patch))
    with ProcessPoolExecutor(max_workers=5) as pool:
        for key, digest in pool.map(hashes, previous):
            structures.add(key)
            audio.add(digest)
    return structures, audio


def draw(seed=SEED, extra=()):
    rng = random.Random(seed)
    structures, audio = exclusions()
    if extra:
        with ProcessPoolExecutor(max_workers=5) as pool:
            for key, digest in pool.map(hashes, extra):
                structures.add(key)
                audio.add(digest)

    def sample(wave, voices, timing, gain):
        while True:
            intervals = [0]
            if voices == 3:
                triad, inversion = rng.choice(TRIADS), rng.randrange(3)
                intervals = sorted(x + 1200 * (i < inversion) for i, x in enumerate(triad))
            bass = rng.randint(4800, 7200 - (intervals[-1] - intervals[0]))
            attack, decay, release = (rng.randint(*band) for band in timing)
            target = structural_patch(
                Patch(
                    notes_cents=tuple(bass + d - intervals[0] for d in intervals),
                    waveform=wave,
                    brightness_hz=round(math.exp(rng.uniform(math.log(200), math.log(12000)))),
                    attack_ms=attack,
                    decay_ms=decay,
                    sustain_db=rng.randint(-24, 0),
                    release_ms=release,
                    gain_db=rng.randint(*gain),
                )
            )
            key, digest = hashes(target)
            if key not in structures and digest not in audio:
                structures.add(key)
                audio.add(digest)
                return target

    all_times = [PARAMETER_BOUNDS[k] for k in ("attack_ms", "decay_ms", "release_ms")]
    cases = []
    for duration, times in TIME_BANDS.items():
        for level, gains in GAIN_BANDS.items():
            for wave in WAVEFORMS:
                for voices in (1, 3):
                    name = f"dev-{duration}-{level}-{wave}-{voices}"
                    target = sample(wave, voices, times, gains)
                    initial = sample(rng.choice(WAVEFORMS), voices, all_times, (-18, 0))
                    cases.append(EpisodeSpec(name, target, initial))
    return cases


if __name__ == "__main__":
    document = {"episodes": [e.to_dict() for e in draw()]}
    path = Path(__file__).with_name("episodes.json")
    with path.open("xb") as stream:
        stream.write(canonical_json_bytes(document))
    print(sha256_file(path))

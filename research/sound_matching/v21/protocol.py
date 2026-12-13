"""Generate evaluator-only cases. Never feed membership or grouping into an actor."""

import argparse
import hashlib
import json
import math
import random
from dataclasses import replace
from pathlib import Path

from harpy._serialization import canonical_json_bytes, sha256_file
from harpy.tasks.sound_match.datasets import (
    HELDOUT_CHORDS,
    MASKS,
    SPLIT_COUNTS,
    TRAIN_CHORDS,
    load_manifest,
    structural_hash,
    structural_patch,
)
from harpy.tasks.sound_match.models import EpisodeSpec
from harpy.tasks.sound_match.patch import PATCH_FIELDS, WAVEFORMS, Patch, default_patch
from harpy.tasks.sound_match.performance import render_episode
from harpy.tasks.sound_match.results import audio_hash

SEED = 2026121206
PERFORMANCE_SEED = 2026121213
# Attack, decay, sustain and release vary independently of overall gain.
ENVELOPES = {
    "short": ((5, 45), (20, 120), (-24, -16), (20, 140)),
    "ordinary": ((46, 139), (121, 299), (-15, -6), (141, 449)),
    "long": ((140, 250), (300, 500), (-5, 0), (450, 750)),
}
GAINS = {"soft": (-18, -12), "medium": (-11, -6), "loud": (-5, 0)}
CHORDS = tuple((TRAIN_CHORDS | HELDOUT_CHORDS).values())
HERE = Path(__file__).parent
PREVIOUS = {
    "budget": "0630aa5385d9863db768a4e9b2f82f09627a0c57db9d555d46fea387f84b2d4d",
    "pitch": "2393d23f13ba291e114bce2cd5016bbfc3ef144848db5fcf7a7cdf1e08e3a231",
    "confirmation": "96fdb93feb911c8b93b2bcf28245a2547794bac008a37ec7b3393abc50da9105",
    "dynamics": "48f951d978aaa183ff0b7ca8f152a0ac1f9251457cd22729ba7fdf12e775b48e",
    "development": "c0e244714ab1765eb142ac5094a8cc4287cab1f21cded4d8b148cf541fe35875",
    "stress": "c8e890b9b38db5364ed79a1c5feb371b9980199703d9470e778800247ed75d4e",
    "variable": "eeaefee6b9c3833b7ec19faeaaadb9141cef3aaabd3baebda875eec177b1193f",
}


def draw(previous: Path):
    rng = random.Random(SEED)
    perf_rng = random.Random(PERFORMANCE_SEED)
    performance_seeds = set()
    shapes, samples = set(), set()

    def exclude(patch, seed=None):
        identity, digest = structural_hash(patch), audio_hash(render_episode(patch, seed))
        fresh = identity not in shapes and digest not in samples
        shapes.add(identity)
        samples.add(digest)
        return fresh

    for split, count in SPLIT_COUNTS.items():
        manifest = load_manifest(split)
        if len(manifest.entries) != count:
            raise ValueError(split)
        for row in manifest.entries:
            shapes.add(row["structural_sha256"])
            samples.add(row["target_audio_sha256"])
    for group, expected in PREVIOUS.items():
        filename = {"development": "episodes", "stress": "stress", "variable": "variable"}.get(
            group
        )
        path = (
            HERE.parent / "v21_development" / f"{filename}.json"
            if filename
            else previous / group / "episodes.json"
        )
        if sha256_file(path) != expected:
            raise ValueError(f"Exclusion manifest changed: {group}")
        for row in json.loads(path.read_bytes())["episodes"]:
            ep = EpisodeSpec.from_dict(row)
            performance_seeds.add(ep.performance_seed)
            exclude(ep.target_patch, ep.performance_seed)
            exclude(ep.initial_patch, ep.performance_seed)

    def notes(n, i):
        iv = (0,)
        if n == 3:
            triad = CHORDS[i % len(CHORDS)]
            rotated = sorted(x + 1200 * (j < (i // len(CHORDS)) % 3) for j, x in enumerate(triad))
            iv = tuple(x - rotated[0] for x in rotated)
        root = rng.randint(4800, 7200 - max(iv))
        return tuple(root + x for x in iv)

    def make(w, n, i, e, g):
        attack, decay, sustain, release = (rng.randint(*b) for b in ENVELOPES[e])
        return structural_patch(
            Patch(
                notes(n, i),
                w,
                round(math.exp(rng.uniform(math.log(200), math.log(12000)))),
                attack,
                decay,
                sustain,
                release,
                rng.randint(*GAINS[g]),
            )
        )

    rows = []

    def add(w, n, e, g, kind, start_kind):
        index = len(rows)
        performance_seed = perf_rng.randrange(2**63)
        if performance_seed in performance_seeds:
            raise ValueError("Performance seed collision")
        performance_seeds.add(performance_seed)
        editable = MASKS.get(kind, PATCH_FIELDS)
        for _ in range(200):
            target = make(w, n, index, e, g)
            if not exclude(target, performance_seed):
                continue
            start = default_patch(n)
            if start_kind != "default":
                while True:
                    random_patch = make(
                        rng.choice(WAVEFORMS),
                        n,
                        rng.randrange(15),
                        rng.choice(tuple(ENVELOPES)),
                        rng.choice(tuple(GAINS)),
                    )
                    start = replace(target, **{f: getattr(random_patch, f) for f in editable})
                    if start != target and exclude(start, performance_seed):
                        break
            identity = "e_" + hashlib.sha256(rng.randbytes(16)).hexdigest()[:24]
            spec = EpisodeSpec(identity, target, start, editable, performance_seed=performance_seed)
            rows.append(
                dict(
                    episode=spec.to_dict(),
                    wave=w,
                    voices=n,
                    envelope=e,
                    gain=g,
                    task=kind,
                    start=start_kind,
                )
            )
            return
        raise ValueError("Cannot draw disjoint case")

    for wave in WAVEFORMS:
        for n in (1, 3):
            for env in ENVELOPES:
                for gain in GAINS:
                    for start in ("default", "random"):
                        add(wave, n, env, gain, "all", start)
    for wave in WAVEFORMS:
        for n in (1, 3):
            for mask in MASKS:
                for _ in range(2):
                    add(
                        wave,
                        n,
                        rng.choice(tuple(ENVELOPES)),
                        rng.choice(tuple(GAINS)),
                        mask,
                        "masked",
                    )
    # Balanced blinded review and one representative web example per voice and waveform.
    audition = []
    demo = []
    for j in range(8):
        for i in range(3):
            repeat = rng.randrange(2)
            idx = 18 * j + 6 * i + 2 * ((i + j) % 3) + repeat
            audition.append(rows[idx]["episode"]["episode_id"])
            if i == 1:
                demo.append(rows[idx ^ 1]["episode"]["episode_id"])
    rng.shuffle(audition)
    rng.shuffle(rows)
    return dict(
        seed=SEED,
        performance_seed=PERFORMANCE_SEED,
        exclusions=PREVIOUS,
        rows=rows,
        audition=audition,
        demo=demo,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    data = draw(args.prior)
    with args.output.open("xb") as f:
        f.write(canonical_json_bytes(data))
    print(sha256_file(args.output))


if __name__ == "__main__":
    main()

"""Generate disjoint cases before running the fixed protocols."""

import argparse
import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from harpy._serialization import canonical_json_bytes, sha256_file
from harpy.tasks.sound_match.datasets import (
    SPLIT_COUNTS,
    chord_class,
    load_manifest,
    structural_hash,
    structural_patch,
)
from harpy.tasks.sound_match.inverse import inverse_actor_spec
from harpy.tasks.sound_match.models import EpisodeSpec
from harpy.tasks.sound_match.patch import PARAMETER_BOUNDS, SCALAR_FIELDS, WAVEFORMS, Patch
from harpy.tasks.sound_match.renderer import render
from harpy.tasks.sound_match.results import audio_hash, save_result
from harpy.tasks.sound_match.runner import run
from research.sound_matching.hybrid_probe import actor

SEED = 2026121203
HYBRID = "33f756b12f711625f7655cca2b65a8d892b948a10bd841617ee808f30033dd78"
MODEL = "7726c28080cee83b5752a689726241a09b2ff48f86217f6b0e5839b03dab279c"
BUDGET = "0630aa5385d9863db768a4e9b2f82f09627a0c57db9d555d46fea387f84b2d4d"
PITCH = "2393d23f13ba291e114bce2cd5016bbfc3ef144848db5fcf7a7cdf1e08e3a231"
CHORDS = {"major": (0, 400, 700), "diminished": (0, 300, 600), "augmented": (0, 400, 800)}


def voicing(family, inversion):
    intervals = CHORDS[family]
    raised = sorted(x + 1200 * (i < inversion) for i, x in enumerate(intervals))
    rebased = tuple(n - raised[0] for n in raised)
    if chord_class(rebased) != chord_class(intervals):
        raise ValueError("Chord class changed")
    return rebased


def draw(budget, pitch):
    rng = random.Random(SEED)
    structures, audios = set(), set()
    for split, count in SPLIT_COUNTS.items():
        manifest = load_manifest(split)
        if len(manifest.entries) != count:
            raise ValueError(f"Incomplete manifest for {split}")
        for row in manifest.entries:
            structures.add(row["structural_sha256"])
            audios.add(row["target_audio_sha256"])
    for prior, expected in ((budget, BUDGET), (pitch, PITCH)):
        if sha256_file(prior) != expected:
            raise ValueError("Prior membership changed")
        for row in json.loads(prior.read_bytes())["episodes"]:
            episode = EpisodeSpec.from_dict(row)
            for p in (episode.initial_patch, episode.target_patch):
                structures.add(structural_hash(p))
                audios.add(audio_hash(render(p)))

    def sample(wave, intervals):
        while True:
            bass = rng.randint(4800, 7200 - max(intervals))
            notes = tuple(bass + d for d in intervals)
            params = {
                name: rng.randint(*PARAMETER_BOUNDS[name])
                for name in SCALAR_FIELDS
                if name != "brightness_hz"
            }
            brightness = round(math.exp(rng.uniform(math.log(200), math.log(12000))))
            patch = structural_patch(Patch(notes, wave, brightness, **params))
            structure, audio = structural_hash(patch), audio_hash(render(patch))
            if structure not in structures and audio not in audios:
                structures.add(structure)
                audios.add(audio)
                return patch

    cases = []
    for wave in WAVEFORMS:
        for family in ("single", *CHORDS):
            for slot in range(3):
                single = family == "single"
                target = sample(wave, (0,) if single else voicing(family, slot))
                start = sample(
                    rng.choice(WAVEFORMS),
                    (0,) if single else voicing(rng.choice(tuple(CHORDS)), rng.randrange(3)),
                )
                cases.append(EpisodeSpec(f"{wave}-{family}-{slot}", target, start))
    return cases


def evaluate(job):
    index, case, model, output = job
    actors = (
        inverse_actor_spec(model, refine=True, name="inverse-refine-0"),
        actor.hybrid_spec(model),
    )
    for spec in actors[::-1] if index % 2 else actors:
        result = run(case, spec)
        save_result(result, output / case.episode_id / spec.name)
        print(case.episode_id, spec.name, result.records[0].status, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("budget", "pitch", "seed0", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if (
        sha256_file(args.seed0 / "manifest.json") != MODEL
        or sha256_file(Path(actor.__file__)) != HYBRID
    ):
        raise ValueError("Model or actor changed")
    torch.set_num_threads(1)
    args.output.mkdir()
    cases = draw(args.budget, args.pitch)
    path = args.output / "episodes.json"
    path.write_bytes(canonical_json_bytes({"episodes": [e.to_dict() for e in cases]}))
    plan = {
        "seed": SEED,
        "cases_sha256": sha256_file(path),
        "model_sha256": MODEL,
        "hybrid_sha256": HYBRID,
        "protocol_sha256": sha256_file(Path(__file__).with_name("PROTOCOL.md")),
        "driver_sha256": sha256_file(Path(__file__)),
        "budget_exclusion_sha256": BUDGET,
        "pitch_exclusion_sha256": PITCH,
        "prior_manifest_targets": sum(SPLIT_COUNTS.values()),
        "workers": 8,
        "evaluation_limit": 32,
        "decision_limit": 64,
    }
    (args.output / "plan.json").write_bytes(canonical_json_bytes(plan))
    print(plan, flush=True)
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(evaluate, ((i, e, args.seed0, args.output) for i, e in enumerate(cases))))
    (args.output / "wall.txt").write_text(str(time.monotonic() - started))


if __name__ == "__main__":
    main()

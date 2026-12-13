"""Prepare disjoint memberships first, then run a fixed dynamics comparison."""

import argparse
import json
import math
import random
import time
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
from harpy.tasks.sound_match.objective import _clear_score_cache
from harpy.tasks.sound_match.patch import PARAMETER_BOUNDS, WAVEFORMS, Patch
from harpy.tasks.sound_match.renderer import render
from harpy.tasks.sound_match.results import audio_hash, save_result
from harpy.tasks.sound_match.runner import run
from research.sound_matching.hybrid_probe import actor as hybrid

SEED = 2026121204
HYBRID = "33f756b12f711625f7655cca2b65a8d892b948a10bd841617ee808f30033dd78"
MODEL = "7726c28080cee83b5752a689726241a09b2ff48f86217f6b0e5839b03dab279c"
BUDGET = "0630aa5385d9863db768a4e9b2f82f09627a0c57db9d555d46fea387f84b2d4d"
PITCH = "2393d23f13ba291e114bce2cd5016bbfc3ef144848db5fcf7a7cdf1e08e3a231"
CONFIRMATION = "96fdb93feb911c8b93b2bcf28245a2547794bac008a37ec7b3393abc50da9105"
METHODS = ("baseline", "init", "rank", "both")
CONTROLS = ("attack_ms", "decay_ms", "sustain_db", "release_ms", "gain_db")
RANGES = {
    "short-soft": ((5, 45), (20, 120), (-24, -16), (20, 140), (-18, -12)),
    "long-loud": ((140, 250), (300, 500), (-5, 0), (450, 750), (-5, 0)),
    "ordinary": ((46, 139), (121, 299), (-15, -6), (141, 449), (-11, -6)),
}
HERE = Path(__file__).parent


def hashes(patch):
    return structural_hash(patch), audio_hash(render(patch))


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
    prior = (
        (budget, BUDGET),
        (pitch, PITCH),
        (HERE.parent / "confirmation/episodes.json", CONFIRMATION),
    )
    patches = []
    for path, expected in prior:
        if sha256_file(path) != expected:
            raise ValueError("Exclusion membership changed")
        for row in json.loads(path.read_bytes())["episodes"]:
            episode = EpisodeSpec.from_dict(row)
            patches.extend((episode.target_patch, episode.initial_patch))
    with ProcessPoolExecutor(max_workers=8) as pool:
        for structure, audio in pool.map(hashes, patches):
            structures.add(structure)
            audios.add(audio)

    def sample(wave, kind, ranges):
        while True:
            intervals = [0]
            if kind == "chord":
                triad = rng.choice(tuple((TRAIN_CHORDS | HELDOUT_CHORDS).values()))
                inversion = rng.randrange(3)
                intervals = sorted(x + 1200 * (i < inversion) for i, x in enumerate(triad))
            bass = rng.randint(4800, 7200 - (intervals[-1] - intervals[0]))
            notes = tuple(bass + x - intervals[0] for x in intervals)
            params = {k: rng.randint(*v) for k, v in zip(CONTROLS, ranges, strict=True)}
            brightness = round(math.exp(rng.uniform(math.log(200), math.log(12000))))
            patch = structural_patch(Patch(notes, wave, brightness, **params))
            structure, audio = hashes(patch)
            if structure not in structures and audio not in audios:
                structures.add(structure)
                audios.add(audio)
                return patch

    cases = []
    full = [PARAMETER_BOUNDS[k] for k in CONTROLS]
    for regime, bounds in RANGES.items():
        for wave in WAVEFORMS:
            for kind in ("single", "chord"):
                for repeat in (1, 2):
                    name = f"{regime}-{wave}-{kind}-{repeat}"
                    target = sample(wave, kind, bounds)
                    start = sample(rng.choice(WAVEFORMS), kind, full)
                    cases.append(EpisodeSpec(name, target, start))
    return cases


def protocol():
    return {
        "seed": SEED,
        "driver_sha256": sha256_file(Path(__file__)),
        "protocol_sha256": sha256_file(HERE / "PROTOCOL.md"),
        "exclusions_sha256": {"budget": BUDGET, "pitch": PITCH, "confirmation": CONFIRMATION},
        "manifest_targets": sum(SPLIT_COUNTS.values()),
        "model_sha256": MODEL,
        "hybrid_sha256": HYBRID,
        "evaluations": 32,
        "decisions": 64,
        "methods": list(METHODS),
        "workers": 8,
    }


def prepare(args):
    args.output.mkdir()
    cases = draw(args.budget, args.pitch)
    path = args.output / "episodes.json"
    path.write_bytes(canonical_json_bytes({"episodes": [e.to_dict() for e in cases]}))
    plan = {**protocol(), "cases_sha256": sha256_file(path)}
    (args.output / "membership.json").write_bytes(canonical_json_bytes(plan))
    print(plan, flush=True)


def evaluate(job):
    from research.sound_matching.dynamics_probe.actor import dynamics_spec

    index, case, model, output = job
    shift = index % len(METHODS)
    for method in METHODS[shift:] + METHODS[:shift]:
        if method == "baseline":
            spec = hybrid.hybrid_spec(model)
        else:
            spec = dynamics_spec(
                model, initialize=method in ("init", "both"), rank=method in ("rank", "both")
            )
        _clear_score_cache()
        result = run(case, spec)
        save_result(result, output / case.episode_id / method)
        print(case.episode_id, method, result.records[0].status, flush=True)


def execute(args):
    import torch

    plan = json.loads((args.output / "membership.json").read_bytes())
    path = args.output / "episodes.json"
    if (
        plan != {**protocol(), "cases_sha256": sha256_file(path)}
        or sha256_file(args.seed0 / "manifest.json") != MODEL
        or sha256_file(Path(hybrid.__file__)) != HYBRID
        or sha256_file(HERE / "actor.py") != args.actor_sha
    ):
        raise ValueError("Membership, model or actor changed")
    cases = [EpisodeSpec.from_dict(e) for e in json.loads(path.read_bytes())["episodes"]]
    plan.update(actor_sha256=args.actor_sha)
    with (args.output / "plan.json").open("xb") as stream:
        stream.write(canonical_json_bytes(plan))
    torch.set_num_threads(1)
    started = time.monotonic()
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(evaluate, ((i, e, args.seed0, args.output) for i, e in enumerate(cases))))
    if (
        sha256_file(HERE / "actor.py") != args.actor_sha
        or sha256_file(Path(hybrid.__file__)) != HYBRID
    ):
        raise ValueError("Actor changed during evaluation")
    (args.output / "wall.txt").write_text(str(time.monotonic() - started))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--budget", type=Path, required=True)
    prep.add_argument("--pitch", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.set_defaults(func=prepare)
    execute_cases = commands.add_parser("run")
    execute_cases.add_argument("--seed0", type=Path, required=True)
    execute_cases.add_argument("--actor-sha", required=True)
    execute_cases.add_argument("--output", type=Path, required=True)
    execute_cases.set_defaults(func=execute)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

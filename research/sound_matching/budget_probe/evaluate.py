"""Pre-generate fresh paired reconstruction cases and save each run's evidence."""

import argparse
import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from harpy._serialization import canonical_json_bytes, sha256_file
from harpy.tasks.sound_match.datasets import (
    SPLIT_COUNTS,
    TRAIN_CHORDS,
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

SEED = 2026121202
LIMITS = (32, 128)
REFERENCE = "7726c28080cee83b5752a689726241a09b2ff48f86217f6b0e5839b03dab279c"


def draw():
    rng = random.Random(SEED)
    structures, audios = set(), set()
    for split, count in SPLIT_COUNTS.items():
        manifest = load_manifest(split)
        if len(manifest.entries) != count:
            raise ValueError(f"Incomplete manifest for {split}")
        for row in manifest.entries:
            structures.add(row["structural_sha256"])
            audios.add(row["target_audio_sha256"])

    def patch(wave, intervals):
        while True:
            params = {k: rng.randint(*PARAMETER_BOUNDS[k]) for k in SCALAR_FIELDS}
            params["brightness_hz"] = round(math.exp(rng.uniform(math.log(200), math.log(12000))))
            root = rng.randint(4800, 7200 - max(intervals))
            notes = tuple(root + delta for delta in intervals)
            candidate = structural_patch(Patch(notes_cents=notes, waveform=wave, **params))
            structure, audio = structural_hash(candidate), audio_hash(render(candidate))
            if structure not in structures and audio not in audios:
                structures.add(structure)
                audios.add(audio)
                return candidate

    episodes = []
    for wave in WAVEFORMS:
        for chord in TRAIN_CHORDS.values():
            for kind in ("single", "chord"):
                target = patch(wave, chord if kind == "chord" else (0,))
                start = patch(
                    rng.choice(WAVEFORMS),
                    rng.choice(tuple(TRAIN_CHORDS.values())) if kind == "chord" else (0,),
                )
                episodes.append(EpisodeSpec(f"{kind}-{len(episodes) // 2 + 1:02d}", target, start))
    return episodes


def evaluate(args):
    episode, model, output = args
    actor = inverse_actor_spec(model, refine=True, name="inverse-refine-0")
    for limit in LIMITS:
        case = replace(episode, render_budget=limit, decision_budget=2 * limit)
        result = run(case, actor)
        save_result(result, output / case.episode_id / str(limit))
        print(case.episode_id, limit, result.records[0].status, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed0", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if sha256_file(args.seed0 / "manifest.json") != REFERENCE:
        raise ValueError("Use the frozen seed-0 reference model")
    torch.set_num_threads(1)
    args.output.mkdir()
    episodes = draw()
    cases = args.output / "episodes.json"
    cases.write_bytes(canonical_json_bytes({"episodes": [e.to_dict() for e in episodes]}))
    plan = {
        "scope": "Exploratory full reconstruction, all controls editable, seed-0 inverse-refine",
        "seed": SEED,
        "sampling": (
            "12 single notes and 12 root-position triads. Each waveform has 3 singles and "
            "one major, minor and suspended triad. Independent random starting patches "
            "with the same voice count. Uniform legal integer controls and roots, log-uniform "
            "brightness, canonical inactive decay. Starts and targets disjoint by structural "
            "and rendered audio hashes from each other and all five frozen manifests."
        ),
        "prior_entries": sum(SPLIT_COUNTS.values()),
        "candidate_limits": list(LIMITS),
        "decisions_per_allowed_candidate": 2,
        "cases_sha256": sha256_file(cases),
        "driver_sha256": sha256_file(Path(__file__)),
        "inverse_manifest_sha256": REFERENCE,
        "workers": args.workers,
        "numpy": np.__version__,
        "torch": str(torch.__version__),
    }
    (args.output / "plan.json").write_bytes(canonical_json_bytes(plan))
    print(json.dumps(plan), flush=True)
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(evaluate, ((e, args.seed0, args.output) for e in episodes)))
    elapsed = time.monotonic() - start
    (args.output / "wall_seconds.txt").write_text(str(elapsed))
    print(f"Finished in {elapsed:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()

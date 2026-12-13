"""Run the predeclared one-note diagnostic in a new directory."""

import argparse
import hashlib
import json
import random
import statistics
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import torch

from harpy._serialization import canonical_json_bytes, sha256_file
from harpy.tasks.sound_match.actors import builtin_actor_spec
from harpy.tasks.sound_match.datasets import SPLIT_COUNTS, load_manifest, structural_hash
from harpy.tasks.sound_match.durable import evaluate_bundle, iter_records
from harpy.tasks.sound_match.inverse import inverse_actor_spec
from harpy.tasks.sound_match.models import EpisodeSpec
from harpy.tasks.sound_match.patch import PARAMETER_BOUNDS, SCALAR_FIELDS, WAVEFORMS, Patch
from harpy.tasks.sound_match.renderer import render
from harpy.tasks.sound_match.results import EpisodeRecord, audio_hash
from research.sound_matching.pitch_probe.actor import pitch_probe_spec

SEED = 20261212
PER_WAVE = 12
REFERENCE = "7726c28080cee83b5752a689726241a09b2ff48f86217f6b0e5839b03dab279c"


def draw():
    rng = random.Random(SEED)
    structures, audios = set(), set()
    for split, count in SPLIT_COUNTS.items():
        manifest = load_manifest(split)
        if len(manifest.entries) != count:
            raise ValueError(f"Incomplete manifest for {split}")
        for entry in manifest.entries:
            structures.add(entry["structural_sha256"])
            audios.add(entry["target_audio_sha256"])

    episodes = []
    rejected = 0
    for waveform in WAVEFORMS:
        for _ in range(PER_WAVE):
            while True:
                note = start = rng.randint(*PARAMETER_BOUNDS["notes_cents"])
                while start == note:
                    start = rng.randint(*PARAMETER_BOUNDS["notes_cents"])
                params = {k: rng.randint(*PARAMETER_BOUNDS[k]) for k in SCALAR_FIELDS}
                target = Patch(notes_cents=(note,), waveform=waveform, **params)
                structure, audio = structural_hash(target), audio_hash(render(target))
                if structure not in structures and audio not in audios:
                    break
                rejected += 1
            structures.add(structure)
            audios.add(audio)
            episodes.append(
                EpisodeSpec(
                    f"pitch-{len(episodes) + 1:02d}",
                    target,
                    replace(target, notes_cents=(start,)),
                    editable_fields=("notes_cents",),
                    render_budget=32,
                    decision_budget=64,
                )
            )
    return episodes, rejected


def summarize(bundle, episodes):
    by_actor = defaultdict(list)
    waves = {e.episode_id: e.target_patch.waveform for e in episodes}
    for payload in iter_records(bundle):
        by_actor[payload["key"][1]].append(payload)
    results = {}
    for actor, rows in by_actor.items():
        records = [EpisodeRecord.from_dict(p["record"]) for p in rows if p["record"]]
        submitted = [r for r in records if r.status == "submitted"]
        errors = [r.submitted_candidate.pitch_error_cents[0] for r in submitted]
        exact = [r for r, error in zip(submitted, errors, strict=True) if error == 0]
        results[actor] = {
            "cases": len(rows),
            "submitted": len(submitted),
            "errors": sum(p["status"] == "error" for p in rows),
            "truncated": sum(p["status"] == "truncated" for p in rows),
            "invalid_actions": sum(r.metrics["invalid_actions"] for r in records),
            "exact_pitch": len(exact),
            "exact_by_waveform": {
                w: sum(waves[r.episode_id] == w for r in exact) for w in WAVEFORMS
            },
            "mean_absolute_cents": statistics.mean(errors) if errors else None,
            "median_absolute_cents": statistics.median(errors) if errors else None,
            "max_absolute_cents": max(errors, default=None),
            "mean_spectral_distance": (
                statistics.mean(r.submitted_candidate.distance for r in submitted)
                if submitted
                else None
            ),
            "mean_evaluations": sum(r.metrics["evaluations"] for r in records) / len(rows),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed0", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if sha256_file(args.seed0 / "manifest.json") != REFERENCE:
        raise ValueError("Use the frozen v2 reference model, seed 0")
    episodes, rejected = draw()
    membership = canonical_json_bytes({"episodes": [e.to_dict() for e in episodes]})
    plan = {
        "scope": "development diagnostic, one-note pitch edits only",
        "seed": SEED,
        "cases_per_waveform": PER_WAVE,
        "evaluations_allowed": 32,
        "decisions_allowed": 64,
        "prior_targets_checked": sum(SPLIT_COUNTS.values()),
        "structural_or_audio_duplicates_rejected": rejected,
        "episodes_sha256": hashlib.sha256(membership).hexdigest(),
        "inverse_manifest_sha256": REFERENCE,
        "actor_sha256": sha256_file(Path(__file__).with_name("actor.py")),
        "driver_sha256": sha256_file(Path(__file__)),
    }
    args.output.mkdir()
    (args.output / "episodes.json").write_bytes(membership)
    (args.output / "plan.json").write_bytes(canonical_json_bytes(plan))
    print(plan, flush=True)
    actors = (
        pitch_probe_spec(),
        builtin_actor_spec("pattern-search"),
        inverse_actor_spec(args.seed0, refine=True, name="inverse-refine-0"),
    )
    bundle = args.output / "bundle"
    evaluate_bundle(
        episodes,
        actors,
        bundle,
        configuration=plan,
        progress=lambda event: print(event, flush=True) if event["completed"] % 12 == 0 else None,
    )
    report = {
        "plan": plan,
        "manifest_sha256": sha256_file(bundle / "manifest.json"),
        "completion_sha256": sha256_file(bundle / "complete.json"),
        "results": summarize(bundle, episodes),
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "results.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

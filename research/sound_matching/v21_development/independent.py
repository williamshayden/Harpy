"""Stress the frozen variable actors by breaking shared oscillator phase only.

Each case keeps its exact development target and gate. The evaluator injects
the second performance through the ordinary decision loop's candidate cache.
The reference render is evaluator-only and never given to either controller.
"""

import argparse
import json
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import torch

from harpy._serialization import canonical_json_bytes, sha256_file
from harpy.tasks.sound_match import matcher_features, matcher_variable, matchers, runner
from harpy.tasks.sound_match.models import EpisodeSpec
from harpy.tasks.sound_match.objective import _clear_score_cache, score
from harpy.tasks.sound_match.performance import performance_for, render_performance
from harpy.tasks.sound_match.results import _wav_bytes, audio_hash
from research.sound_matching.v21_development.evaluate import MODEL
from research.sound_matching.v21_development.variable import PANEL

SEED = 2026121219
FROZEN = {
    "matchers": "c4608d443b52dd721111b238264a12baac4dfd85cc1ffd32c143a7890e2e77ec",
    "matcher_features": "976e40ca89200442aadd7ac1efbb04fdc0ad63b0029fff2ec61fe46f52a7db31",
    "matcher_variable": "41692d8bf093378f481a8727d3a8e3c6fb2fa7b07dc7f080272936867638920b",
}


class CandidateRenders:
    """Render every charged candidate with one fixed independent phase draw."""

    def __init__(self, performance):
        self.performance = performance
        self.renders = self.hits = 0
        self.last = None

    def get(self, patch, seed):
        self.last = render_performance(patch, self.performance)
        self.renders += 1
        return self.last


@cache
def actors(path):
    return {
        "dsp": matchers.dsp_actor_spec(variable=True),
        "hybrid": matchers.hybrid_actor_spec(path, variable=True),
    }


def shape(audio):
    bins = np.sqrt(np.mean(audio.astype(np.float64).reshape(-1, 480) ** 2, axis=1))
    return bins / np.linalg.norm(bins)


def metrics(target, reference, audio, case, patch):
    scores = score(target, audio)
    return {
        "distance": scores["distance"],
        "absolute_level_db": abs(scores["level_error_db"]),
        "envelope_rmse": scores["envelope_rmse"],
        "shape_error": float(np.linalg.norm(shape(target) - shape(audio))),
        "pitch_mae_cents": statistics.mean(
            abs(x - y)
            for x, y in zip(case.target_patch.notes_cents, patch.notes_cents, strict=True)
        ),
        "exact_patch": patch == case.target_patch,
        "same_phase_distance_to_reference": score(reference, audio)["distance"],
        "audio_sha256": audio_hash(audio),
    }


def evaluate(job):
    index, case, second_seed, model, output = job
    original = performance_for(case.performance_seed)
    independent = replace(original, phases=performance_for(second_seed).phases)
    if independent.phases == original.phases:
        raise ValueError("Identical phase draw")
    target = render_performance(case.target_patch, original)
    reference = render_performance(case.target_patch, independent)
    path = output / case.episode_id
    path.mkdir()
    (path / "target.wav").write_bytes(_wav_bytes(target))
    (path / "reference.wav").write_bytes(_wav_bytes(reference))
    row = {
        "case": case.episode_id,
        "voices": case.voice_count,
        "second_phase_seed": second_seed,
        "target_sha256": audio_hash(target),
        "reference": metrics(target, reference, reference, case, case.target_patch),
    }
    methods = actors(model)
    for key in reversed(methods) if index % 2 else methods:
        measured = CandidateRenders(independent)
        _clear_score_cache()
        record = runner._episode(case, methods[key], target, measured)
        if (
            record.status != "submitted"
            or record.metrics["invalid_actions"]
            or record.metrics["model_calls"] != int(key == "hybrid")
            or record.metrics["evaluations"] != measured.renders
            or record.submitted_candidate.audio_sha256 != audio_hash(measured.last)
        ):
            raise ValueError(f"Failed trajectory {case.episode_id} / {key}: {record.reason}")
        report = metrics(target, reference, measured.last, case, record.submitted_candidate.patch)
        if report["distance"] != record.submitted_candidate.distance:
            raise ValueError("Objective mismatch")
        report.update(
            evaluations=measured.renders,
            model_calls=record.metrics["model_calls"],
            elapsed_seconds=record.elapsed_seconds,
        )
        (path / (key + ".json")).write_bytes(canonical_json_bytes(record.to_dict()))
        (path / (key + ".wav")).write_bytes(_wav_bytes(measured.last))
        row[key] = report
    (path / "row.json").write_bytes(canonical_json_bytes(row))
    return row


def summarize(rows):
    summary = {}
    for key in ("reference", "dsp", "hybrid"):
        data = [row[key] for row in rows]
        fields = [f for f, v in data[0].items() if type(v) in (int, float)]
        summary[key] = {
            "cases": len(rows),
            "means": {f: statistics.mean(item[f] for item in data) for f in fields},
            "medians": {f: statistics.median(item[f] for item in data) for f in fields},
            "exact_pitch_sets": sum(d["pitch_mae_cents"] == 0 for d in data),
            "exact_patches": sum(d["exact_patch"] for d in data),
            "exact_target_audio": sum(r[key]["audio_sha256"] == r["target_sha256"] for r in rows),
            "below_reference_distance": sum(
                r[key]["distance"] < r["reference"]["distance"] for r in rows
            ),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed0", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    here = Path(__file__).parent
    path = here / "variable.json"
    if sha256_file(path) != PANEL or sha256_file(args.seed0 / "manifest.json") != MODEL:
        raise ValueError("Changed development cases or model")
    for module in (matchers, matcher_features, matcher_variable):
        if sha256_file(Path(module.__file__)) != FROZEN[Path(module.__file__).stem]:
            raise ValueError("Frozen solver changed")
    rows = json.loads(path.read_bytes())["episodes"]
    cases = [EpisodeSpec.from_dict(x) for x in rows]
    rng = random.Random(SEED)
    draws = [rng.randrange(2**63) for _ in cases]
    args.output.mkdir()
    plan = {
        "scope": "Reused variable panel, common gate and repeatable new candidate phases",
        "panel_sha256": PANEL,
        "seed": SEED,
        "actor_files": FROZEN,
        "model_sha256": MODEL,
        "package_source_sha256": runner._source_identity()["sha256"],
        "driver_sha256": sha256_file(Path(__file__)),
        "workers": 5,
        "candidate_cache": "off",
        "evaluation_limit": 32,
        "decision_limit": 64,
        "reference": "true target controls under independent candidate phases, not a lower bound",
    }
    (args.output / "plan.json").write_bytes(canonical_json_bytes(plan))
    torch.set_num_threads(1)
    start = time.monotonic()
    pairs = []
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs = ((i, e, draws[i], args.seed0, args.output) for i, e in enumerate(cases))
        for row in pool.map(evaluate, jobs):
            pairs.append(row)
            if len(pairs) % 8 == 0:
                print(len(pairs), round(time.monotonic() - start, 2), flush=True)
    shared = json.loads((here / "variable-results.json").read_bytes())["pairs"]
    if [r["target_sha256"] for r in pairs] != [r["target_audio_sha256"] for r in shared]:
        raise ValueError("Shared and independent targets differ")
    result = {
        "plan": plan,
        "wall_seconds_including_export": time.monotonic() - start,
        "all": summarize(pairs),
        "single": summarize([r for r in pairs if r["voices"] == 1]),
        "chord": summarize([r for r in pairs if r["voices"] == 3]),
        "pairs": pairs,
    }
    (args.output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

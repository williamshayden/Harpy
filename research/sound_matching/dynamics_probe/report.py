"""Verify the four submitted candidates per case and compare dynamics with baseline."""

import argparse
import json
import math
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from harpy._serialization import sha256_file
from harpy.tasks.sound_match.models import EpisodeSpec
from harpy.tasks.sound_match.results import load_result, verify_replay
from research.sound_matching.dynamics_probe.evaluate import (
    HERE,
    HYBRID,
    METHODS,
    MODEL,
    RANGES,
    hybrid,
    protocol,
)

CASES = "48f951d978aaa183ff0b7ca8f152a0ac1f9251457cd22729ba7fdf12e775b48e"
ACTOR = "eca21dc49d788434e0746fcdcc7b83450a14744909b3a4eefc7246789f16e617"
ERRORS = (
    "absolute_level_db",
    "shape_error",
    "envelope_rmse",
    "attack_error_ms",
    "release_error_ms",
    "spectral_distance",
    "absolute_cents",
)
COSTS = ("evaluations", "decisions", "model_calls", "dsp_renders", "seconds")


def envelope(path):
    # load_result has checked the canonical IEEE float WAV and its sample hash.
    samples = np.fromfile(path, dtype="<f4", offset=56).astype(np.float64)
    return np.sqrt(np.mean(samples.reshape(200, 480) ** 2, axis=1))


def measure(result, method, directory, case):
    (row,) = result.records
    (spec,) = result.actors
    name = "fft-inverse-refine-0" if method == "baseline" else "dynamics-" + method
    if (
        result.episodes != (case,)
        or row.actor_name != name
        or row.status != "submitted"
        or row.metrics["invalid_actions"]
        or row.metrics["model_calls"] != 1
        or spec["metadata"]["manifest_sha256"] != MODEL
        or spec["metadata"].get("envelope_and_gain", False) != (method in ("init", "both"))
        or spec["metadata"].get("rank_with_dynamics", False) != (method in ("rank", "both"))
    ):
        raise ValueError(f"Incomplete or invalid run for {case.episode_id} / {method}")
    c = row.submitted_candidate
    target = envelope(directory / "audio/target-0000.wav")
    match = envelope(directory / "audio/submitted-0000.wav")
    rmse = float(np.sqrt(np.mean((target - match) ** 2)))
    if not math.isclose(rmse, c.objective["envelope_rmse"], abs_tol=1e-12):
        raise ValueError("Envelope disagrees with saved WAVs")
    delta = target / np.linalg.norm(target) - match / np.linalg.norm(match)
    return {
        "absolute_level_db": abs(c.objective["level_error_db"]),
        "shape_error": float(np.linalg.norm(delta)),
        "envelope_rmse": rmse,
        "attack_error_ms": abs(c.patch.attack_ms - case.target_patch.attack_ms),
        "release_error_ms": abs(c.patch.release_ms - case.target_patch.release_ms),
        "spectral_distance": c.distance,
        "absolute_cents": statistics.mean(c.pitch_error_cents),
        "submitted_cents": list(c.patch.notes_cents),
        "evaluations": row.metrics["evaluations"],
        "decisions": row.metrics["decisions"],
        "model_calls": row.metrics["model_calls"],
        "dsp_renders": row.dsp_renders,
        "seconds": row.elapsed_seconds,
        "audio_sha256": c.audio_sha256,
    }


def compare(job):
    output, case, replay, deadline = job
    path = output / case.episode_id
    while time.monotonic() < deadline:
        if all((path / method / "complete.json").is_file() for method in METHODS):
            break
        time.sleep(1)
    results = {m: load_result(path / m) for m in METHODS}
    baseline = results["baseline"]
    original = baseline.records[0]
    files = baseline.actors[0]["artifact_files"]
    if files[-1]["sha256"] != HYBRID:
        raise ValueError("Unexpected hybrid")
    values = {}
    for method, result in results.items():
        row = result.records[0]
        artifacts = result.actors[0]["artifact_files"]
        if (
            result.source != baseline.source
            or result.runtime != baseline.runtime
            or row.target_audio_sha256 != original.target_audio_sha256
            or row.initial != original.initial
            or (
                method != "baseline"
                and (artifacts[:-1] != files or artifacts[-1]["sha256"] != ACTOR)
            )
        ):
            raise ValueError(f"Unmatched run for {case.episode_id} / {method}")
        values[method] = measure(result, method, path / method, case)
        if replay:
            verify_replay(result)
    for left, right in (("baseline", "rank"), ("init", "both")):
        if (
            results[left].records[0].candidates[1].patch
            != results[right].records[0].candidates[1].patch
        ):
            raise ValueError("Ranking changed the first proposal")
    return {
        "case": case.episode_id,
        "target": case.target_patch.to_dict(),
        "initial": case.initial_patch.to_dict(),
        "source_sha256": baseline.source["sha256"],
        "target_audio_sha256": original.target_audio_sha256,
        "initial_audio_sha256": original.initial.audio_sha256,
        **values,
    }


def summarize(rows):
    summary = {"cases": len(rows)}
    for method in METHODS:
        values = {}
        for field in ERRORS + COSTS:
            observations = [r[method][field] for r in rows]
            stats = {
                "mean": statistics.mean(observations),
                "median": statistics.median(observations),
            }
            if field == "absolute_cents":
                stats["exact_pitch_sets"] = observations.count(0)
            if method != "baseline" and field in ERRORS:
                delta = [r[method][field] - r["baseline"][field] for r in rows]
                stats.update(
                    mean_change=statistics.mean(delta),
                    median_change=statistics.median(delta),
                    improved=sum(d < 0 for d in delta),
                    tied=delta.count(0),
                    worse=sum(d > 0 for d in delta),
                    regressions=[r["case"] for r, d in zip(rows, delta, strict=True) if d > 0],
                )
            values[field] = stats
        summary[method] = values
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument(
        "--wait-seconds", type=int, default=0, help="Allow a running study to finish"
    )
    args = parser.parse_args()
    deadline = time.monotonic() + args.wait_seconds
    root = args.output
    plan = json.loads((root / "plan.json").read_bytes())
    if (
        plan != {**protocol(), "cases_sha256": CASES, "actor_sha256": ACTOR}
        or sha256_file(root / "episodes.json") != CASES
        or sha256_file(HERE / "actor.py") != ACTOR
        or sha256_file(Path(hybrid.__file__)) != HYBRID
    ):
        raise ValueError("Protocol, membership or actors changed")
    cases = [
        EpisodeSpec.from_dict(e)
        for e in json.loads((root / "episodes.json").read_bytes())["episodes"]
    ]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(compare, ((root, e, args.replay, deadline) for e in cases)))
    identities = {r[key] for r in rows for key in ("target_audio_sha256", "initial_audio_sha256")}
    if len(identities) != 96 or len({r["source_sha256"] for r in rows}) != 1:
        raise ValueError("Audio collision or package changed")
    report = {
        "plan": plan,
        "wall_seconds_including_exports": float((root / "wall.txt").read_text()),
        "replayed": args.replay,
        "all": summarize(rows),
        "regimes": {
            key: summarize([r for r in rows if r["case"].startswith(key + "-")]) for key in RANGES
        },
        "pairs": rows,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

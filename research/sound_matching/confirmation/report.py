"""Validate all paired outputs without altering the fixed comparison."""

import argparse
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from harpy._serialization import sha256_file
from harpy.tasks.sound_match.models import EpisodeSpec
from harpy.tasks.sound_match.results import load_result, verify_replay
from research.sound_matching.confirmation.evaluate import (
    BUDGET,
    HYBRID,
    MODEL,
    PITCH,
    SEED,
    actor,
    voicing,
)

CASES = "96fdb93feb911c8b93b2bcf28245a2547794bac008a37ec7b3393abc50da9105"
BASE = "inverse-refine-0"
PROBE = "fft-inverse-refine-0"


def measure(result, name, case):
    (row,) = result.records
    if (
        result.episodes != (case,)
        or row.actor_name != name
        or row.status != "submitted"
        or row.metrics["invalid_actions"]
        or row.metrics["model_calls"] != 1
        or result.actors[0]["metadata"]["manifest_sha256"] != MODEL
    ):
        raise ValueError(f"Invalid result for {case.episode_id} / {name}")
    c = row.submitted_candidate
    return {
        "distance": c.distance,
        "absolute_cents": statistics.mean(c.pitch_error_cents),
        "absolute_level_db": abs(c.objective["level_error_db"]),
        "envelope_rmse": c.objective["envelope_rmse"],
        "evaluations": row.metrics["evaluations"],
        "decisions": row.metrics["decisions"],
        "model_calls": row.metrics["model_calls"],
        "dsp_renders": row.dsp_renders,
        "elapsed_seconds": row.elapsed_seconds,
        "audio_sha256": c.audio_sha256,
    }


def pair(job):
    root, case, replay = job
    path = root / case.episode_id
    a, b = (load_result(path / name) for name in (BASE, PROBE))
    first, second = a.records[0], b.records[0]
    baseline = measure(a, BASE, case)
    hybrid = measure(b, PROBE, case)
    candidate = second.candidates[1].patch
    if (
        a.source != b.source
        or a.runtime != b.runtime
        or first.target_audio_sha256 != second.target_audio_sha256
        or first.initial != second.initial
        or a.actors[0]["artifact_files"] != b.actors[0]["artifact_files"][:-1]
        or b.actors[0]["artifact_files"][-1]["sha256"] != HYBRID
        or replace(first.candidates[1].patch, notes_cents=candidate.notes_cents) != candidate
    ):
        raise ValueError(f"Unmatched pair for {case.episode_id}")
    if replay:
        verify_replay(a)
        verify_replay(b)
    return {
        "case": case.episode_id,
        "source_sha256": a.source["sha256"],
        "target_audio_sha256": first.target_audio_sha256,
        "start_audio_sha256": first.initial.audio_sha256,
        "baseline": baseline,
        "hybrid": hybrid,
    }


def summarize(rows):
    report = {"cases": len(rows)}
    for field in rows[0]["baseline"]:
        if field == "audio_sha256":
            continue
        a, b = ([r[actor][field] for r in rows] for actor in ("baseline", "hybrid"))
        delta = [y - x for x, y in zip(a, b, strict=True)]
        report[field] = {
            "baseline_mean": statistics.mean(a),
            "hybrid_mean": statistics.mean(b),
            "baseline_median": statistics.median(a),
            "hybrid_median": statistics.median(b),
            "paired_delta_mean": statistics.mean(delta),
            "paired_delta_median": statistics.median(delta),
        }
        if field in ("distance", "absolute_cents", "absolute_level_db", "envelope_rmse"):
            report[field].update(
                improved=sum(d < 0 for d in delta),
                tied=delta.count(0),
                worse=sum(d > 0 for d in delta),
                regressions=[r["case"] for r, d in zip(rows, delta, strict=True) if d > 0],
            )
        if field == "absolute_cents":
            report[field].update(baseline_exact=a.count(0), hybrid_exact=b.count(0))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    root = args.output
    plan = json.loads((root / "plan.json").read_bytes())
    if (
        plan["cases_sha256"] != CASES
        or sha256_file(root / "episodes.json") != CASES
        or plan["seed"] != SEED
        or plan["model_sha256"] != MODEL
        or plan["hybrid_sha256"] != HYBRID
        or sha256_file(Path(actor.__file__)) != HYBRID
        or plan["budget_exclusion_sha256"] != BUDGET
        or plan["pitch_exclusion_sha256"] != PITCH
        or plan["driver_sha256"] != sha256_file(Path(__file__).with_name("evaluate.py"))
        or plan["protocol_sha256"] != sha256_file(Path(__file__).with_name("PROTOCOL.md"))
    ):
        raise ValueError("Protocol changed")
    episodes = [
        EpisodeSpec.from_dict(row)
        for row in json.loads((root / "episodes.json").read_bytes())["episodes"]
    ]
    for e in episodes:
        wave, family, slot = e.episode_id.split("-")
        notes = e.target_patch.notes_cents
        expected = (0,) if family == "single" else voicing(family, int(slot))
        if wave != e.target_patch.waveform or tuple(n - notes[0] for n in notes) != expected:
            raise ValueError(f"Voicing mismatch for {e.episode_id}")
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(pair, ((root, e, args.replay) for e in episodes)))
    if len({r["source_sha256"] for r in rows}) != 1:
        raise ValueError("Inconsistent runtime source")
    report = {
        "plan": plan,
        "baseline": BASE,
        "hybrid": PROBE,
        "wall_seconds_including_exports": float((root / "wall.txt").read_text()),
        "replayed": args.replay,
        "single": summarize([r for r in rows if "-single-" in r["case"]]),
        "chord": summarize([r for r in rows if "-single-" not in r["case"]]),
        "pairs": rows,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

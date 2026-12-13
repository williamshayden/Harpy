"""Read completed paired evidence and report diagnostics for submitted audio.

From the checkout with the learn extra installed, use a new output directory.
The model directory comes from the published v2 study archive.

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python -m research.sound_matching.budget_probe.evaluate --seed0 PATH/models/seed0 --output RUN
    python -m research.sound_matching.budget_probe.report RUN > summary.json

RUN/pairs.json retains individual measurements. RUN/<case>/<limit>/audio contains
the saved target and submitted WAVs for each budget.
"""

import argparse
import json
import statistics
from dataclasses import replace
from pathlib import Path

from harpy._serialization import sha256_file
from harpy.tasks.sound_match.models import EpisodeSpec
from harpy.tasks.sound_match.results import load_result


def measure(output, episode, limit, model, sources):
    result = load_result(output / episode.episode_id / str(limit))
    sources.add(
        (result.source["sha256"], result.source["package_version"], result.runtime["python"])
    )
    expected = replace(episode, render_budget=limit, decision_budget=2 * limit)
    if result.episodes != (expected,) or result.actors[0]["metadata"]["manifest_sha256"] != model:
        raise ValueError("Case or actor differs from declared comparison")
    (record,) = result.records
    metrics = record.metrics
    if (
        record.status != "submitted"
        or record.actor_name != "inverse-refine-0"
        or metrics["invalid_actions"]
        or metrics["model_calls"] != 1
    ):
        raise ValueError(f"Invalid or incomplete run: {episode.episode_id} / {limit}")
    return {
        "evaluations": metrics["evaluations"],
        "distance": record.submitted_candidate.distance,
        "pitch_cents": statistics.mean(record.submitted_candidate.pitch_error_cents),
        "seconds": record.elapsed_seconds,
    }


def summarize(pairs):
    report = {"pairs": len(pairs)}
    for metric in ("distance", "pitch_cents", "evaluations", "seconds"):
        a, b = ([r[str(limit)][metric] for r in pairs] for limit in (32, 128))
        report[metric] = {
            str(limit): {
                "mean": round(statistics.mean(values), 6),
                "median": round(statistics.median(values), 6),
            }
            for limit, values in ((32, a), (128, b))
        }
        if metric in ("distance", "pitch_cents"):
            report[metric]["improved"] = sum(y < x for x, y in zip(a, b, strict=True))
            report[metric]["tied"] = sum(y == x for x, y in zip(a, b, strict=True))
            report[metric]["worse"] = sum(y > x for x, y in zip(a, b, strict=True))
        if metric == "evaluations":
            report[metric]["actual_32"] = a
            report[metric]["actual_128"] = b
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    plan = json.loads((output / "plan.json").read_text())
    cases = output / "episodes.json"
    if (
        plan["cases_sha256"] != sha256_file(cases)
        or plan["driver_sha256"] != sha256_file(Path(__file__).with_name("evaluate.py"))
        or plan["candidate_limits"] != [32, 128]
    ):
        raise ValueError("Membership, driver, or budgets changed")
    episodes = [EpisodeSpec.from_dict(e) for e in json.loads(cases.read_text())["episodes"]]
    if len(episodes) != 24 or len({e.episode_id for e in episodes}) != 24:
        raise ValueError("Expected 24 distinct cases")
    rows, sources = {}, set()
    for episode in episodes:
        rows[episode.episode_id] = {
            str(limit): measure(output, episode, limit, plan["inverse_manifest_sha256"], sources)
            for limit in plan["candidate_limits"]
        }
    (output / "pairs.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    ((source_hash, source_version, python),) = sources
    report = {
        "plan": plan,
        "source_sha256": source_hash,
        "source_version": source_version,
        "python": python,
        "interpretation": (
            "All 48 runs submitted with one model call and zero invalid decisions. "
            "Compare 128 against 32 using unrounded submitted spectral distance and, "
            "separately, mean absolute pitch error per sorted note in each target. "
            "Lower is better for each. Neither is a listening test. Evaluation lists "
            "follow case number. Seconds per episode exclude setup and file export."
        ),
        "wall_seconds_including_export": round(float((output / "wall_seconds.txt").read_text()), 3),
        "single": summarize([rows[e.episode_id] for e in episodes if e.voice_count == 1]),
        "chord": summarize([rows[e.episode_id] for e in episodes if e.voice_count == 3]),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

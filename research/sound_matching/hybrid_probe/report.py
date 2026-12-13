"""Verify all 24 case pairs, then print the comparison with the ordinary inverse actor."""

import argparse
import json
import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from harpy._serialization import sha256_file
from harpy.tasks.sound_match.results import load_result, verify_replay
from research.sound_matching.hybrid_probe.evaluate import CASES, REFERENCE, episodes


def measure(result, name, case):
    (record,) = result.records
    (spec,) = result.actors
    if (
        result.episodes != (case,)
        or record.actor_name != name
        or record.status != "submitted"
        or spec["metadata"]["manifest_sha256"] != REFERENCE
        or record.metrics["invalid_actions"]
        or record.metrics["model_calls"] != 1
    ):
        raise ValueError(f"Invalid result for {case.episode_id} / {name}")
    candidate = record.submitted_candidate
    return {
        "spectral_distance": candidate.distance,
        "absolute_cents": statistics.mean(candidate.pitch_error_cents),
        "evaluations": record.metrics["evaluations"],
    }


def pair(args):
    budget, hybrid, case, replay = args
    base = load_result(budget / case.episode_id / "32")
    probe = load_result(hybrid / case.episode_id)
    row = {
        "case": case.episode_id,
        "baseline": measure(base, "inverse-refine-0", case),
        "hybrid": measure(probe, "fft-inverse-refine-0", case),
    }
    a, b = base.records[0], probe.records[0]
    if (
        base.source != probe.source
        or base.runtime != probe.runtime
        or a.target_audio_sha256 != b.target_audio_sha256
        or a.initial != b.initial
        or base.actors[0]["artifact_files"] != probe.actors[0]["artifact_files"][:-1]
        or probe.actors[0]["artifact_files"][-1]["sha256"]
        != sha256_file(Path(__file__).with_name("actor.py"))
    ):
        raise ValueError(f"Unmatched pair for {case.episode_id}")
    initial, changed = a.candidates[1].patch, b.candidates[1].patch
    if replace(initial, notes_cents=changed.notes_cents) != changed:
        raise ValueError(f"First proposal changed another control for {case.episode_id}")
    row["post_hoc"] = {
        "hybrid_first_pitch_exact": changed.notes_cents == case.target_patch.notes_cents,
        "start_distance": b.initial.distance,
        "hybrid_first_distance": b.candidates[1].distance,
        "identical_submitted_audio": (
            a.submitted_candidate.audio_sha256 == b.submitted_candidate.audio_sha256
        ),
    }
    if replay:
        verify_replay(base)
        verify_replay(probe)
    return row


def summarize(rows):
    report = {"cases": len(rows)}
    for metric in ("spectral_distance", "absolute_cents", "evaluations"):
        before, after = ([r[name][metric] for r in rows] for name in ("baseline", "hybrid"))
        values = {"baseline_mean": statistics.mean(before), "hybrid_mean": statistics.mean(after)}
        if metric != "evaluations":
            values.update(
                improved=sum(b < a for a, b in zip(before, after, strict=True)),
                tied=sum(b == a for a, b in zip(before, after, strict=True)),
                worse=sum(b > a for a, b in zip(before, after, strict=True)),
            )
        if metric == "absolute_cents":
            values.update(baseline_exact=before.count(0), hybrid_exact=after.count(0))
        report[metric] = values
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=Path, required=True)
    parser.add_argument("--hybrid", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    plan = json.loads((args.hybrid / "plan.json").read_bytes())
    if (
        plan["cases_sha256"] != CASES
        or plan["inverse_manifest_sha256"] != REFERENCE
        or plan["actor_sha256"] != sha256_file(Path(__file__).with_name("actor.py"))
        or plan["driver_sha256"] != sha256_file(Path(__file__).with_name("evaluate.py"))
    ):
        raise ValueError("Hybrid protocol differs from run")
    cases = episodes(args.budget)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(pair, ((args.budget, args.hybrid, c, args.replay) for c in cases)))
    report = {
        "plan": plan,
        "replayed": args.replay,
        "overall": summarize(rows),
        "single": summarize([r for r in rows if r["case"].startswith("single-")]),
        "chord": summarize([r for r in rows if r["case"].startswith("chord-")]),
        "pairs": rows,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

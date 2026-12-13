"""Verify all saved result bundles, compare paired runs, and report the choice."""

import argparse
import json
import statistics
from dataclasses import replace
from pathlib import Path

from harpy._serialization import sha256_file
from harpy.tasks.sound_match import matcher_features, matchers
from harpy.tasks.sound_match.results import load_result, verify_replay
from research.sound_matching.v21_development import evaluate

METHODS = {
    "raw": ("inverse", None),
    "refine": ("inverse-refine", None),
    "dsp": ("dsp", None),
    "spectral": ("hybrid-spectral", "spectral"),
    "transport": ("hybrid-transport", "transport"),
    "dynamics": ("hybrid-dynamics", "dynamics"),
    "chosen": ("hybrid-refine", matchers._DEFAULT_RANK),
}
METRICS = (
    "distance",
    "pitch_mae_cents",
    "level_mae_db",
    "envelope_rmse",
    "attack_mae_ms",
    "release_mae_ms",
    "brightness_mae_hz",
    "evaluations",
    "dsp_renders",
    "model_calls",
    "seconds",
)


def measure(result, method, case):
    (record,) = result.records
    (actor,) = result.actors
    name, rank = METHODS[method]
    if (
        result.episodes != (case,)
        or record.actor_name != name
        or record.status != "submitted"
        or record.metrics["invalid_actions"]
        or record.metrics["model_calls"] != int(method != "dsp")
        or (rank is not None and actor["metadata"]["ranking"] != rank)
        or (method != "dsp" and actor["metadata"]["manifest_sha256"] != evaluate.MODEL)
    ):
        raise ValueError(f"Invalid run {case.episode_id} / {method}")
    submitted = record.submitted_candidate
    target, patch = case.target_patch, submitted.patch
    return {
        "distance": submitted.distance,
        "pitch_mae_cents": statistics.mean(submitted.pitch_error_cents),
        "level_mae_db": abs(submitted.objective["level_error_db"]),
        "envelope_rmse": submitted.objective["envelope_rmse"],
        "attack_mae_ms": abs(patch.attack_ms - target.attack_ms),
        "release_mae_ms": abs(patch.release_ms - target.release_ms),
        "brightness_mae_hz": abs(patch.brightness_hz - target.brightness_hz),
        "waveform": patch.waveform,
        "exact_patch": target == patch,
        "exact_audio": record.target_audio_sha256 == submitted.audio_sha256,
        "submitted_audio_sha256": submitted.audio_sha256,
        "evaluations": record.metrics["evaluations"],
        "dsp_renders": record.dsp_renders,
        "model_calls": record.metrics["model_calls"],
        "seconds": record.elapsed_seconds,
    }


def read_cases(output, ladder, replay):
    rows, sources = [], set()
    labels = [str(n) for n in evaluate.LIMITS] if ladder else evaluate.METHODS
    for case in evaluate.cases(ladder):
        row = {"case": case.episode_id, "target_waveform": case.target_patch.waveform}
        for label in labels:
            result = load_result(output / case.episode_id / label)
            limit = int(label) if ladder else 32
            spec = replace(case, render_budget=limit, decision_budget=2 * limit)
            row[label] = measure(result, "chosen" if ladder else label, spec)
            if replay:
                verify_replay(result)
            record = result.records[0]
            for k, v in (
                ("target_audio_sha256", record.target_audio_sha256),
                ("initial_audio_sha256", record.initial.audio_sha256),
            ):
                if row.setdefault(k, v) != v:
                    raise ValueError(f"Unpaired {case.episode_id}")
            sources.add(result.source["sha256"])
        rows.append(row)
    if len(sources) != 1:
        raise ValueError("Package changed between cases")
    return rows, sources.pop()


def summarize(panel, labels):
    report = {}
    for label in labels:
        data = [r[label] for r in panel]
        distances = [m["distance"] for m in data]
        summary = {
            "cases": len(data),
            "means": {k: statistics.mean(m[k] for m in data) for k in METRICS},
            "median_distance": statistics.median(distances),
            "exact_audio": sum(m["exact_audio"] for m in data),
            "exact_pitch": sum(m["pitch_mae_cents"] == 0 for m in data),
            "exact_patch": sum(m["exact_patch"] for m in data),
            "wrong_waveform": sum(r[label]["waveform"] != r["target_waveform"] for r in panel),
            "square_as_saw": sum(
                r["target_waveform"] == "square" and r[label]["waveform"] == "saw" for r in panel
            ),
        }
        if "raw" in labels:
            for reference in ("raw", "refine", "dsp", "spectral"):
                delta = [r[label]["distance"] - r[reference]["distance"] for r in panel]
                summary[f"vs_{reference}"] = {
                    "improved": sum(d < 0 for d in delta),
                    "tied": delta.count(0),
                    "worse": sum(d > 0 for d in delta),
                    "mean_delta": statistics.mean(delta),
                }
        report[label] = summary
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    plan = json.loads((args.output / "plan.json").read_bytes())
    ladder = plan["mode"] == "ladder"
    if (
        plan["driver_sha256"] != sha256_file(Path(evaluate.__file__))
        or plan["panels"] != evaluate.PANELS
        or plan["model_sha256"] != evaluate.MODEL
        or plan["features_sha256"] != sha256_file(Path(matcher_features.__file__))
        or plan["actor_sha256"] != sha256_file(Path(matchers.__file__))
    ):
        raise ValueError("Inputs changed")
    rows, source = read_cases(args.output, ladder, args.replay)
    report = {
        "plan": plan,
        "package_source_sha256": source,
        "wall_seconds_with_export": float((args.output / "wall.txt").read_text()),
        "replayed": args.replay,
        "pairs": rows,
    }
    labels = [str(n) for n in evaluate.LIMITS] if ladder else evaluate.METHODS
    if len(rows) * len(labels) != plan["runs"]:
        raise ValueError("Incomplete panel")
    for prefix in ("dev", "stress"):
        selected = [r for r in rows if r["case"].startswith(prefix + "-")]
        report[prefix] = summarize(selected, labels)
    if not ladder:
        report["selected"] = min(
            evaluate.RANKINGS, key=lambda rank: report["dev"][rank]["means"]["distance"]
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

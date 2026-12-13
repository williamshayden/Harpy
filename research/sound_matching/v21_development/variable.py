"""Fresh variable-performance development checks using the ordinary evaluator."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import torch

from harpy._serialization import canonical_json_bytes, sha256_file
from harpy.tasks.sound_match import matcher_features, matcher_variable, matchers
from harpy.tasks.sound_match.inverse import inverse_actor_spec
from harpy.tasks.sound_match.models import EpisodeSpec
from harpy.tasks.sound_match.objective import _clear_score_cache
from harpy.tasks.sound_match.performance import PERFORMANCE_ID
from harpy.tasks.sound_match.results import save_result
from harpy.tasks.sound_match.runner import run
from research.sound_matching.v21_development.evaluate import MODEL
from research.sound_matching.v21_development.report import measure

PANEL = "eeaefee6b9c3833b7ec19faeaaadb9141cef3aaabd3baebda875eec177b1193f"
METHODS = ("raw", "dsp", "chosen")


@cache
def methods(root):
    return {
        "raw": inverse_actor_spec(root),
        "dsp": matchers.dsp_actor_spec(variable=True),
        "chosen": matchers.hybrid_actor_spec(root, variable=True),
    }


def evaluate(job):
    i, case, root, output = job
    row = {"case": case.episode_id, "target_waveform": case.target_patch.waveform}
    rotation = i % len(METHODS)
    for key in METHODS[rotation:] + METHODS[:rotation]:
        _clear_score_cache()
        result = run(case, methods(root)[key])
        save_result(result, output / case.episode_id / key)
        row[key] = measure(result, key, case)
        record = result.records[0]
        for name, value in (
            ("source_sha256", result.source["sha256"]),
            ("initial_audio_sha256", record.initial.audio_sha256),
            ("target_audio_sha256", record.target_audio_sha256),
        ):
            if row.setdefault(name, value) != value:
                raise ValueError("Unmatched inputs or package source")
    return row


def summarize(rows, labels):
    from statistics import mean, median

    summary = {}
    for label in labels:
        metrics = [r[label] for r in rows]
        numeric = (
            "distance",
            "pitch_mae_cents",
            "level_mae_db",
            "envelope_rmse",
            "attack_mae_ms",
            "release_mae_ms",
            "brightness_mae_hz",
            "evaluations",
            "model_calls",
            "dsp_renders",
            "seconds",
        )
        summary[label] = {
            "cases": len(rows),
            "means": {k: mean(item[k] for item in metrics) for k in numeric},
            "median_distance": median(m["distance"] for m in metrics),
            "exact_audio": sum(m["exact_audio"] for m in metrics),
            "exact_patch": sum(m["exact_patch"] for m in metrics),
            "exact_pitch": sum(m["pitch_mae_cents"] == 0 for m in metrics),
            "wrong_waveform": sum(r["target_waveform"] != r[label]["waveform"] for r in rows),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed0", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = Path(__file__).with_name("variable.json")
    if sha256_file(path) != PANEL or sha256_file(args.seed0 / "manifest.json") != MODEL:
        raise ValueError("Changed cases or model")
    cases = [EpisodeSpec.from_dict(row) for row in json.loads(path.read_bytes())["episodes"]]
    if len({e.performance_seed for e in cases}) != 72:
        raise ValueError("Expected distinct performances")
    args.output.mkdir()
    plan = {
        "performance": PERFORMANCE_ID,
        "cases_sha256": PANEL,
        "model_sha256": MODEL,
        "actor_sha256": sha256_file(Path(matchers.__file__)),
        "variable_sha256": sha256_file(Path(matcher_variable.__file__)),
        "features_sha256": sha256_file(Path(matcher_features.__file__)),
        "driver_sha256": sha256_file(Path(__file__)),
        "methods": list(METHODS),
        "ranking": matchers._DEFAULT_RANK,
        "workers": 5,
        "evaluations": 32,
        "decisions": 64,
        "scope": "development only, first 16 cases inspected during implementation",
    }
    (args.output / "plan.json").write_bytes(canonical_json_bytes(plan))
    torch.set_num_threads(1)
    start = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs = ((i, e, args.seed0, args.output) for i, e in enumerate(cases))
        for row in pool.map(evaluate, jobs):
            rows.append(row)
            if len(rows) % 8 == 0:
                print(len(rows), round(time.monotonic() - start, 2), flush=True)
    if len({row["source_sha256"] for row in rows}) != 1:
        raise ValueError("Changed package during study")
    report = {
        "plan": plan,
        "wall_seconds_with_export": time.monotonic() - start,
        "pairs": rows,
        "all": summarize(rows, METHODS),
        "single": summarize([r for r in rows if r["case"].endswith("-1")], METHODS),
        "chord": summarize([r for r in rows if r["case"].endswith("-3")], METHODS),
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

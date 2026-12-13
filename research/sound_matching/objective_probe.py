"""Controlled pitch offsets on the December development patches, with no actor."""

import argparse
import json
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from statistics import mean

from harpy._serialization import sha256_file
from harpy.tasks.sound_match.models import EpisodeSpec
from harpy.tasks.sound_match.objective import OBJECTIVE_ID, score
from harpy.tasks.sound_match.patch import PARAMETER_BOUNDS, Patch
from harpy.tasks.sound_match.renderer import render

CASES = "0630aa5385d9863db768a4e9b2f82f09627a0c57db9d555d46fea387f84b2d4d"
OFFSETS = (0, 5, 25, 50, 100, 200, 300, 500, 700)


def sweep(target: Patch) -> dict:
    low, high = PARAMETER_BOUNDS["notes_cents"]
    direction = 1 if high - max(target.notes_cents) >= min(target.notes_cents) - low else -1
    original = render(target)
    distances = []
    attenuation = None
    for cents in OFFSETS:
        shifted = replace(
            target, notes_cents=tuple(n + direction * cents for n in target.notes_cents)
        )
        metrics = score(original, render(shifted))
        distances.append(metrics["distance"])
        if cents == 100 and target.gain_db >= PARAMETER_BOUNDS["gain_db"][0] + 6:
            quieter = score(original, render(replace(shifted, gain_db=target.gain_db - 6)))
            attenuation = {
                "distance": quieter["distance"],
                "before_db": metrics["level_error_db"],
                "after_db": quieter["level_error_db"],
            }
    if distances[0] != 0:
        raise ValueError("Target failed self-check")
    return {
        "direction": direction,
        "distances": distances,
        "minus_6db_at_100": attenuation,
    }


def summarize(rows: list[dict]) -> dict:
    curves = [row["distances"] for row in rows]

    def count(i: int, j: int) -> int:
        return sum(d[OFFSETS.index(j)] < d[OFFSETS.index(i)] for d in curves)

    quieter = [row for row in rows if row["minus_6db_at_100"] is not None]
    return {
        "targets": len(rows),
        "mean_distance": [mean(column) for column in zip(*curves, strict=True)],
        "targets_with_any_inversion": sum(any(y < x for x, y in pairwise(d)) for d in curves),
        "prefers_700_over_100_cents": count(100, 700),
        "prefers_700_over_500_cents": count(500, 700),
        "eligible_for_attenuation": len(quieter),
        "quieter_scores_better_with_larger_absolute_level_error": sum(
            row["minus_6db_at_100"]["distance"] < row["distances"][OFFSETS.index(100)]
            and abs(row["minus_6db_at_100"]["after_db"]) > abs(row["minus_6db_at_100"]["before_db"])
            for row in quieter
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path)
    args = parser.parse_args()
    if sha256_file(args.episodes) != CASES:
        raise ValueError("Expected the unmodified December budget-probe episodes")
    episodes = [
        EpisodeSpec.from_dict(row) for row in json.loads(args.episodes.read_text())["episodes"]
    ]
    cases = {e.episode_id: sweep(e.target_patch) for e in episodes}
    report = {
        "objective": OBJECTIVE_ID,
        "cases_sha256": CASES,
        "offsets_cents": OFFSETS,
        "single": summarize([cases[e.episode_id] for e in episodes if e.voice_count == 1]),
        "chord": summarize([cases[e.episode_id] for e in episodes if e.voice_count == 3]),
        "cases": cases,
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

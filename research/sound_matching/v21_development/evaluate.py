"""Run the development comparison or the predeclared budget ladder."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import cache
from pathlib import Path

import torch

from harpy._serialization import canonical_json_bytes, sha256_file
from harpy.tasks.sound_match import matcher_features, matchers
from harpy.tasks.sound_match.inverse import inverse_actor_spec
from harpy.tasks.sound_match.models import EpisodeSpec
from harpy.tasks.sound_match.objective import _clear_score_cache
from harpy.tasks.sound_match.results import save_result
from harpy.tasks.sound_match.runner import run

HERE = Path(__file__).parent
PANELS = {
    "episodes": "c0e244714ab1765eb142ac5094a8cc4287cab1f21cded4d8b148cf541fe35875",
    "stress": "c8e890b9b38db5364ed79a1c5feb371b9980199703d9470e778800247ed75d4e",
}
MODEL = "7726c28080cee83b5752a689726241a09b2ff48f86217f6b0e5839b03dab279c"
RANKINGS = ("spectral", "transport", "dynamics")
METHODS = ("raw", "refine", "dsp", *RANKINGS)
LIMITS = (4, 8, 16, 32, 64, 128)
# One of each waveform x voice count, plus four off-grid stress chords.
SUBSET = {"episodes": (0, 9, 18, 27, 36, 45, 54, 63), "stress": (0, 11, 20, 7)}


def cases(ladder=False):
    result = []
    for stem, expected in PANELS.items():
        path = HERE / (stem + ".json")
        if sha256_file(path) != expected:
            raise ValueError(f"Changed panel {stem}")
        rows = json.loads(path.read_bytes())["episodes"]
        selection = SUBSET[stem] if ladder else range(len(rows))
        result.extend(EpisodeSpec.from_dict(rows[i]) for i in selection)
    return result


@cache
def actors(model):
    raw = inverse_actor_spec(model)
    return {
        "raw": raw,
        "refine": inverse_actor_spec(model, refine=True),
        "dsp": matchers.dsp_actor_spec(),
        "spectral": matchers._spec("hybrid-spectral", raw, "spectral"),
        "transport": matchers._spec("hybrid-transport", raw, "transport"),
        "dynamics": matchers._spec("hybrid-dynamics", raw, "dynamics"),
        "chosen": matchers.hybrid_actor_spec(model),
    }


def evaluate(job):
    case, method, limit, model, output = job
    actor = actors(model)[method]
    directory = output / case.episode_id / (str(limit) if method == "chosen" else method)
    spec = replace(case, render_budget=limit, decision_budget=limit * 2)
    _clear_score_cache()
    result = run(spec, actor)
    save_result(result, directory)
    record = result.records[0]
    if record.status != "submitted" or record.metrics["invalid_actions"]:
        raise ValueError(f"Unsubmitted or invalid case {directory}: {record.reason}")
    return case.episode_id, method, limit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed0", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ladder", action="store_true")
    args = parser.parse_args()
    if sha256_file(args.seed0 / "manifest.json") != MODEL:
        raise ValueError("Use the unchanged seed-0 reference artifact")
    jobs = []
    for i, case in enumerate(cases(args.ladder)):
        if args.ladder:
            jobs.extend((case, "chosen", k, args.seed0, args.output) for k in LIMITS)
        else:
            start = i % len(METHODS)
            for m in METHODS[start:] + METHODS[:start]:
                jobs.append((case, m, 32, args.seed0, args.output))
    plan = {
        "mode": "ladder" if args.ladder else "development",
        "panels": PANELS,
        "subset": {k: list(v) for k, v in SUBSET.items()} if args.ladder else {},
        "model_sha256": MODEL,
        "actor_sha256": sha256_file(Path(matchers.__file__)),
        "features_sha256": sha256_file(Path(matcher_features.__file__)),
        "driver_sha256": sha256_file(Path(__file__)),
        "runs": len(jobs),
        "workers": 5,
        "methods": ["chosen"] if args.ladder else list(METHODS),
        "budgets": list(LIMITS) if args.ladder else [32],
        "decision_multiplier": 2,
        "choice": "Minimize 72-case dev mean spectral error, spectral wins ties, omit stress.",
        "chosen_rank": matchers._DEFAULT_RANK if args.ladder else None,
    }
    args.output.mkdir()
    (args.output / "plan.json").write_bytes(canonical_json_bytes(plan))
    torch.set_num_threads(1)
    print(plan, flush=True)
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=5) as pool:
        for i, result in enumerate(pool.map(evaluate, jobs), 1):
            if i % 12 == 0:
                print(i, result, round(time.monotonic() - start, 2), flush=True)
    (args.output / "wall.txt").write_text(str(time.monotonic() - start))


if __name__ == "__main__":
    main()

"""Run a fixed exploratory reconstruction comparison on the budget cases."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from harpy._serialization import canonical_json_bytes, sha256_file
from harpy.tasks.sound_match.models import EpisodeSpec
from harpy.tasks.sound_match.results import save_result
from harpy.tasks.sound_match.runner import run
from research.sound_matching.hybrid_probe.actor import hybrid_spec

CASES = "0630aa5385d9863db768a4e9b2f82f09627a0c57db9d555d46fea387f84b2d4d"
REFERENCE = "7726c28080cee83b5752a689726241a09b2ff48f86217f6b0e5839b03dab279c"


def episodes(budget):
    cases = budget / "episodes.json"
    if sha256_file(cases) != CASES:
        raise ValueError("Cases differ from the original budget diagnostic")
    return [EpisodeSpec.from_dict(e) for e in json.loads(cases.read_bytes())["episodes"]]


def evaluate(args):
    episode, model, output = args
    result = run(episode, hybrid_spec(model))
    save_result(result, output / episode.episode_id)
    print(episode.episode_id, result.records[0].status, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=Path, required=True)
    parser.add_argument("--seed0", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sha256_file(args.seed0 / "manifest.json") != REFERENCE:
        raise ValueError("Use the frozen seed-0 reference model")
    cases = episodes(args.budget)
    args.output.mkdir()
    plan = {
        "scope": "Exploratory reuse of the 24 full reconstruction budget cases",
        "baseline": "inverse-refine-0",
        "candidate_limit": 32,
        "decision_limit": 64,
        "cases_sha256": CASES,
        "inverse_manifest_sha256": REFERENCE,
        "actor_sha256": sha256_file(Path(__file__).with_name("actor.py")),
        "driver_sha256": sha256_file(Path(__file__)),
    }
    (args.output / "plan.json").write_bytes(canonical_json_bytes(plan))
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(evaluate, ((e, args.seed0, args.output) for e in cases)))


if __name__ == "__main__":
    main()

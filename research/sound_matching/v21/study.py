"""One frozen v2.1 comparison. Each complete case has a strict M1 inventory."""

import argparse
import json
import multiprocessing
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from harpy._serialization import canonical_json_bytes, sha256_file
from harpy.tasks.sound_match import (
    EpisodeSpec,
    builtin_actor_spec,
    evaluate,
    load_result,
    reference_actor_spec,
    save_result,
    verify_replay,
)
from harpy.tasks.sound_match.models import _plain
from harpy.tasks.sound_match.runner import _actor_identity, _source_identity

MEMBERSHIP = "71ff050ab5a5090b45bd7a83d3ec30b3482b435f0cf461f27ce4bbae125eee0e"
HERE = Path(__file__).parent
ACTORS = ()


def load_cases(path):
    if sha256_file(path) != MEMBERSHIP:
        raise ValueError("Unrecognized confirmation membership")
    return json.loads(path.read_bytes())


def build_actors(models, editors):
    from dataclasses import replace

    import torch

    torch.set_num_threads(1)
    specs = [
        reference_actor_spec("iterative"),
        reference_actor_spec("iterative-open-loop"),
        reference_actor_spec("inverse"),
        builtin_actor_spec("dsp", variable=True),
        reference_actor_spec("hybrid-refine", variable=True),
        reference_actor_spec("inverse-refine"),
        builtin_actor_spec("fixed"),
        builtin_actor_spec("pattern-search"),
    ]
    for seed in range(3):
        specs.append(replace(builtin_actor_spec("random-search", seed), name=f"random-{seed}"))
        if seed:
            for name, root in [
                ("inverse-refine", models),
                ("iterative", editors),
                ("iterative-open-loop", editors),
            ]:
                specs.append(
                    replace(reference_actor_spec(name, root / f"seed{seed}"), name=f"{name}-{seed}")
                )
    return tuple(specs)


def run_case(job):
    row, output, plan = job
    episode = EpisodeSpec.from_dict(row["episode"])
    path = output / episode.episode_id
    if not path.exists():
        result = evaluate((episode,), ACTORS)
        temporary = path.with_name(f".{path.name}-{time.time_ns()}")
        save_result(result, temporary)
        temporary.rename(path)
    loaded = load_result(path)
    if (
        loaded.episodes != (episode,)
        or _plain(loaded.source) != plan["source"]
        or _plain(loaded.actors) != plan["actors"]
    ):
        raise ValueError("Mismatched source, actor or episode")
    verify_replay(loaded)
    return episode.episode_id, sum(r.metrics["evaluations"] for r in loaded.records)


def main():
    global ACTORS
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("membership", "models", "editors", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    import torch

    data = load_cases(args.membership)
    if len(data["rows"]) != 192 or any(
        "performance_seed" not in r["episode"] for r in data["rows"]
    ):
        raise ValueError("Expected 192 variable performances")
    with (args.editors / "random/ledger.jsonl").open() as ledger:
        trained = {json.loads(line)["target_sha256"] for line in ledger}
    if len(trained) != 1008:
        raise ValueError("Unexpected training set")
    from harpy.tasks.sound_match.performance import render_episode
    from harpy.tasks.sound_match.results import audio_hash

    targets = set()
    for row in data["rows"]:
        ep = EpisodeSpec.from_dict(row["episode"])
        digest = audio_hash(render_episode(ep.target_patch, ep.performance_seed))
        if digest in targets or digest in trained:
            raise ValueError("Waveform collision")
        targets.add(digest)
    from harpy.tasks.sound_match.editor.artifacts import load_editor, reference_path

    ACTORS = build_actors(args.models, args.editors)
    for s in range(3):
        model = load_editor(reference_path() if s == 0 else args.editors / f"seed{s}")
        if (
            model.summary["collection"][0]["ledger_sha256"]
            != sha256_file(args.editors / "random/ledger.jsonl")
            or model.summary["seed"] != s
            or model.summary["performance_seed"] != 2026121210
        ):
            raise ValueError("Mismatched training corpus or seed")
    plan = {
        "membership": MEMBERSHIP,
        "source": _source_identity(),
        "actors": [_actor_identity(a) for a in ACTORS],
        "training_ledger": sha256_file(args.editors / "random/ledger.jsonl"),
        "driver": sha256_file(Path(__file__)),
        "report": sha256_file(HERE / "report.py"),
        "criteria": sha256_file(HERE / "PROTOCOL.md"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "workers": args.workers,
    }
    output = args.output
    frozen = output / "freeze.json"
    if args.resume:
        if frozen.read_bytes() != canonical_json_bytes(plan):
            raise ValueError("Freeze differs, refusing to resume")
    else:
        output.mkdir()
        with frozen.open("xb") as f:
            f.write(canonical_json_bytes(plan))
    jobs = [(r, output, plan) for r in data["rows"]]
    print("Frozen", sha256_file(frozen), len(jobs), len(ACTORS), flush=True)
    start = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        for i, (identity, count) in enumerate(pool.map(run_case, jobs), 1):
            print(i, identity, count, round(time.monotonic() - start, 2), flush=True)
    receipts = {
        row["episode"]["episode_id"]: sha256_file(
            output / row["episode"]["episode_id"] / "complete.json"
        )
        for row in data["rows"]
    }
    with (output / "replay.json").open("xb") as f:
        f.write(canonical_json_bytes(dict(freeze=sha256_file(frozen), cases=receipts)))


if __name__ == "__main__":
    main()

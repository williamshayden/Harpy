"""Create a train-only corpus of metered interventions, separate from evaluation."""

import hashlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from harpy._serialization import canonical_json_bytes, sha256_file, write_new_bytes
from harpy.tasks.sound_match.datasets import load_manifest
from harpy.tasks.sound_match.inverse_artifacts import load_inverse_artifact, require_torch
from harpy.tasks.sound_match.models import EpisodeSpec, _integer
from harpy.tasks.sound_match.objective import score
from harpy.tasks.sound_match.renderer import render
from harpy.tasks.sound_match.results import audio_hash

from .core import edits, features, inputs, state

TRACE_LENGTH = 8
COLLECTION_SEED = 2026121205
REFERENCE = "7726c28080cee83b5752a689726241a09b2ff48f86217f6b0e5839b03dab279c"


def train_cases(profile):
    if profile not in ("quick", "reference"):
        raise ValueError("profile must be quick or reference")
    train = load_manifest("train")
    entries = [row for row in train.entries if row["cell"] in ("1:all", "3:all")]
    if profile == "quick":
        entries = [next(r for r in entries if r["cell"] == cell) for cell in ("1:all", "3:all")]
    return train.manifest_sha256, [
        (EpisodeSpec.from_dict(row["episode"]), row["target_audio_sha256"]) for row in entries
    ]


def replay_identity(profile, warm_start, performance_seed=None):
    train_hash, cases = train_cases(profile)
    warm_hash = sha256_file(warm_start / "manifest.json")
    if profile == "reference" and warm_hash != REFERENCE:
        raise ValueError("The shared reference corpus requires the original seed-0 initializer")
    parent = Path(__file__).parent.parent
    files = (
        "editor/core.py",
        "editor/replay.py",
        "renderer.py",
        "objective.py",
        "patch.py",
        "inverse_features.py",
        "inverse_network.py",
        "inverse_artifacts.py",
        "datasets.py",
        "models.py",
        "results.py",
    )
    if performance_seed is not None:
        if _integer(performance_seed, "performance_seed") >= 2**32:
            raise ValueError("performance_seed must be below 2**32")
        files += ("performance.py",)
    return {
        "schema": "harpy.iterative.replay/1",
        "profile": profile,
        "seed": COLLECTION_SEED,
        "train_sha256": train_hash,
        "warm_sha256": warm_hash,
        "training_targets": len(cases),
        "edits_per_trace": TRACE_LENGTH,
        "performance_seed": performance_seed,
        "sources": {name: sha256_file(parent / name) for name in files},
    }


def _worker(warm_start, pilot):
    global _model, _pilot
    torch = require_torch()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _model = load_inverse_artifact(warm_start).load_model(device="cpu")
    _pilot = None
    if pilot is not None:
        from .network import load_network

        _pilot = load_network(pilot)


def performance_case(seed, index):
    """Keep the variation stream independent of policy, stage and optimizer seed."""
    from harpy.tasks.sound_match.performance import performance_for

    key = hashlib.sha256(f"harpy-editor-performance-v1/{seed}/{index}".encode()).digest()
    return performance_for(int.from_bytes(key[:4], "big"))


def _trace(item, *, folder, stage, performance_seed):
    """Only the simulator sees the target patch. The policy receives numeric features."""
    from harpy.tasks.sound_match.inverse_network import predict_patch

    index, (episode, target_hash) = item
    rng = np.random.default_rng([COLLECTION_SEED, stage, index])
    synth = render
    performance = None
    if performance_seed is not None:
        from harpy.tasks.sound_match.performance import render_performance

        performance = performance_case(performance_seed, index)
        synth = partial(render_performance, performance=performance)
    target = synth(episode.target_patch)
    if performance is None and audio_hash(target) != target_hash:
        raise ValueError("Training waveform hash mismatch")
    fields = episode.editable_fields
    target_features = features(target)
    start_features = features(synth(episode.initial_patch))
    current = predict_patch(_model, target, episode.initial_patch, fields)
    audio = synth(current)
    before = score(target, audio)["distance"]
    previous = None
    candidates, states, actions, rewards = [], [], [], []
    journal = [{"patch": current.to_dict(), "distance": before, "audio": audio_hash(audio)}]
    for step in range(TRACE_LENGTH):
        candidate = features(audio)
        public = state(current, fields, previous, 30 - step, 63 - step)
        choices = edits(current, fields)
        explore = stage == 0 or rng.random() < 0.5
        if explore:
            action = int(rng.choice(tuple(choices)))
        else:
            values = _pilot.values(inputs(target_features, candidate, public))
            action = max(choices, key=values.__getitem__)
        current = choices[action]
        audio = synth(current)
        after = score(target, audio)["distance"]
        candidates.append(candidate)
        states.append(public)
        actions.append(action)
        rewards.append(before - after)
        journal.append(
            {
                "patch": current.to_dict(),
                "distance": after,
                "audio": audio_hash(audio),
                "action": action,
                "random": explore,
            }
        )
        previous, before = action, after
    path = folder / f"{index:04d}.npz"
    with path.open("xb") as stream:
        np.savez(
            stream,
            target=target_features,
            initial=start_features,
            candidate=np.stack(candidates),
            public=np.stack(states),
            action=np.asarray(actions, dtype=np.int64),
            reward=np.asarray(rewards, dtype=np.float32),
        )
    return {
        "episode_id": episode.episode_id,
        "target_sha256": audio_hash(target),
        "base_target_sha256": target_hash,
        "performance": performance.to_dict() if performance is not None else None,
        "observations_sha256": sha256_file(path),
        "trace": journal,
    }


def collect(
    folder, warm_start, profile, workers, pilot=None, progress=None, *, performance_seed=None
):
    """Draw one trajectory per target. Persist observations and all measured outcomes."""
    stage = int(pilot is not None)
    identity = replay_identity(profile, warm_start, performance_seed)
    _, cases = train_cases(profile)
    folder.mkdir(parents=True)
    plan = {
        "identity": identity,
        "stage": stage,
        "pilot_sha256": sha256_file(pilot) if pilot else None,
    }
    if pilot is not None:
        plan["network_sha256"] = sha256_file(Path(__file__).with_name("network.py"))
    write_new_bytes(folder / "plan.json", canonical_json_bytes(plan))
    draw = partial(_trace, folder=folder, stage=stage, performance_seed=performance_seed)
    digest = hashlib.sha256()
    with (folder / "ledger.jsonl").open("xb") as ledger:

        def record(rows):
            for n, row in enumerate(rows, 1):
                data = canonical_json_bytes(row)
                ledger.write(data)
                digest.update(data)
                if progress and (n % 32 == 0 or n == len(cases)):
                    ledger.flush()
                    progress(n, len(cases))

        if workers == 1:
            _worker(warm_start, pilot)
            record(map(draw, enumerate(cases)))
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_worker,
                initargs=(warm_start, pilot),
                mp_context=multiprocessing.get_context("spawn"),
            ) as pool:
                record(pool.map(draw, enumerate(cases)))
    if replay_identity(profile, warm_start, performance_seed) != identity:
        raise ValueError("Collection inputs changed")
    receipt = {"plan": plan, "ledger_sha256": digest.hexdigest()}
    write_new_bytes(folder / "complete.json", canonical_json_bytes(receipt))
    return receipt

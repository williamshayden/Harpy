"""Read verified transitions and fit the single, shared exploration policy."""

import io
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

import numpy as np

from harpy._serialization import (
    canonical_json_bytes,
    decode_json_bytes,
    read_json_document,
    sha256_file,
    write_new_bytes,
)

from .core import inputs
from .replay import TRACE_LENGTH, collect, performance_case, replay_identity, train_cases


def read_stage(folder, identity, pilot=None):
    """Bind every observed state to its episode and actual intervention ledger."""
    receipt = read_json_document(folder / "complete.json")
    plan = receipt["plan"]
    if (
        plan != read_json_document(folder / "plan.json")
        or plan["identity"] != identity
        or plan["stage"] != int(pilot is not None)
        or plan["pilot_sha256"] != (sha256_file(pilot) if pilot else None)
        or (
            pilot is not None
            and plan["network_sha256"] != sha256_file(Path(__file__).with_name("network.py"))
        )
    ):
        raise ValueError("Replay identity mismatch")
    ledger = (folder / "ledger.jsonl").read_bytes()
    if sha256(ledger).hexdigest() != receipt["ledger_sha256"]:
        raise ValueError("Replay ledger changed")
    _, cases = train_cases(identity["profile"])
    rows = []
    for i, (line, (episode, target_hash)) in enumerate(
        zip(ledger.splitlines(), cases, strict=True)
    ):
        entry = decode_json_bytes(line)
        seed = identity.get("performance_seed")
        expected_performance = performance_case(seed, i).to_dict() if seed is not None else None
        data = (folder / f"{i:04d}.npz").read_bytes()
        if (
            entry["episode_id"] != episode.episode_id
            or entry.get("base_target_sha256", entry["target_sha256"]) != target_hash
            or entry.get("performance") != expected_performance
            or (seed is None and entry["target_sha256"] != target_hash)
            or sha256(data).hexdigest() != entry["observations_sha256"]
        ):
            raise ValueError("Replay feature or membership mismatch")
        with np.load(io.BytesIO(data), allow_pickle=False) as features:
            row = dict(features)
        trace = entry["trace"]
        expected = np.array(
            [a["distance"] - b["distance"] for a, b in pairwise(trace)],
            dtype=np.float32,
        )
        if (
            len(expected) != TRACE_LENGTH
            or not np.array_equal(expected, row["reward"])
            or not np.array_equal([r["action"] for r in trace[1:]], row["action"])
        ):
            raise ValueError("Replay intervention or reward mismatch")
        rows.append(row)
    return receipt, rows


def arrays(rows, *, open_loop):
    observations = []
    for row in rows:
        shape = row["candidate"].shape
        candidate = np.broadcast_to(row["initial"], shape) if open_loop else row["candidate"]
        observations.append(inputs(np.broadcast_to(row["target"], shape), candidate, row["public"]))
    return (
        np.concatenate(observations),
        np.concatenate([r["action"] for r in rows]),
        np.concatenate([r["reward"] for r in rows]),
    )


def prepare(
    root, warm_start, profile, workers, *, progress=None, random_ready=False, performance_seed=None
):
    """Create both traces. Optional precollected random trajectories are fully checked."""
    from .network import PILOT_SEED, fit

    identity = replay_identity(profile, warm_start, performance_seed)
    if not random_ready:
        collect(
            root / "random",
            warm_start,
            profile,
            workers,
            progress=progress,
            performance_seed=performance_seed,
        )
    first, rows = read_stage(root / "random", identity)
    pilot = root / "pilot.pt"
    fit_info = fit(
        arrays(rows, open_loop=False),
        pilot,
        seed=PILOT_SEED,
        epochs=1 if profile == "quick" else 6,
    )
    write_new_bytes(root / "pilot.json", canonical_json_bytes(fit_info))
    collect(
        root / "mixed",
        warm_start,
        profile,
        workers,
        pilot,
        progress,
        performance_seed=performance_seed,
    )
    second, more = read_stage(root / "mixed", identity, pilot)
    return [first, second], rows + more, fit_info

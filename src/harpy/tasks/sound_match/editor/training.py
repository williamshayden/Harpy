"""Train feedback and open-loop models on identical, charged training interventions."""

import platform
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from harpy._serialization import read_json_document, sha256_file
from harpy.tasks.sound_match.inverse_artifacts import load_inverse_artifact, require_torch
from harpy.tasks.sound_match.models import _integer

from .artifacts import VARIANTS, publish, settings
from .corpus import arrays, prepare, read_stage
from .replay import replay_identity


@contextmanager
def _cpu_training():
    torch = require_torch()
    threads = torch.get_num_threads()
    mode = torch.get_deterministic_debug_mode()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=[]):
            yield torch
    finally:
        torch.set_deterministic_debug_mode(mode)
        torch.set_num_threads(threads)


def _sources():
    return {p.name: sha256_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def _fit_pair(output, seed, warm, prepared, sources):
    from .network import fit

    receipts, rows, pilot_info = prepared
    identity = receipts[0]["plan"]["identity"]
    profile = identity["profile"]
    config = settings(profile)
    variation = identity["performance_seed"]
    if replay_identity(profile, warm.root, variation) != identity:
        raise ValueError("Training corpus dependencies changed")
    summary = {
        "seed": seed,
        "profile": profile,
        "performance_seed": variation,
        "settings": config,
        "warm_sha256": warm.manifest_sha256,
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": str(require_torch().__version__),
            "device": "cpu",
            "threads": 1,
        },
        "editor_sources": sources,
        "collection": receipts,
        "pilot": pilot_info,
        "transitions": sum(len(row["action"]) for row in rows),
    }
    for variant in VARIANTS:
        observations = arrays(rows, open_loop=variant == "open_loop")
        summary[variant] = fit(
            observations, output / f"{variant}.pt", seed=seed, epochs=config["epochs"]
        )
    if _sources() != sources or replay_identity(profile, warm.root, variation) != identity:
        raise ValueError("Training source changed")
    artifact = publish(output, warm, summary)
    return {**summary, "manifest_sha256": artifact.manifest_sha256}


def train_iterative(
    output: Path,
    *,
    profile: str = "quick",
    seed: int = 0,
    device: str = "cpu",
    workers: int = 1,
    warm_start: Path | None = None,
    performance_seed: int | None = None,
) -> dict:
    """Create one self-contained model pair in a new output directory."""
    settings(profile)
    if device != "cpu":
        raise ValueError("Editor training requires device='cpu'")
    if _integer(seed, "seed") >= 2**32:
        raise ValueError("seed must be below 2**32")
    _integer(workers, "workers", 1)
    if warm_start is None:
        warm_start = Path(__file__).parent.parent / "reference"
    warm = load_inverse_artifact(Path(warm_start))
    require_torch()
    output = Path(output)
    output.mkdir(parents=True)
    sources = _sources()
    with _cpu_training(), TemporaryDirectory(prefix="harpy-edits-") as directory:
        prepared = prepare(
            Path(directory), warm.root, profile, workers, performance_seed=performance_seed
        )
        return _fit_pair(output, seed, warm, prepared, sources)


def fit_reference_seeds(corpus: Path, warm_start: Path, *, performance_seed: int | None = None):
    """Fit the fixed seed triplet, verifying and reusing both stages of one corpus."""
    from .network import load_network

    sources = _sources()
    warm = load_inverse_artifact(warm_start)
    identity = replay_identity("reference", warm.root, performance_seed)
    with _cpu_training():
        pilot_info = read_json_document(corpus / "pilot.json")
        pilot = corpus / "pilot.pt"
        load_network(pilot, pilot_info["state_sha256"])
        first, rows = read_stage(corpus / "random", identity)
        second, more = read_stage(corpus / "mixed", identity, pilot)
        prepared = [first, second], rows + more, pilot_info
        for seed in (0, 1, 2):
            output = corpus / f"seed{seed}"
            output.mkdir()
            yield _fit_pair(output, seed, warm, prepared, sources)

"""Portable editor pair. The manifest is written last and binds the warm start."""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

from harpy._serialization import (
    canonical_json_bytes,
    decode_json_bytes,
    read_json_document,
    sha256_file,
    write_new_bytes,
)
from harpy.tasks.sound_match.inverse_artifacts import LoadedInverseArtifact, load_inverse_artifact
from harpy.tasks.sound_match.models import TASK_ID, _integer
from harpy.tasks.sound_match.objective import OBJECTIVE_ID

from .replay import REFERENCE, TRACE_LENGTH

SCHEMA = "harpy.iterative.pair/1"
PAYLOADS = ("feedback.pt", "open_loop.pt", "training.json")
VARIANTS = ("feedback", "open_loop")


def reference_path() -> Path:
    return Path(__file__).with_name("reference")


def settings(profile: str) -> dict:
    if profile not in ("quick", "reference"):
        raise ValueError("profile must be quick or reference")
    return {
        "architecture": "harpy.edit-value-mlp/1",
        "objective": OBJECTIVE_ID,
        "label": "before-distance-minus-after-distance",
        "optimizer": "AdamW",
        "learning_rate": 0.001,
        "weight_decay": 0.001,
        "loss": "sampled-action-huber",
        "delta": 0.15,
        "batch_size": 128,
        "epochs": 2 if profile == "quick" else 16,
        "pilot_epochs": 1 if profile == "quick" else 6,
        "pilot_exploration_probability": 0.5,
        "target_count": 2 if profile == "quick" else 1008,
        "traces_per_target": 2,
        "edits_per_trace": TRACE_LENGTH,
        "selection": "last-epoch-no-model-selection",
    }


def _files(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a regular editor artifact directory")
    if {p.name for p in root.iterdir()} != {*PAYLOADS, "manifest.json", "warm_start"}:
        raise ValueError("Incomplete or unexpected editor artifact inventory")
    for path in (root / "manifest.json", *(root / name for name in PAYLOADS)):
        if not path.is_file() or path.is_symlink():
            raise ValueError("Editor payloads must be regular files")
    return {name: sha256_file(root / name) for name in PAYLOADS}


@dataclass(frozen=True)
class EditorArtifact:
    root: Path
    warm: LoadedInverseArtifact
    summary: dict
    encoded: bytes

    @property
    def manifest_sha256(self):
        return hashlib.sha256(self.encoded).hexdigest()

    @property
    def paths(self):
        return (
            self.root / "manifest.json",
            *(self.root / name for name in PAYLOADS),
            *self.warm.artifact_paths,
        )

    def verify_unchanged(self):
        files = _files(self.root)
        if (
            (self.root / "manifest.json").read_bytes() != self.encoded
            or decode_json_bytes(self.encoded)["files"] != files
            or (self.root / "warm_start").is_symlink()
        ):
            raise ValueError("Editor artifact changed after loading")
        self.warm.verify_unchanged()


def _validate_summary(summary, warm):
    seed = _integer(summary["seed"], "seed")
    config = settings(summary["profile"])
    targets = config["target_count"]
    total = targets * 2 * TRACE_LENGTH
    if (
        seed >= 2**32
        or summary["settings"] != config
        or summary["transitions"] != total
        or summary["warm_sha256"] != warm.manifest_sha256
        or (summary["profile"] == "reference" and warm.manifest_sha256 != REFERENCE)
        or len(summary["collection"]) != 2
    ):
        raise ValueError("Inconsistent training metadata")
    for index, receipt in enumerate(summary["collection"]):
        plan = receipt["plan"]
        identity = plan["identity"]
        if (
            plan["stage"] != index
            or identity["edits_per_trace"] != TRACE_LENGTH
            or identity["training_targets"] != targets
            or identity["profile"] != summary["profile"]
            or identity.get("performance_seed") != summary.get("performance_seed")
            or identity["warm_sha256"] != warm.manifest_sha256
            or identity != summary["collection"][0]["plan"]["identity"]
        ):
            raise ValueError("Invalid replay provenance")
    for variant in VARIANTS:
        info = summary[variant]
        if (
            info["seed"] != seed
            or info["updates"] != math.ceil(total / config["batch_size"]) * config["epochs"]
            or len(info["epoch_training_loss"]) != config["epochs"]
            or info["initial_state_sha256"] == info["state_sha256"]
        ):
            raise ValueError("Inconsistent editor optimization history")


def load_editor(path: Path) -> EditorArtifact:
    """Verify complete package bytes without importing Torch or training code."""
    root = Path(path)
    files = _files(root)
    root = root.resolve(strict=True)
    encoded = (root / "manifest.json").read_bytes()
    warm = load_inverse_artifact(root / "warm_start")
    expected = {
        "schema": SCHEMA,
        "task": TASK_ID,
        "files": files,
        "warm_sha256": warm.manifest_sha256,
    }
    if decode_json_bytes(encoded) != expected:
        raise ValueError("Editor manifest or payload mismatch")
    summary = read_json_document(root / "training.json")
    try:
        _validate_summary(summary, warm)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("Malformed editor training record") from exc
    artifact = EditorArtifact(root, warm, summary, encoded)
    artifact.verify_unchanged()
    return artifact


def publish(root, warm, summary):
    _validate_summary(summary, warm)
    warm.verify_unchanged()
    (root / "warm_start").mkdir()
    for item in warm.artifact_paths:
        write_new_bytes(root / "warm_start" / item.name, item.read_bytes())
    warm.verify_unchanged()
    write_new_bytes(root / "training.json", canonical_json_bytes(summary))
    manifest = {
        "schema": SCHEMA,
        "task": TASK_ID,
        "files": {name: sha256_file(root / name) for name in PAYLOADS},
        "warm_sha256": warm.manifest_sha256,
    }
    write_new_bytes(root / "manifest.json", canonical_json_bytes(manifest))
    return load_editor(root)

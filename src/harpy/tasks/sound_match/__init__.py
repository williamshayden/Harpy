"""Bounded known-synth audio matching, independent of the frozen v1 benchmark."""

from harpy.tasks.sound_match.actors import BUILTIN_ACTORS, builtin_actor_spec
from harpy.tasks.sound_match.durable import (
    evaluate_bundle,
    iter_records,
    read_bundle,
    summarize_bundle,
)
from harpy.tasks.sound_match.models import ActorSpec, EpisodeSpec, Observation, Propose, Submit
from harpy.tasks.sound_match.patch import Patch, default_patch
from harpy.tasks.sound_match.performance import Performance, performance_for, render_performance
from harpy.tasks.sound_match.registry import reference_actor_spec
from harpy.tasks.sound_match.results import (
    ExperimentResult,
    load_result,
    save_result,
    summarize,
    verify_replay,
)
from harpy.tasks.sound_match.runner import evaluate, run

__all__ = [
    "BUILTIN_ACTORS",
    "ActorSpec",
    "EpisodeSpec",
    "ExperimentResult",
    "Observation",
    "Patch",
    "Performance",
    "Propose",
    "Submit",
    "builtin_actor_spec",
    "default_patch",
    "evaluate",
    "evaluate_bundle",
    "iter_records",
    "load_result",
    "performance_for",
    "read_bundle",
    "reference_actor_spec",
    "render_performance",
    "run",
    "save_result",
    "summarize",
    "summarize_bundle",
    "verify_replay",
]

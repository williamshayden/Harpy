"""Explicit reference actors. The base installation never imports Torch eagerly."""

from pathlib import Path

from harpy.tasks.sound_match.models import ActorSpec

REFERENCE_ACTORS = (
    "inverse",
    "inverse-refine",
    "hybrid-refine",
    "iterative",
    "iterative-open-loop",
)


def reference_actor_spec(
    algorithm: str, path: Path | None = None, *, device: str = "cpu", variable: bool = False
) -> ActorSpec:
    """Use the packaged weights unless the caller explicitly supplies an artifact."""
    if algorithm not in REFERENCE_ACTORS:
        raise ValueError(f"Unknown sound actor {algorithm}")
    if device != "cpu":
        raise ValueError("Sound matching supports CPU only")
    if algorithm in ("iterative", "iterative-open-loop"):
        from harpy.tasks.sound_match.editor import iterative_actor_spec, reference_path

        return iterative_actor_spec(
            reference_path() if path is None else path,
            open_loop=algorithm == "iterative-open-loop",
            name=algorithm,
            device=device,
        )

    if path is None:
        path = Path(__file__).with_name("reference")
    if algorithm == "hybrid-refine":
        from harpy.tasks.sound_match.matchers import hybrid_actor_spec

        return hybrid_actor_spec(path, name=algorithm, device=device, variable=variable)
    from harpy.tasks.sound_match.inverse import inverse_actor_spec

    return inverse_actor_spec(path, refine=algorithm == "inverse-refine", device=device)

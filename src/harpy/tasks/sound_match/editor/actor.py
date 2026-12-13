"""One model inference per edit. Online decisions never render or query the evaluator."""

from pathlib import Path

from harpy.tasks.sound_match.inverse_artifacts import require_torch
from harpy.tasks.sound_match.models import ActorSpec, Observation, Propose, Submit

from .artifacts import load_editor
from .core import edits, features, inputs, state


class IterativeActor:
    """Use the same seed-0 proposal in both conditions, then follow one trained policy."""

    def __init__(self, initializer, policy, *, open_loop):
        self.initializer = initializer
        self.policy = policy
        self.open_loop = open_loop
        self.planned = None
        self.previous = None
        self.visited = set()

    def decide(self, obs: Observation) -> Propose | Submit:
        if (
            not obs.editable_fields
            or obs.render_budget_remaining < 1
            or obs.decision_budget_remaining < 2
        ):
            return Submit(model_calls=0)
        if self.planned is None:
            self.target = features(obs.target_audio)
            if self.open_loop:
                self.initial = features(obs.candidate_audio)
            self.planned = self.initializer(obs.target_audio, obs.patch, obs.editable_fields)
            self.visited.update((obs.patch, self.planned))
            return Propose(self.planned, model_calls=1)

        patch = self.planned if self.open_loop else obs.patch
        choices = {
            key: proposal
            for key, proposal in edits(patch, obs.editable_fields).items()
            if proposal not in self.visited
        }
        if not choices:
            return Submit(model_calls=0)
        public = state(
            patch,
            obs.editable_fields,
            self.previous,
            obs.render_budget_remaining,
            obs.decision_budget_remaining,
        )
        candidate = self.initial if self.open_loop else features(obs.candidate_audio)
        values = self.policy.values(inputs(self.target, candidate, public))
        # Submit has value zero. The policy can stop without trying another candidate.
        action = max(choices, key=values.__getitem__)
        if values[action] <= 0:
            return Submit(model_calls=1)
        self.previous = action
        self.planned = choices[action]
        self.visited.add(self.planned)
        return Propose(self.planned, model_calls=1)


def iterative_actor_spec(
    path: Path, *, open_loop: bool = False, name: str | None = None, device: str = "cpu"
) -> ActorSpec:
    """Load checked editor and initializer weights, sharing no per-episode state."""
    if type(open_loop) is not bool:
        raise ValueError("open_loop must be a boolean")
    if device != "cpu":
        raise ValueError("Iterative sound matching requires device='cpu'")
    artifact = load_editor(path)
    torch = require_torch()
    from harpy.tasks.sound_match.inverse_network import predict_patch

    from .network import load_network

    variant = "open_loop" if open_loop else "feedback"
    inverse = artifact.warm.load_model(device=device)
    info = artifact.summary[variant]
    policy = load_network(artifact.root / f"{variant}.pt", info["state_sha256"])
    artifact.verify_unchanged()

    def initializer(target_audio, current_patch, editable_fields):
        return predict_patch(inverse, target_audio, current_patch, editable_fields)

    def factory():
        artifact.verify_unchanged()
        return IterativeActor(initializer, policy, open_loop=open_loop)

    return ActorSpec(
        name=name or ("iterative-open-loop" if open_loop else "iterative"),
        factory=factory,
        metadata={
            "kind": "learned-editor",
            "algorithm": "one-step-action-value",
            "variant": variant,
            "open_loop": open_loop,
            "candidate_audio": "initial-only" if open_loop else "every-edit",
            "profile": artifact.summary["profile"],
            "training_performance_seed": artifact.summary.get("performance_seed"),
            "seed": artifact.summary["seed"],
            "manifest_sha256": artifact.manifest_sha256,
            "model_state_sha256": info["state_sha256"],
            "warm_start_manifest_sha256": artifact.warm.manifest_sha256,
            "inference_device": device,
            "inference_torch_version": str(torch.__version__),
            "quality_status": "experimental",
        },
        artifact_paths=artifact.paths,
    )

"""Opt-in dynamics experiments. All proposals use the ordinary sound-match runner."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from harpy.tasks.sound_match.actors import PatternSearchActor
from harpy.tasks.sound_match.models import ActorSpec, Observation, Propose, Submit
from harpy.tasks.sound_match.objective import score
from research.sound_matching.hybrid_probe.actor import hybrid_spec


def rms_bins(samples: np.ndarray, width: int) -> np.ndarray:
    return np.sqrt(np.mean(np.square(samples.astype(np.float64).reshape(-1, width)), axis=1))


def fit_envelope(observation: Observation) -> dict[str, int]:
    """Estimate a linear ADSR for this synth's known note-off and silent tail."""
    audio = observation.target_audio
    off = observation.note_off_frame
    per_ms = observation.sample_rate_hz // 1000
    bounds = observation.allowed_values["bounds"]

    def legal(field: str, value: float) -> int:
        low, high = bounds[field]
        return max(low, min(high, round(value)))

    # Every legal decay finishes by 750 ms. Estimate the plateau there.
    held = rms_bins(audio[:off], 5 * per_ms)
    plateau = float(np.sqrt(np.mean(held[150:] ** 2)))
    t = 2.5 + np.arange(150) * 5.0

    def fit(attacks, decays):
        a, d = np.meshgrid(attacks, decays)
        a, d = a.reshape(-1, 1), d.reshape(-1, 1)
        # At each instant the amplitude is a linear combination of the
        # unknown peak and the estimated sustain. Fit peak by least squares.
        sustain = np.clip((t - a) / d, 0, 1)
        peak = np.minimum(t / a, 1.0) - sustain
        residual = held[:150] - plateau * sustain
        amplitude = np.sum(peak * residual, axis=1) / np.sum(peak**2, axis=1)
        amplitude = np.maximum(amplitude, max(plateau, 1e-12))
        error = np.sum((residual - peak * amplitude[:, None]) ** 2, axis=1)
        best = int(error.argmin())
        return int(a[best, 0]), int(d[best, 0]), float(amplitude[best])

    attack, decay, _ = fit(np.arange(5, 251, 5), np.arange(20, 501, 10))
    attack, decay, peak = fit(
        np.arange(max(5, attack - 5), min(250, attack + 5) + 1),
        np.arange(max(20, decay - 10), min(500, decay + 10) + 1),
    )
    active = np.flatnonzero(audio[off:])
    tail = int(active[-1]) + 1 if len(active) else 0
    return {
        "attack_ms": attack,
        "decay_ms": decay,
        "sustain_db": legal("sustain_db", 20 * np.log10(max(plateau / peak, 1e-12))),
        "release_ms": legal("release_ms", tail / per_ms),
    }


def shape(audio: np.ndarray) -> np.ndarray:
    env = rms_bins(audio, 480)
    return env / max(float(np.linalg.norm(env)), 1e-12)


class DynamicsSearch(PatternSearchActor):
    def __init__(self, rank: bool):
        super().__init__()
        self.rank = rank

    def consider(self, obs: Observation) -> dict:
        metrics = score(obs.target_audio, obs.candidate_audio)
        value = metrics["distance"]
        if self.rank:
            delta = shape(obs.target_audio) - shape(obs.candidate_audio)
            value += abs(metrics["level_error_db"]) / 6 + 2 * float(np.linalg.norm(delta))
        if value < self.best_distance:
            self.best_distance, self.best_patch = value, obs.patch
        self.seen.add(obs.patch)
        return metrics

    def _observe(self, obs: Observation):
        # Same termination and charged restoration as the released pattern search.
        result = self.consider(obs)
        if (
            result["distance"] == 0
            or not obs.editable_fields
            or obs.render_budget_remaining == 0
            or obs.decision_budget_remaining == 1
        ):
            return Submit(model_calls=0)
        if obs.render_budget_remaining == 1 or obs.decision_budget_remaining == 2:
            if self.best_patch != obs.patch:
                return Propose(self.best_patch, model_calls=0)
            return Submit(model_calls=0)
        return None


class DynamicsActor:
    def __init__(self, hybrid, initialize, rank):
        self.hybrid = hybrid
        self.search = DynamicsSearch(rank)
        self.first = True
        self.adjust = initialize

    def decide(self, obs: Observation):
        if self.first:
            self.first = False
            proposal = self.hybrid.decide(obs)
            if not isinstance(proposal, Propose):
                return proposal
            self.search.consider(obs)
            if self.adjust:
                values = {k: v for k, v in fit_envelope(obs).items() if k in obs.editable_fields}
                proposal = replace(proposal, patch=replace(proposal.patch, **values))
            return proposal
        if self.adjust:
            self.adjust = False
            if (
                "gain_db" in obs.editable_fields
                and obs.render_budget_remaining >= 2
                and obs.decision_budget_remaining >= 3
            ):
                # Use the actual metered first render for a single level correction.
                db = self.search.consider(obs)["level_error_db"]
                lo, hi = obs.allowed_values["bounds"]["gain_db"]
                gain = max(lo, min(hi, round(obs.patch.gain_db - db)))
                if gain != obs.patch.gain_db:
                    return Propose(replace(obs.patch, gain_db=gain), model_calls=0)
        return self.search.decide(obs)


def dynamics_spec(model: Path, *, initialize: bool, rank: bool) -> ActorSpec:
    original = hybrid_spec(model)
    if not initialize and not rank:
        return original
    variant = "both" if initialize and rank else "init" if initialize else "rank"
    return ActorSpec(
        name="dynamics-" + variant,
        factory=lambda: DynamicsActor(original.factory(), initialize, rank),
        metadata={
            **original.metadata,
            "algorithm": "hybrid-dynamics-v1",
            "envelope_and_gain": initialize,
            "rank_with_dynamics": rank,
            "rank_level_scale_db": 6,
            "rank_shape_weight": 2,
        },
        artifact_paths=(*original.artifact_paths, Path(__file__)),
    )

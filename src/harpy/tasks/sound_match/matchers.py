"""Bounded audio matching on Harpy's known, fixed-phase synthesizer.

Only public observations are available here. Every waveform compared in a
decision came from the runner. Ranking never changes the recorded objective.
"""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np

from harpy.tasks.sound_match import matcher_features, matcher_variable
from harpy.tasks.sound_match.models import ActorSpec, Observation, Propose, Submit
from harpy.tasks.sound_match.objective import score
from harpy.tasks.sound_match.patch import Patch

# Public actors use the same policy. Alternative ranks are development controls.
_DEFAULT_RANK = "spectral"
_STEPS = {
    "notes_cents": 25,
    "brightness_hz": 500,
    "attack_ms": 5,
    "decay_ms": 20,
    "sustain_db": 2,
    "release_ms": 20,
    "gain_db": 2,
}


def _shape(audio: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(audio.astype(np.float64).reshape(-1, 480) ** 2, axis=1))
    return rms / max(float(np.linalg.norm(rms)), 1e-12)


def _cumulative_energy(audio: np.ndarray) -> np.ndarray:
    power = np.abs(np.fft.rfft(audio.astype(np.float64))[1:]) ** 2
    return np.cumsum(power) / max(float(power.sum()), 1e-20)


def _rank(obs: Observation, objective: dict, mode: str) -> float:
    distance = objective["distance"]
    if mode == "dynamics":
        shape = np.linalg.norm(_shape(obs.target_audio) - _shape(obs.candidate_audio))
        return distance + abs(objective["level_error_db"]) / 6 + 2 * float(shape)
    if mode == "transport":
        # Wasserstein-1 between normalized power distributions in octaves.
        delta = _cumulative_energy(obs.target_audio) - _cumulative_energy(obs.candidate_audio)
        widths = np.diff(np.log2(np.arange(1, len(delta) + 1)))
        return distance + float(np.sum(np.abs(delta[:-1]) * widths))
    return distance


def _neighbors(obs: Observation, base: Patch, field: str, step: int) -> Iterator[Patch]:
    if field == "waveform":
        for wave in obs.allowed_values["waveforms"]:
            if wave != base.waveform:
                yield replace(base, waveform=wave)
        return
    low, high = obs.allowed_values["bounds"][field]
    values = base.notes_cents if field == "notes_cents" else (getattr(base, field),)
    for index, value in enumerate(values):
        for sign in (-1, 1):
            changed = min(high, max(low, value + sign * step))
            if changed == value:
                continue
            if field == "notes_cents":
                if changed not in values:
                    notes = (*values[:index], changed, *values[index + 1 :])
                    yield replace(base, notes_cents=notes)
            else:
                yield replace(base, **{field: changed})


class _Matcher:
    def __init__(self, inverse, rank: str, variable: bool = False):
        self.variable = variable
        self.inverse = inverse
        self.rank = rank
        self.best_value = float("inf")
        self.best: Patch | None = None
        self.seen: set[Patch] = set()
        self.pending: Patch | None = None
        self.paired = False
        self.corrected = False
        self.field_index = 0
        self.steps = dict(_STEPS)

    def _rotate(self, obs: Observation) -> Patch | None:
        # Try one new neighbor per field per rotation. Improvements move the
        # center, but never reset the cursor to pitch or starve later controls.
        fields = obs.editable_fields
        while True:
            for _ in fields:
                field = fields[self.field_index]
                self.field_index = (self.field_index + 1) % len(fields)
                for candidate in _neighbors(obs, self.best, field, self.steps.get(field, 1)):
                    if candidate not in self.seen:
                        return candidate
            if max(self.steps.values()) == 1:
                return None
            self.steps = {field: max(1, size // 2) for field, size in self.steps.items()}

    def _initialize(self, obs: Observation) -> tuple[Patch, int]:
        analytical = (
            matcher_variable.estimate(obs) if self.variable else matcher_features.estimate(obs)
        )
        if self.inverse is None:
            return analytical, 0
        # The model proposes timbre and gain, the acoustic measurements supply
        # pitch and envelope. The subsequent paired timbre change is metered.
        action = self.inverse.decide(obs)
        if not isinstance(action, Propose):
            return analytical, 0
        learned = replace(
            analytical,
            waveform=action.patch.waveform,
            brightness_hz=action.patch.brightness_hz,
            gain_db=action.patch.gain_db,
        )
        timbre = replace(
            learned, waveform=analytical.waveform, brightness_hz=analytical.brightness_hz
        )
        if learned == obs.patch:
            return timbre, 1
        self.pending = timbre
        return learned, 1

    def decide(self, obs: Observation) -> Propose | Submit:
        if (
            not obs.editable_fields
            or obs.render_budget_remaining < 1
            or obs.decision_budget_remaining < 2
        ):
            return Submit(model_calls=0)
        metrics = score(obs.target_audio, obs.candidate_audio)
        if metrics["distance"] == 0:
            return Submit(model_calls=0)
        value = _rank(obs, metrics, self.rank)
        if value < self.best_value:
            self.best_value, self.best = value, obs.patch
        first = not self.seen
        self.seen.add(obs.patch)
        calls = 0
        if first:
            initial, calls = self._initialize(obs)
            if initial not in self.seen:
                return Propose(initial, model_calls=calls)

        # Reserve a charged return to the best heard patch and a final Submit.
        last = obs.render_budget_remaining == 1 or obs.decision_budget_remaining == 2
        if last and obs.patch != self.best:
            return Propose(self.best, model_calls=calls)
        if self.pending is not None:
            proposal, self.pending = self.pending, None
            if proposal not in self.seen:
                return Propose(proposal, model_calls=calls)
        if self.variable and not self.paired:
            self.paired = True
            calibrated = matcher_variable.paired_cutoff(obs)
            if calibrated not in self.seen:
                return Propose(calibrated, model_calls=calls)
        if not self.corrected:
            self.corrected = True
            aligned = matcher_variable.align(obs) if self.variable else obs
            corrected = (
                obs.patch
                if aligned is None
                else matcher_features.correct_dynamics(aligned, metrics["level_error_db"])
            )
            if corrected not in self.seen:
                return Propose(corrected, model_calls=calls)
        proposal = None if last else self._rotate(obs)
        if proposal is None:
            if obs.patch == self.best:
                return Submit(model_calls=calls)
            proposal = self.best
        return Propose(proposal, model_calls=calls)


def _spec(
    name: str, inverse: ActorSpec | None, ranking: str, *, variable: bool = False
) -> ActorSpec:
    if type(variable) is not bool:
        raise ValueError("variable must be a boolean")
    if ranking not in ("spectral", "transport", "dynamics"):
        raise ValueError("Unknown ranking")

    def factory():
        return _Matcher(inverse.factory() if inverse is not None else None, ranking, variable)

    model = inverse is not None
    return ActorSpec(
        name=name,
        factory=factory,
        metadata={
            **(inverse.metadata if model else {"training": "none", "model_calls": 0}),
            "kind": "hybrid-inverse" if model else "untrained-baseline",
            "algorithm": "hybrid-refine" if model else "dsp",
            "version": 1,
            "initial_proposal": "inverse-timbre-plus-dsp" if model else "analytic-dsp",
            "refinement": "measured-envelope-and-rotating-search-v1",
            "ranking": ranking,
            "performance": "variable" if variable else "fixed",
        },
        artifact_paths=(
            *(inverse.artifact_paths if model else ()),
            Path(__file__),
            Path(matcher_features.__file__),
            *((Path(matcher_variable.__file__),) if variable else ()),
        ),
    )


def dsp_actor_spec(*, name: str | None = None, variable: bool = False) -> ActorSpec:
    """Estimate a sustained patch from measured audio without a learned model."""
    return _spec("dsp" if name is None else name, None, _DEFAULT_RANK, variable=variable)


def hybrid_actor_spec(
    path: Path, *, name: str | None = None, device: str = "cpu", variable: bool = False
) -> ActorSpec:
    """Combine one optional inverse-model call with metered analytical refinement."""
    from harpy.tasks.sound_match.inverse import inverse_actor_spec

    inverse = inverse_actor_spec(path, device=device)
    return _spec(
        "hybrid-refine" if name is None else name, inverse, _DEFAULT_RANK, variable=variable
    )

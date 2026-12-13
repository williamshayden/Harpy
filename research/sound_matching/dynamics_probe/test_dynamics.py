"""Engineering controls independent of the dynamics comparison cases."""

from dataclasses import replace

import numpy as np
import pytest

from harpy.tasks.sound_match.models import Observation, Propose, Submit
from harpy.tasks.sound_match.patch import PARAMETER_BOUNDS, PATCH_FIELDS, Patch
from harpy.tasks.sound_match.renderer import render
from research.sound_matching.dynamics_probe.actor import (
    DynamicsActor,
    DynamicsSearch,
    fit_envelope,
    shape,
)


def observe(target, start=None):
    start = start or Patch()
    return Observation(
        episode_id="synthetic-control",
        target_audio=render(target),
        candidate_audio=render(start),
        patch=start,
        editable_fields=PATCH_FIELDS,
        render_budget_remaining=31,
        decision_budget_remaining=64,
        last_action_status={},
        allowed_values={"bounds": PARAMETER_BOUNDS},
    )


class FirstPatch:
    def decide(self, obs):
        return Propose(obs.patch, model_calls=1)


@pytest.mark.parametrize("release", [20, 700, 750])
def test_linear_ramps_and_silent_tail(release):
    target = Patch(
        notes_cents=(6900,), attack_ms=110, decay_ms=300, sustain_db=-12, release_ms=release
    )
    obs = observe(target)
    fit = fit_envelope(obs)
    assert fit["release_ms"] == release
    assert abs(fit["attack_ms"] - target.attack_ms) <= 5
    assert abs(fit["decay_ms"] - target.decay_ms) <= 10
    assert fit["sustain_db"] == target.sustain_db
    assert fit_envelope(replace(obs, target_audio=obs.target_audio * 0.5)) == fit


def test_shape_ignores_uniform_gain_but_detects_sustain():
    x = render(Patch())
    assert np.allclose(shape(x), shape(x * 0.5))
    assert np.linalg.norm(shape(x) - shape(render(Patch(sustain_db=-23)))) > 0.1


def test_first_measured_gain_proposal_counts_as_a_separate_action_and_obeys_locks():
    obs = replace(observe(Patch(gain_db=-12)), editable_fields=("gain_db",))
    actor = DynamicsActor(FirstPatch(), initialize=True, rank=True)
    assert actor.decide(obs) == Propose(obs.patch, model_calls=1)
    assert actor.decide(obs) == Propose(Patch(gain_db=-12), model_calls=0)
    assert actor.decide(
        replace(obs, patch=Patch(gain_db=-12), candidate_audio=obs.target_audio)
    ) == Submit(model_calls=0)


@pytest.mark.parametrize("rank", [True, False])
def test_last_evaluation_restores_best_and_reserves_submission(rank):
    obs = observe(Patch(gain_db=-7))
    search = DynamicsSearch(rank)
    search.consider(obs)
    worse = observe(Patch(gain_db=-7), Patch(gain_db=-17))
    assert search.decide(replace(worse, render_budget_remaining=1)) == Propose(
        obs.patch, model_calls=0
    )
    assert search.decide(replace(obs, render_budget_remaining=0)) == Submit(model_calls=0)


def test_ranking_changes_only_internal_choice_and_never_evaluator_score():
    obs = observe(Patch(gain_db=-12))
    original, alternate = DynamicsSearch(False), DynamicsSearch(True)
    assert original.consider(obs) == alternate.consider(obs)
    assert alternate.best_distance - original.best_distance == pytest.approx(1, abs=1e-5)

"""Controller contracts without loading Torch or looking at study outcomes."""

from dataclasses import replace

import numpy as np
import pytest

from harpy.tasks.sound_match.editor.actor import IterativeActor
from harpy.tasks.sound_match.editor.core import ACTIONS, FEATURES, edits, features
from harpy.tasks.sound_match.editor.replay import performance_case
from harpy.tasks.sound_match.models import Observation, Propose, Submit
from harpy.tasks.sound_match.patch import PATCH_FIELDS, Patch
from harpy.tasks.sound_match.performance import render_performance
from harpy.tasks.sound_match.renderer import render


def observation():
    start = Patch()
    return Observation(
        episode_id="synthetic",
        target_audio=render(replace(start, notes_cents=(6075,))),
        candidate_audio=render(start),
        patch=start,
        editable_fields=PATCH_FIELDS,
        render_budget_remaining=31,
        decision_budget_remaining=64,
        last_action_status={"status": "initial"},
        allowed_values={},
    )


class Probe:
    def __init__(self):
        self.stream = []

    def values(self, data):
        self.stream.append(data)
        result = np.zeros(len(ACTIONS))
        result[ACTIONS.index(("gain_db", 0, 1))] = 0.5
        return result


def warm(target, patch, fields):
    return replace(patch, gain_db=-10)


@pytest.mark.parametrize("open_loop", [True, False])
def test_actor_receives_only_public_features_and_ablates_future_audio(open_loop):
    obs = observation()
    spy = Probe()
    actor = IterativeActor(warm, spy, open_loop=open_loop)
    first = actor.decide(obs)
    assert first == Propose(replace(obs.patch, gain_db=-10), model_calls=1)
    assert not spy.stream
    # Changing episode identifiers cannot expose anything to the value model.
    next_obs = replace(
        obs, episode_id="other", patch=first.patch, candidate_audio=render(first.patch)
    )
    second = actor.decide(next_obs)
    assert second == Propose(replace(first.patch, gain_db=-9), model_calls=1)
    (data,) = spy.stream
    expected = features(obs.candidate_audio if open_loop else next_obs.candidate_audio)
    np.testing.assert_array_equal(data[:FEATURES], features(obs.target_audio))
    np.testing.assert_array_equal(data[FEATURES : 2 * FEATURES], expected)
    np.testing.assert_array_equal(
        data[2 * FEATURES : 3 * FEATURES], features(obs.target_audio) - expected
    )
    # No positive legal action remains when gain is locked.
    assert actor.decide(replace(next_obs, editable_fields=("brightness_hz",))) == Submit(
        model_calls=1
    )


def test_policy_does_not_render_or_score(monkeypatch):
    obs = observation()
    spy = Probe()
    actor = IterativeActor(warm, spy, open_loop=False)

    def forbidden(*args, **kwargs):
        pytest.fail("decision attempted hidden rendering or objective access")

    monkeypatch.setattr("harpy.tasks.sound_match.renderer.render", forbidden)
    monkeypatch.setattr("harpy.tasks.sound_match.objective.score", forbidden)
    first = actor.decide(obs)
    actor.decide(replace(obs, patch=first.patch))
    assert len(spy.stream) == 1


@pytest.mark.parametrize(
    "limits",
    [{"render_budget_remaining": 0}, {"decision_budget_remaining": 1}, {"editable_fields": ()}],
)
def test_exhaustion_submits_without_an_inference(limits):
    actor = IterativeActor(None, None, open_loop=False)
    assert actor.decide(replace(observation(), **limits)) == Submit(model_calls=0)


def test_edits_change_only_one_allowed_field_and_respect_pitch_collisions():
    patch = Patch(notes_cents=(4800, 4900, 7200), gain_db=0, brightness_hz=200)
    for field in PATCH_FIELDS:
        proposals = edits(patch, (field,))
        assert proposals
        for proposal in proposals.values():
            assert proposal != patch
            assert replace(patch, **{field: getattr(proposal, field)}) == proposal
            assert len(set(proposal.notes_cents)) == 3


def test_variable_performance_estimates_have_no_timing_or_phase_input():
    variation = performance_case(2026121210, 0)
    assert performance_case(2026121210, 0) == variation
    assert performance_case(2026121210, 1) != variation
    obs = observation()
    patch = replace(obs.patch, waveform="saw")
    target = render_performance(patch, variation)
    assert not np.array_equal(target, render(patch))
    obs = replace(
        obs,
        target_audio=target,
        candidate_audio=render_performance(obs.patch, variation),
        note_off_frame=None,
    )
    spy = Probe()
    actor = IterativeActor(warm, spy, open_loop=False)
    first = actor.decide(obs)
    heard = render_performance(first.patch, variation)
    actor.decide(replace(obs, patch=first.patch, candidate_audio=heard))
    np.testing.assert_array_equal(spy.stream[0][:FEATURES], features(target))
    np.testing.assert_array_equal(spy.stream[0][FEATURES : 2 * FEATURES], features(heard))

"""Synthetic inputs independent of the paired study."""

from dataclasses import replace

import numpy as np
import pytest

from harpy.tasks.sound_match.models import Observation, Propose, Submit
from harpy.tasks.sound_match.patch import PATCH_FIELDS, Patch, default_patch
from harpy.tasks.sound_match.renderer import render
from research.sound_matching.hybrid_probe.actor import HybridActor


class FixedDecisions:
    def __init__(self, *decisions):
        self.decisions = iter(decisions)

    def decide(self, observation):
        return next(self.decisions)


def observation(target):
    start = default_patch(len(target.notes_cents))
    return Observation(
        episode_id="toy",
        target_audio=render(target),
        candidate_audio=render(start),
        patch=start,
        editable_fields=PATCH_FIELDS,
        render_budget_remaining=31,
        decision_budget_remaining=64,
        last_action_status={},
        allowed_values={"bounds": {"notes_cents": (4800, 7200)}},
    )


@pytest.mark.parametrize("notes", [(5341,), (5032, 5789, 6221)])
def test_only_first_proposal_pitches_change(notes):
    obs = observation(Patch(notes_cents=notes))
    first = Propose(replace(obs.patch, waveform="saw", gain_db=-11), model_calls=1)
    second = Propose(replace(obs.patch, brightness_hz=902), model_calls=0)
    actor = HybridActor(FixedDecisions(first, second, Submit()))
    assert actor.decide(obs) == Propose(replace(first.patch, notes_cents=notes), model_calls=1)
    assert actor.decide(obs) == second
    assert actor.decide(obs) == Submit()


def test_keep_original_when_peaks_are_missing_or_pitch_is_locked():
    obs = observation(Patch(notes_cents=(5321,)))
    first = Propose(obs.patch, model_calls=1)
    for altered in (
        replace(obs, target_audio=np.zeros_like(obs.target_audio)),
        replace(obs, editable_fields=("gain_db",)),
    ):
        assert HybridActor(FixedDecisions(first)).decide(altered) == first

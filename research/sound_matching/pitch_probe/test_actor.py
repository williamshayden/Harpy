"""Small synthetic controls, independent of any dataset or saved study membership."""

from dataclasses import replace

import numpy as np
import pytest

from harpy.tasks.sound_match.models import EpisodeSpec, Observation, Propose, Submit
from harpy.tasks.sound_match.patch import Patch
from harpy.tasks.sound_match.runner import run

from .actor import pitch_probe_spec


@pytest.mark.parametrize(
    ("waveform", "note"),
    [("saw", 4800), ("sine", 5117), ("triangle", 6369), ("square", 7200)],
)
def test_matches_a_single_note_with_one_charged_proposal(waveform, note):
    start = Patch(
        waveform=waveform,
        brightness_hz=200,
        attack_ms=250,
        decay_ms=500,
        sustain_db=-24,
        release_ms=20,
        gain_db=-18,
    )
    target = replace(start, notes_cents=(note,))
    episode = EpisodeSpec(
        "toy", target, start, ("notes_cents",), render_budget=2, decision_budget=2
    )
    record = run(episode, pitch_probe_spec()).records[0]
    assert record.status == "submitted"
    assert record.submitted_candidate.patch == target
    assert record.submitted_candidate.audio_sha256 == record.target_audio_sha256
    assert record.metrics["evaluations"] == 2
    assert record.metrics["invalid_actions"] == record.metrics["model_calls"] == 0


def _observation():
    # No evaluator or target patch. A4 is 6900 cents on the public pitch scale.
    return Observation(
        episode_id="same-id",
        target_audio=np.sin(2 * np.pi * 440 * np.arange(96_000) / 48_000),
        candidate_audio=np.zeros(96_000),
        patch=Patch(),
        editable_fields=("notes_cents",),
        render_budget_remaining=1,
        decision_budget_remaining=2,
        last_action_status={},
        allowed_values={"bounds": {"notes_cents": (4800, 7200)}},
    )


def test_estimate_follows_audio_and_respects_observed_bounds():
    obs = _observation()
    spec = pitch_probe_spec()
    assert spec.factory().decide(obs) == Propose(Patch(notes_cents=(6900,)), model_calls=0)
    # Use a clean octave below A4 with the same episode identity.
    lower = replace(obs, target_audio=np.sin(2 * np.pi * 220 * np.arange(96_000) / 48_000))
    assert spec.factory().decide(lower) == Propose(Patch(notes_cents=(5700,)), model_calls=0)
    narrower = replace(obs, allowed_values={"bounds": {"notes_cents": (4800, 6850)}})
    assert spec.factory().decide(narrower) == Propose(Patch(notes_cents=(6850,)), model_calls=0)


@pytest.mark.parametrize(
    "changes",
    [
        {"render_budget_remaining": 0},
        {"decision_budget_remaining": 1},
        {"patch": Patch(notes_cents=(6900,))},
        {"patch": Patch(notes_cents=(4800, 5000, 5700))},
        {"editable_fields": ("brightness_hz",)},
        {"editable_fields": ("notes_cents", "waveform")},
        {"target_audio": np.zeros(96_000)},
    ],
)
def test_submits_without_spending_an_unnecessary_or_illegal_evaluation(changes):
    assert pitch_probe_spec().factory().decide(replace(_observation(), **changes)) == Submit(
        model_calls=0
    )

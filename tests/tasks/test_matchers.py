"""Regression cases for the opt-in, metered known-synth matchers."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from harpy.tasks.sound_match import durable, matchers, renderer, runner
from harpy.tasks.sound_match.models import EpisodeSpec
from harpy.tasks.sound_match.patch import PARAMETER_BOUNDS, PATCH_FIELDS, Patch, default_patch

EDGE = Patch(
    notes_cents=(5193, 5593, 5893),
    waveform="square",
    brightness_hz=2700,
    attack_ms=5,
    decay_ms=20,
    sustain_db=-24,
    release_ms=20,
    gain_db=-18,
)


def test_dsp_needs_no_torch_or_inverse_network():
    code = """
import sys
from harpy.tasks.sound_match.matchers import dsp_actor_spec
from harpy.tasks.sound_match.models import EpisodeSpec
from harpy.tasks.sound_match.patch import Patch
from harpy.tasks.sound_match.runner import run
case = EpisodeSpec("simple", Patch(notes_cents=(6900,)))
assert run(case, dsp_actor_spec()).records[0].status == "submitted"
assert "torch" not in sys.modules
assert "harpy.tasks.sound_match.inverse_network" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(
    "target",
    [
        EDGE,
        replace(EDGE, waveform="saw", brightness_hz=12000, release_ms=750),
        replace(EDGE, waveform="triangle", attack_ms=250, decay_ms=500, sustain_db=-1),
        replace(EDGE, waveform="sine", notes_cents=(6901,), brightness_hz=200, sustain_db=0),
    ],
)
def test_sustained_synth_reconstruction_charges_every_audition(monkeypatch, target):
    before = renderer.render
    calls = []

    def charge(patch):
        calls.append(patch)
        return before(patch)

    monkeypatch.setattr(runner, "render", charge)
    monkeypatch.setattr(renderer, "render", lambda _: pytest.fail("unmetered render"))
    case = EpisodeSpec("boundary", target, default_patch(len(target.notes_cents)), render_budget=8)
    (record,) = runner.run(case, matchers.dsp_actor_spec(), cache_max_audio_bytes=0).records
    assert record.status == "submitted"
    if target.waveform == "saw":
        # Upper cutoff boundary: the measured phase can miss by a few Hz.
        # Preserve the case and verify every other control plus its residual.
        matched = record.submitted_candidate
        assert replace(matched.patch, brightness_hz=target.brightness_hz) == target
        assert abs(matched.patch.brightness_hz - target.brightness_hz) <= 3
        assert matched.distance < 0.00015
    else:
        assert record.submitted_candidate.audio_sha256 == record.target_audio_sha256
    assert calls == [target, *(c.patch for c in record.candidates)]
    assert len(calls) == 1 + record.metrics["evaluations"]
    assert record.metrics["invalid_actions"] == record.metrics["model_calls"] == 0


@pytest.mark.parametrize(
    "fields",
    [
        (),
        *((k,) for k in PATCH_FIELDS),
        ("attack_ms", "decay_ms", "sustain_db", "release_ms"),
        ("waveform", "brightness_hz"),
        ("gain_db", "brightness_hz", "release_ms"),
    ],
)
def test_locked_fields_and_explicit_submission(fields):
    start = default_patch(3)
    target = replace(start, **{k: getattr(EDGE, k) for k in fields})
    case = EpisodeSpec("masked", target, start, fields, render_budget=5)
    (record,) = runner.run(case, matchers.dsp_actor_spec()).records
    assert record.status == "submitted"
    assert record.metrics["invalid_actions"] == 0
    for candidate in record.candidates:
        for key in set(PATCH_FIELDS).difference(fields):
            assert getattr(candidate.patch, key) == getattr(start, key)


@pytest.mark.parametrize("renders,decisions", [(1, 1), (1, 2), (2, 1), (2, 2), (3, 3), (4, 8)])
def test_small_budgets(renders, decisions):
    case = EpisodeSpec(
        "budget", EDGE, default_patch(3), render_budget=renders, decision_budget=decisions
    )
    (record,) = runner.run(case, matchers.dsp_actor_spec()).records
    assert record.status == "submitted"
    assert 1 <= record.metrics["evaluations"] <= renders
    assert 1 <= record.metrics["decisions"] <= decisions
    assert record.metrics["invalid_actions"] == 0


def test_improvements_do_not_restart_rotation_at_pitch():
    controller = matchers.dsp_actor_spec().factory()
    controller.best = Patch()
    obs = SimpleNamespace(
        editable_fields=PATCH_FIELDS,
        allowed_values={"bounds": PARAMETER_BOUNDS, "waveforms": ("sine", "triangle")},
    )
    for field in PATCH_FIELDS:
        patch = controller._rotate(obs)
        assert patch is not None
        changed = [k for k in PATCH_FIELDS if getattr(controller.best, k) != getattr(patch, k)]
        assert changed == [field]
        controller.seen.add(patch)
        controller.best = patch


def test_durable_resume_and_replay(tmp_path):
    output = tmp_path / "dsp"
    cases = (EpisodeSpec("metered", EDGE, default_patch(3)),)
    actor = matchers.dsp_actor_spec(name="measured")
    assert actor.factory() is not actor.factory()
    durable.evaluate_bundle(cases, (actor,), output)
    initial = (output / "records.jsonl").read_bytes()
    durable.evaluate_bundle(cases, (actor,), output, resume=True)
    assert initial == (output / "records.jsonl").read_bytes()
    durable.verify_replay(output)


def test_hybrid_uses_one_real_model_call_and_charges_joint_timbre_probe(monkeypatch):
    pytest.importorskip("torch")
    from harpy.tasks.sound_match import inverse_network

    predict = inverse_network.predict_patch
    predictions = []

    def observe(*args):
        prediction = predict(*args)
        predictions.append(prediction)
        return prediction

    monkeypatch.setattr(inverse_network, "predict_patch", observe)
    root = Path(matchers.__file__).with_name("reference")
    actor = matchers.hybrid_actor_spec(root, name="ablated")
    assert actor.name == "ablated"
    episode = EpisodeSpec("hybrid", EDGE, default_patch(3), render_budget=8)
    (record,) = runner.run(episode, actor).records
    assert record.status == "submitted"
    assert record.metrics["model_calls"] == len(predictions) == 1
    assert record.metrics["invalid_actions"] == 0
    first = record.candidates[1].patch
    assert first.waveform == predictions[0].waveform
    assert first.brightness_hz == predictions[0].brightness_hz
    assert record.submitted_candidate.audio_sha256 == record.target_audio_sha256
    for case in (
        replace(episode, decision_budget=1),
        replace(episode, render_budget=1),
        replace(episode, initial_patch=EDGE, editable_fields=()),
    ):
        (row,) = runner.run(case, actor).records
        assert row.status == "submitted"
        assert row.metrics["model_calls"] == 0
    assert len(predictions) == 1


@pytest.mark.parametrize("hold", [760, 1090])
def test_variable_timing_from_only_measured_audio(hold):
    from harpy.tasks.sound_match import matcher_variable
    from harpy.tasks.sound_match.models import Observation
    from harpy.tasks.sound_match.performance import Performance, render_performance

    start = default_patch(3)
    timing = Performance(onset_ms=150, hold_ms=hold, phases=(2.1, 4.5, 1.7))
    obs = Observation(
        episode_id="unrelated",
        target_audio=render_performance(EDGE, timing),
        candidate_audio=render_performance(start, timing),
        patch=start,
        editable_fields=PATCH_FIELDS,
        render_budget_remaining=7,
        decision_budget_remaining=15,
        last_action_status={},
        allowed_values={"bounds": PARAMETER_BOUNDS},
        note_off_frame=None,
    )
    # Neither the episode identifier nor any timing metadata tells the actor
    # which performance was used.
    aligned = matcher_variable.align(obs)
    assert aligned.note_off_frame == hold * 48
    patch = matcher_variable.estimate(obs)
    assert patch.release_ms == EDGE.release_ms
    assert patch.notes_cents == EDGE.notes_cents
    assert patch.waveform == EDGE.waveform


@pytest.mark.parametrize("seed", [10031, 55207])
def test_variable_runs_without_clock_labels_and_replays(seed):
    from harpy.tasks.sound_match.results import verify_replay

    episode = EpisodeSpec(
        "unlabelled", EDGE, default_patch(3), render_budget=8, performance_seed=seed
    )
    result = runner.run(episode, matchers.dsp_actor_spec(variable=True))
    (record,) = result.records
    assert record.status == "submitted"
    assert record.submitted_candidate.audio_sha256 == record.target_audio_sha256
    assert record.metrics["evaluations"] <= 8
    assert record.metrics["invalid_actions"] == record.metrics["model_calls"] == 0
    verify_replay(result)


def test_variable_preserves_locked_controls_when_only_decay_can_change():
    episode = EpisodeSpec(
        "masked",
        EDGE,
        replace(EDGE, decay_ms=310),
        ("decay_ms",),
        render_budget=5,
        performance_seed=8001,
    )
    result = runner.run(episode, matchers.dsp_actor_spec(variable=True))
    (record,) = result.records
    assert record.status == "submitted"
    assert record.metrics["invalid_actions"] == 0
    for candidate in record.candidates:
        assert replace(candidate.patch, decay_ms=EDGE.decay_ms) == EDGE

"""Real CPU optimizer, immutable artifact reload and matched feedback controls."""

from dataclasses import replace
from shutil import copytree

import numpy as np
import pytest

from harpy.tasks.sound_match.editor import iterative_actor_spec, train_iterative
from harpy.tasks.sound_match.editor.artifacts import load_editor
from harpy.tasks.sound_match.editor.corpus import arrays
from harpy.tasks.sound_match.models import EpisodeSpec
from harpy.tasks.sound_match.patch import Patch
from harpy.tasks.sound_match.results import verify_replay
from harpy.tasks.sound_match.runner import evaluate

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        output = tmp_path_factory.mktemp("iterative") / "model"
        summary = train_iterative(output, seed=3, performance_seed=314159)
        yield output, summary
    finally:
        torch.set_num_threads(old)


def test_quick_uses_two_training_examples_two_rollouts_and_real_updates(trained):
    output, summary = trained
    artifact = load_editor(output)
    assert artifact.manifest_sha256 == summary["manifest_sha256"]
    assert summary["transitions"] == 2 * 2 * 8
    assert [r["plan"]["stage"] for r in summary["collection"]] == [0, 1]
    assert summary["performance_seed"] == 314159
    assert all(
        row["plan"]["identity"]["performance_seed"] == 314159 for row in summary["collection"]
    )
    for variant in ("feedback", "open_loop"):
        fit = summary[variant]
        assert fit["updates"] == 2
        assert fit["initial_state_sha256"] != fit["state_sha256"]
        assert all(np.isfinite(v) for v in fit["epoch_training_loss"])
    assert summary["feedback"]["state_sha256"] != summary["open_loop"]["state_sha256"]
    with pytest.raises(FileExistsError):
        train_iterative(output)


def test_fresh_reload_matched_initial_proposal_locked_fields_and_replay(trained):
    root, _ = trained
    actors = (
        iterative_actor_spec(root),
        iterative_actor_spec(root, open_loop=True),
        iterative_actor_spec(root, name="reloaded"),
    )
    start = Patch()
    case = EpisodeSpec(
        "toy",
        replace(start, gain_db=-13, attack_ms=154),
        start,
        editable_fields=("gain_db", "attack_ms"),
        render_budget=5,
    )
    variable = replace(case, episode_id="varied", performance_seed=2701)
    result = evaluate([case, variable], actors)
    verify_replay(result)
    assert result.records[0].target_audio_sha256 != result.records[3].target_audio_sha256
    for offset in (0, 3):
        feedback, control, again = result.records[offset : offset + 3]
        assert feedback.candidates == again.candidates
        assert feedback.candidates[1] == control.candidates[1]
    for record in result.records:
        assert record.status == "submitted"
        assert record.metrics["invalid_actions"] == 0
        assert 2 <= record.metrics["evaluations"] <= 5
        assert record.metrics["model_calls"] >= 2
        for candidate in record.candidates:
            assert (
                replace(candidate.patch, gain_db=start.gain_db, attack_ms=start.attack_ms) == start
            )


def test_policy_inputs_exclude_rewards_and_open_loop_ignores_candidates():
    row = {
        "target": np.array([0.1]),
        "initial": np.array([0.25]),
        "candidate": np.array([[0.35], [0.57]]),
        "public": np.ones((2, 1)),
        "reward": np.array([1.0, 2.0]),
        "action": np.array([1, 2]),
    }
    changed = {**row, "reward": -row["reward"], "action": row["action"] + 1}
    for mode in (True, False):
        x, _, _ = arrays([row], open_loop=mode)
        other, _, _ = arrays([changed], open_loop=mode)
        np.testing.assert_array_equal(x, other)
        assert np.array_equal(x[0], x[1]) == mode


def test_fresh_factory_detects_changes_to_the_other_control(trained, tmp_path):
    path = copytree(trained[0], tmp_path / "detached")
    actor = iterative_actor_spec(path)
    (path / "open_loop.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="changed"):
        actor.factory()
    with pytest.raises(ValueError, match="mismatch"):
        iterative_actor_spec(path, open_loop=True)

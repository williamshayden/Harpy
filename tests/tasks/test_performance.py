"""A performance belongs to the episode, never to an actor or a single render."""

from dataclasses import replace

import numpy as np
import pytest

from harpy.cli import main
from harpy.tasks.sound_match import (
    ActorSpec,
    EpisodeSpec,
    Patch,
    Performance,
    Propose,
    Submit,
    builtin_actor_spec,
    default_patch,
    durable,
    evaluate,
    load_result,
    performance_for,
    render_performance,
    save_result,
    verify_replay,
)
from harpy.tasks.sound_match.performance import render_episode
from harpy.tasks.sound_match.renderer import render
from harpy.tasks.sound_match.results import audio_hash


def test_fixed_compatibility_and_performance_boundaries():
    patch = Patch(attack_ms=250, decay_ms=500, release_ms=750)
    original = EpisodeSpec("fixed", patch)
    assert "performance_seed" not in original.to_dict()
    assert EpisodeSpec.from_dict(original.to_dict()) == original
    assert np.array_equal(render_episode(patch, None), render(patch))
    for seed in (0, 1, 2**63 - 1):
        spec = replace(original, performance_seed=seed)
        assert EpisodeSpec.from_dict(spec.to_dict()) == spec
        assert performance_for(seed) == performance_for(seed)
    for invalid in (True, -1, 2**63, 0.1, None):
        with pytest.raises(ValueError):
            EpisodeSpec.from_dict({**original.to_dict(), "performance_seed": invalid})
    maximum = Performance(150, 1090, (1.1, 2.2, 3.3))
    y = render_performance(patch, maximum)
    assert y.shape == (96000,) and y.dtype == np.float32
    assert np.flatnonzero(y)[[0, -1]].tolist() == [150 * 48 + 1, 1990 * 48 - 1]
    short = render_performance(patch, replace(maximum, hold_ms=760))
    assert np.flatnonzero(short)[-1] == 1660 * 48 - 1
    for voice in range(3):
        phases = list(maximum.phases)
        phases[voice] = 0.0
        assert not np.array_equal(
            render_performance(default_patch(3), maximum),
            render_performance(default_patch(3), replace(maximum, phases=tuple(phases))),
        )


def test_shared_performance_blind_actor_cache_and_export(tmp_path):
    patch = Patch(notes_cents=(6840,))
    observed = []

    class Controller:
        def decide(self, obs):
            observed.append(obs)
            return Submit(0) if obs.patch == patch else Propose(patch, 0)

    cases = tuple(
        EpisodeSpec(f"case-{i}", patch, performance_seed=seed)
        for i, seed in enumerate((31, 32, None, 31))
    )
    result = evaluate(cases, [ActorSpec("test", Controller), builtin_actor_spec("fixed")])
    assert len(observed) == 8
    assert len({row["audio_sha256"] for row in result.targets}) == 3
    for i, ep in enumerate(cases):
        seed = ep.performance_seed
        obs, changed = observed[2 * i : 2 * i + 2]
        assert not hasattr(obs, "performance_seed") and not hasattr(obs, "phases")
        assert obs.note_off_frame == (None if seed is not None else 48000)
        assert np.array_equal(obs.candidate_audio, render_episode(ep.initial_patch, seed))
        assert np.array_equal(changed.candidate_audio, obs.target_audio)
        assert audio_hash(obs.target_audio) == audio_hash(render_episode(patch, seed))
    save_result(result, tmp_path / "saved")
    verify_replay(load_result(tmp_path / "saved"))


def test_variable_cli_replay_and_bound_resume(tmp_path):
    output = tmp_path / "case"
    cmd = ["run", "--output", str(output)]
    assert (
        main([*cmd, "--task", "sound-match-v1", "--actor", "fixed", "--performance-seed", "0"]) == 0
    )
    assert main(["summarize", str(output), "--verify-replay"]) == 0
    assert main([*cmd, "--resume", "--performance-seed", "1"]) == 2
    assert durable.read_bundle(output).complete
    assert main([*cmd, "--performance-seed", "1", "--output", str(tmp_path / "pitch")]) == 2

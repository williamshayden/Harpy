"""Prepare lossless-scale PCM16 audition copies from frozen runner evidence."""

import argparse
import json
import wave
from pathlib import Path

import numpy as np

from harpy._serialization import sha256_file
from harpy.tasks.sound_match import load_result
from harpy.tasks.sound_match.performance import performance_for, render_episode
from harpy.tasks.sound_match.results import audio_hash
from research.sound_matching.v21.study import HERE, load_cases

METHODS = {
    "iterative": ("learned", "Learned editor"),
    "dsp": ("dsp", "Signal processing"),
    "hybrid-refine": ("hybrid", "Hybrid"),
}


def write_clip(folder, patch, digest, seed):
    samples = render_episode(patch, seed)
    if audio_hash(samples) != digest or abs(samples).max() >= 1:
        raise ValueError("Clip differs from evidence or clips")
    path = folder / (digest + ".wav")
    pcm = np.rint(samples.astype(float) * 32768).clip(-32768, 32767).astype("<i2")
    if not path.exists():
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, 48000, 0, "NONE", ""))
            f.writeframes(pcm.tobytes())
    with wave.open(str(path), "rb") as f:
        if f.readframes(96000) != pcm.tobytes():
            raise ValueError("Export mismatch")
    return dict(wav=path.name, sha256=sha256_file(path), patch=patch.to_dict())


def example(path, folder):
    saved = load_result(path)
    (e,) = saved.episodes
    records = {r.actor_name: r for r in saved.records}
    trajectories = []
    for method, (key, label) in METHODS.items():
        r = records[method]
        if r.status != "submitted" or r.metrics["invalid_actions"]:
            raise ValueError(method)
        steps = []
        for i, c in enumerate(r.candidates):
            stage = "start" if i == 0 else "guess" if i == 1 else "edit"
            if i == len(r.candidates) - 1:
                stage = "final"
            steps.append(
                dict(
                    **write_clip(folder, c.patch, c.audio_sha256, e.performance_seed),
                    evaluation=c.evaluation,
                    stage=stage,
                    distance=c.distance,
                    pitch_error_cents=list(c.pitch_error_cents),
                    level_error_db=c.objective["level_error_db"],
                )
            )
        trajectories.append(dict(id=key, label=label, steps=steps))
    patch = e.target_patch
    title = patch.waveform.capitalize() + (" note" if e.voice_count == 1 else " chord")
    note = f"The target uses a {patch.attack_ms} ms attack and a {patch.release_ms} ms release."
    return dict(
        id=e.episode_id,
        title=title,
        note=note,
        target=write_clip(folder, patch, r.target_audio_sha256, e.performance_seed),
        **(
            {"performance": performance_for(e.performance_seed).to_dict()}
            if e.performance_seed is not None
            else {}
        ),
        trajectories=trajectories,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    args.output.mkdir()
    if args.development:
        paths = sorted(p.parent for p in args.run.glob("*/complete.json"))
        scope = "Development recordings. These examples do not establish release quality."
    else:
        cases = load_cases(HERE / "membership.json")
        paths = [args.run / i for i in cases["demo"]]
        scope = "Eight examples chosen before evaluation, one note and one chord per waveform."
    if not paths:
        raise ValueError("Empty export")
    data = {
        "schema": "harpy-demo/1",
        "selection": scope,
        "provenance": "harPY 2.1 release candidate. Saved runs with one shared synth, "
        "original relative levels and 32 evaluations per method.",
        "cases": [example(p, args.output) for p in paths],
    }
    if args.report:
        report = json.loads(args.report.read_bytes())
        if (
            args.development
            or report["failures"]
            or not report["replayed"]
            or report["freeze"] != sha256_file(args.run / "freeze.json")
        ):
            raise ValueError("Qualification mismatch")
        scores = report["groups"]["reconstruction"]
        methods = {
            **METHODS,
            "inverse": ("inverse", "First guess"),
            "inverse-refine": ("search", "Model + search"),
            "iterative-open-loop": ("open-loop", "Editor without feedback"),
        }
        data["results"] = dict(
            scope="144 unseen full reconstructions, split evenly between notes and chords.",
            note="Means for seed 0. Lower spectral distance indicates a closer measured spectrum. "
            "Pitch and level show absolute errors per target.",
            rows=[
                dict(
                    id=i,
                    label=label,
                    n=scores[name]["n"],
                    distance=scores[name]["distance"],
                    pitch_error_cents=scores[name]["pitch"],
                    level_error_db=scores[name]["level"],
                )
                for name, (i, label) in methods.items()
            ],
        )
    (args.output / "index.json").write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()

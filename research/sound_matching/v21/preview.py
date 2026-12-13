"""Record all actual actor edits on the eight preselected development examples."""

import argparse
import json
from pathlib import Path

from harpy.tasks.sound_match import (
    EpisodeSpec,
    builtin_actor_spec,
    evaluate,
    load_result,
    reference_actor_spec,
    save_result,
    verify_replay,
)
from research.sound_matching.v21.study import HERE


def main():
    import torch

    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--editor", type=Path)
    parser.add_argument("--variable", action="store_true")
    args = parser.parse_args()
    args.output.mkdir()
    file = "variable.json" if args.variable else "episodes.json"
    cases = json.loads((HERE.parent / "v21_development" / file).read_text())["episodes"]
    actors = [
        reference_actor_spec("iterative", args.editor),
        builtin_actor_spec("dsp", variable=args.variable),
        reference_actor_spec("hybrid-refine", variable=args.variable),
    ]
    seen = set()
    for row in cases:
        case = EpisodeSpec.from_dict(row)
        key = case.target_patch.waveform, case.voice_count
        if key in seen:
            continue
        seen.add(key)
        path = args.output / case.episode_id
        save_result(evaluate((case,), actors), path)
        verify_replay(load_result(path))
        print(case.episode_id, flush=True)
    if len(seen) != 8:
        raise ValueError("Expected a single note and chord per waveform")


if __name__ == "__main__":
    main()

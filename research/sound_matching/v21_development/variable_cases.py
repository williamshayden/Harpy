"""Fresh development controls with unlabelled performance for the variable task."""

import json
import random
from pathlib import Path

from harpy._serialization import canonical_json_bytes, sha256_file
from harpy.tasks.sound_match.models import EpisodeSpec
from research.sound_matching.v21_development.cases import draw

SEED = 2026121212
HERE = Path(__file__).parent


def generate():
    extra = []
    for name in ("episodes.json", "stress.json"):
        for document in json.loads((HERE / name).read_bytes())["episodes"]:
            e = EpisodeSpec.from_dict(document)
            extra.extend((e.initial_patch, e.target_patch))
    episodes = draw(seed=SEED, extra=extra)
    rng = random.Random(SEED + 100)
    result = []
    for episode in episodes:
        row = episode.to_dict()
        row["episode_id"] = row["episode_id"].replace("dev-", "variable-")
        row["performance_seed"] = rng.randrange(2**63)
        result.append(row)
    return {"episodes": result}


if __name__ == "__main__":
    out = HERE / "variable.json"
    generated = generate()
    with out.open("xb") as stream:
        stream.write(canonical_json_bytes(generated))
    print(sha256_file(out))

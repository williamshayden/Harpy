"""Replay saved neighbor order relative to the incumbent, without new actor runs."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from harpy._serialization import sha256_file
from harpy.tasks.sound_match.actors import PatternSearchActor
from harpy.tasks.sound_match.models import Propose
from harpy.tasks.sound_match.patch import PATCH_FIELDS, Patch


def rank(candidate, target_rms):
    m = candidate["objective"]
    if target_rms is None:
        return m["distance"]
    # RMS over equal-length RMS bins equals waveform RMS. For envelope vectors
    # u,v, normalized squared distance is (||u-v||² - (||u||-||v||)²)/||u||||v||.
    rms = target_rms * 10 ** (m["level_error_db"] / 20)
    delta = (m["envelope_rmse"] ** 2 - (target_rms - rms) ** 2) / (target_rms * rms)
    return m["distance"] + abs(m["level_error_db"]) / 6 + 2 * math.sqrt(max(0, delta))


class Replay(PatternSearchActor):
    def _observe(self, obs):
        # Update the incumbent outside this method. The original decide() still
        # generates every ordinary neighbor, including queue resets and step cuts.
        return None


def inspect(path, method, episode):
    manifest = path / "manifest.json"
    if (
        sha256_file(manifest)
        != json.loads((path / "complete.json").read_bytes())["manifest_sha256"]
    ):
        raise ValueError(path)
    doc = json.loads(manifest.read_bytes())
    for item in doc["files"]:
        if sha256_file(path / item["path"]) != item["sha256"]:
            raise ValueError(path)
    record = json.loads((path / "records.jsonl").read_bytes())
    ledger = record["ledger"]
    case = doc["episodes"][0]
    limit = int(method) if method.isnumeric() else 32
    actor = {"baseline": "fft-inverse-refine-0", "rank": "dynamics-rank"}.get(
        method, "inverse-refine-0"
    )
    if (
        ledger[-1]["action"] != "submit"
        or record["status"] != "submitted"
        or record["actor_name"] != actor
        or case != dict(episode, render_budget=limit, decision_budget=2 * limit)
        or record["metrics"]["invalid_actions"]
        or case["editable_fields"] != list(PATCH_FIELDS)
        or ledger[0]["model_calls"] != 1
    ):
        raise ValueError(path)
    target_rms = None
    if method == "rank":
        wav = np.fromfile(path / "audio/target-0000.wav", dtype="<f4", offset=56)
        if wav.size != 96000:
            raise ValueError(path)
        target_rms = math.sqrt(float(np.mean(wav.astype(np.float64) ** 2)))
    search = Replay()
    start = record["initial"]
    search.best_patch = Patch.from_dict(start["patch"])
    previous = search.best_patch
    search.best_distance = rank(start, target_rms)
    search.seen.add(search.best_patch)
    learned = ledger[0]["candidate"]["patch"]
    moves, novel = Counter(), Counter()
    restores = resets = 0
    for index, step in enumerate(ledger[:-1]):
        sample = step["candidate"]
        patch = Patch.from_dict(sample["patch"])
        if step["proposal"] != sample["patch"]:
            raise ValueError(path)
        if index:
            changed = [
                k for k in PATCH_FIELDS if getattr(patch, k) != getattr(search.best_patch, k)
            ]
            if not changed:
                if index != len(ledger) - 2 or sample["evaluation"] != case["render_budget"]:
                    raise ValueError(f"Unexpected restoration {path}")
                restores += 1
            else:
                expected = search.decide(
                    SimpleNamespace(patch=previous, editable_fields=PATCH_FIELDS)
                )
                if not isinstance(expected, Propose) or expected.patch != patch:
                    raise ValueError(f"Queue replay mismatch {path} at {index}")
                (field,) = changed
                moves[field] += 1
                if sample["patch"][field] not in (start["patch"][field], learned[field]):
                    novel[field] += 1
        score = rank(sample, target_rms)
        if score < search.best_distance:
            resets += int(index > 0 and bool(search.queue))
            search.best_patch, search.best_distance = patch, score
        previous = patch
    if previous != search.best_patch:
        raise ValueError(f"Final submission is not incumbent in {path}")
    return moves, novel, restores, resets


def summary(root, method, count):
    cases = json.loads((root / "episodes.json").read_bytes())["episodes"]
    if len(cases) != count:
        raise ValueError(root)
    rows = [inspect(root / e["episode_id"] / method, method, e) for e in cases]
    return {
        "cases": count,
        "cases_sha256": sha256_file(root / "episodes.json"),
        "restorations": sum(r[2] for r in rows),
        "improvements_with_neighbors_pending": sum(r[3] for r in rows),
        "runs_with_trial": {k: sum(k in r[0] for r in rows) for k in PATCH_FIELDS},
        "trials": {k: sum(r[0][k] for r in rows) for k in PATCH_FIELDS},
        "trials_reusing_initial_or_learned_values": {
            k: sum(r[0][k] - r[1][k] for r in rows) for k in PATCH_FIELDS
        },
        "missed_runs": [
            [e["episode_id"], k]
            for e, r in zip(cases, rows, strict=True)
            for k in PATCH_FIELDS
            if k in r[0] and k not in r[1]
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dynamics", type=Path)
    parser.add_argument("budget", type=Path)
    args = parser.parse_args()
    report = {k: summary(args.dynamics, k, 48) for k in ("baseline", "rank")}
    report.update({k: summary(args.budget, k, 24) for k in ("32", "128")})
    print(json.dumps(report, indent=2))

"""Compute prespecified paired results on strictly verified v2.1 cases."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from harpy._serialization import sha256_file
from harpy.tasks.sound_match import EpisodeSpec, load_result
from harpy.tasks.sound_match.models import _plain
from harpy.tasks.sound_match.results import _wav_header, _wav_payload_hash
from research.sound_matching.v21.study import HERE, MEMBERSHIP, load_cases


def envelope(path, digest):
    wav = path.read_bytes()
    if _wav_payload_hash(wav) != digest:
        raise ValueError("Unverified listening export")
    bins = np.frombuffer(wav, dtype="<f4", offset=len(_wav_header())).astype(float).reshape(-1, 480)
    env = np.sqrt(np.mean(bins**2, axis=1))
    return env / np.linalg.norm(env)


def paired(rows, actor, control):
    groups = defaultdict(list)
    for item in rows:
        a, b = (item["results"][x]["distance"] for x in (actor, control))
        groups[item["wave"], item["voices"]].append(a - b)
    rng = np.random.default_rng(2026121207)
    draws = sum(rng.choice(v, size=(10000, len(v))).sum(axis=1) for v in groups.values()) / len(
        rows
    )
    diffs = [d for g in groups.values() for d in g]
    return {
        "actor": actor,
        "control": control,
        "mean_change": mean(diffs),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "better": sum(x < 0 for x in diffs),
        "tied": diffs.count(0),
        "worse": sum(x > 0 for x in diffs),
    }


def summarize(rows, name):
    data = [r["results"][name] for r in rows]
    measurements = {
        k: mean(v[k] for v in data)
        for k in ("distance", "pitch", "level", "shape", "evaluations", "model_calls", "seconds")
    }
    order = sorted(rows, key=lambda r: r["results"][name]["distance"])
    return dict(
        **measurements,
        n=len(data),
        median=median(v["distance"] for v in data),
        worst=order[-1]["id"],
        lower_median=order[(len(rows) - 1) // 2]["id"],
        within_5c=sum(v["max_cents"] <= 5 for v in data) / len(data),
        exact=sum(v["exact_audio"] for v in data),
    )


def analyze(rows, names):
    groups = {"reconstruction": [r for r in rows if r["task"] == "all"]}
    main = groups["reconstruction"]
    for n in (1, 3):
        groups[str(n)] = [r for r in main if r["voices"] == n]
    for wave in ("saw", "triangle", "sine", "square"):
        groups[wave] = [r for r in main if r["wave"] == wave]
    for mask in ("pitch", "envelope", "brightness"):
        groups[mask] = [r for r in rows if r["task"] == mask]
    summary = {g: {a: summarize(rs, a) for a in names} for g, rs in groups.items()}
    feedback = [paired(main, "iterative", base) for base in ("inverse", "iterative-open-loop")]
    gate = {r["control"]: r["ci95"][1] < 0 for r in feedback}
    for g in ("1", "3", "saw", "triangle", "sine", "square", "pitch", "envelope", "brightness"):
        threshold = 0.75 if g in ("1", "3") else 1.0
        gate[g] = (
            summary[g]["hybrid-refine"]["distance"]
            <= threshold * summary[g]["inverse-refine"]["distance"]
        )
    rec = summary["reconstruction"]["hybrid-refine"]
    gate.update(
        pitch_accuracy=rec["within_5c"] >= 0.95, level=rec["level"] < 1, shape=rec["shape"] < 0.1
    )
    intervals = {g: paired(rs, "hybrid-refine", "inverse-refine") for g, rs in groups.items()}
    secondary = [
        paired(main, f"iterative-{s}", control)
        for s in (1, 2)
        for control in ("inverse", f"iterative-open-loop-{s}")
    ]
    return {
        "groups": summary,
        "feedback": feedback,
        "hybrid": intervals,
        "numeric_gates": gate,
        "secondary": secondary,
    }


def report(output: Path, membership: Path):
    freeze = output / "freeze.json"
    plan = json.loads(freeze.read_bytes())
    receipt = json.loads((output / "replay.json").read_bytes())
    data = load_cases(membership)
    if (
        plan["membership"] != MEMBERSHIP
        or plan["report"] != sha256_file(Path(__file__))
        or plan["criteria"] != sha256_file(HERE / "PROTOCOL.md")
        or receipt["freeze"] != sha256_file(freeze)
    ):
        raise ValueError("Freeze changed")
    names = [v["name"] for v in plan["actors"]]
    failures = []
    rows = []
    for row in data["rows"]:
        e = EpisodeSpec.from_dict(row["episode"])
        path = output / e.episode_id
        if sha256_file(path / "complete.json") != receipt["cases"][e.episode_id]:
            raise ValueError("Missing verified receipt")
        bundle = load_result(path)
        if (
            bundle.episodes != (e,)
            or _plain(bundle.actors) != plan["actors"]
            or _plain(bundle.source) != plan["source"]
            or len(bundle.records) != len(names)
        ):
            raise ValueError("Unexpected case contents")
        target = envelope(path / "audio/target-0000.wav", bundle.targets[0]["audio_sha256"])
        inverse = bundle.records[names.index("inverse")].submitted_candidate
        result = {}
        for i, record in enumerate(bundle.records):
            c = record.submitted_candidate
            if (
                c is None
                or record.status != "submitted"
                or record.metrics["invalid_actions"]
                or record.metrics["evaluations"] > e.render_budget
                or len(record.ledger) > e.decision_budget
            ):
                failures.append([e.episode_id, record.actor_name, record.status])
                continue
            if record.actor_name.startswith("iterative") and (
                inverse is None
                or len(record.candidates) < 2
                or record.candidates[1].audio_sha256 != inverse.audio_sha256
            ):
                failures.append([e.episode_id, record.actor_name, "wrong first guess"])
            env = envelope(path / f"audio/submitted-{i:04d}.wav", c.audio_sha256)
            m = record.metrics
            result[record.actor_name] = dict(
                distance=c.distance,
                pitch=mean(c.pitch_error_cents),
                max_cents=max(c.pitch_error_cents),
                level=abs(c.objective["level_error_db"]),
                shape=float(np.linalg.norm(target - env)),
                exact_audio=c.audio_sha256 == record.target_audio_sha256,
                evaluations=m["evaluations"],
                model_calls=m["model_calls"],
                seconds=record.elapsed_seconds,
            )
        rows.append(
            dict(
                id=e.episode_id, results=result, **{k: v for k, v in row.items() if k != "episode"}
            )
        )
    stats = analyze(rows, names) if not failures else {}
    return dict(
        membership=MEMBERSHIP,
        freeze=receipt["freeze"],
        replayed=True,
        failures=failures,
        counts={"episodes": len(rows), "actors": len(names)},
        **stats,
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    result = report(parser.parse_args().output, HERE / "membership.json")
    print(json.dumps(result, allow_nan=False, indent=2))

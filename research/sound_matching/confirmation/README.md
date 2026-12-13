# What changed when the first proposal used FFT pitches?

The two actors used the same seed-0 inverse model and the same local refinement.
Only the first proposal's notes could differ. Each had 32 candidate evaluations,
including the starting patch, and 64 decisions. The [protocol](PROTOCOL.md) and
[48 cases](episodes.json) were fixed locally before evaluation. This cohort
is now consumed. Reserve new cases for any further development or comparison.

| Mean submitted measure | 12 singles, original → hybrid | 36 triads, original → hybrid |
| --- | ---: | ---: |
| Spectral distance | 1.031 → 0.613 | 1.431 → 0.790 |
| Absolute pitch error per voice, cents | 220.75 → 0 | 337.81 → 0 |
| Absolute level error, dB | 1.548 → 1.281 | 4.133 → 3.421 |
| Envelope RMSE | 0.01352 → 0.01262 | 0.01838 → 0.01674 |
| Candidate evaluations | 32.00 → 31.83 | 31.97 → 31.97 |

Spectral distance improved on 47 cases and tied on one. The hybrid got all
notes exactly right on all 48 cases. None of its 48 submitted clips matched the
target waveform exactly. Level error rose on 14 and envelope error rose on nine.
On `square-augmented-2`, absolute level error grew from 0.63 to 4.83 dB.
This comparison covers simultaneous, sustained sounds from one synthesizer.
It offers no listening preference or external-recording result.

All 96 runs submitted with one model call each, zero invalid actions and
successful strict replay. [Results](results.json) include per-case identities,
diagnostics, costs and regressions. Paired changes subtract original from hybrid.
The 84.57 seconds of wall time include exports with eight CPU workers. Per-case
times vary with system load and cache reuse.

## Reproduce the comparison

Use Python 3.12 from the repository root with the `learn` extra installed and
the [published study archive](https://github.com/williamshayden/Harpy/releases/tag/v2.0.0)
extracted. Set `EVIDENCE_ROOT` to the directory containing `models/seed0`.
A new temporary directory keeps all exclusion files, patches, WAVs and logs
outside the repository.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OUT=$(mktemp -d)
python - <<'PY'
import os
from pathlib import Path
from harpy._serialization import canonical_json_bytes
from research.sound_matching.budget_probe.evaluate import draw as budget
from research.sound_matching.pitch_probe.evaluate import draw as pitch

for name, cases in (("budget", budget()), ("pitch", pitch()[0])):
    with (Path(os.environ["OUT"]) / f"{name}.json").open("xb") as f:
        f.write(canonical_json_bytes({"episodes": [e.to_dict() for e in cases]}))
PY
python -m research.sound_matching.confirmation.evaluate \
  --seed0 "$EVIDENCE_ROOT/models/seed0" --budget "$OUT/budget.json" \
  --pitch "$OUT/pitch.json" --output "$OUT/run"
python -m research.sound_matching.confirmation.report "$OUT/run" --replay > "$OUT/results.json"
```

The comparison checks both exclusion file hashes and the actor and model
identities. The report checks the new case hash, voicings, pair membership
and initial proposals. Find each target and submission under
`$OUT/run/<case>/<actor>/audio/`. Use the saved sample payloads for listening.

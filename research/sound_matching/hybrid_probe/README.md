# Pitch initialization in full patch reconstruction

## Exploratory protocol fixed before running the hybrid (2026-12-12)

Use all 24 [budget diagnostic](../budget_probe/evaluate.py) cases with
`episodes.json` SHA-256
`0630aa5385d9863db768a4e9b2f82f09627a0c57db9d555d46fea387f84b2d4d`.
These 12 single notes and 12 triads were drawn for a separate experiment.
This follow-up reuses that cohort and is exploratory. It does not create
another independent test. All controls remain editable.

Use the same seed-0 inverse model, 32 evaluations and 64 decisions as the
budget diagnostic's 32-evaluation baseline. Change only the pitches on the
first learned proposal. From the public target audio before note-off, use a
Hann window, eightfold zero padding and a three-point quadratic interpolation
of each local FFT magnitude peak. Rank by magnitude and take the strongest
one or three distinct legal pitches, rounded to cents. If too few are
available, keep the learned pitches. Use no target labels, chord templates
or harmonic filtering. Continue with the original pattern search.

Report the paired mean spectral distances, mean absolute pitch errors
(mean across sorted notes within each case), exact pitch sets, evaluation
counts and win/tie/loss counts for both metrics, separately for the two
cohorts. Keep every case. Do not choose parameters or a winning model based
on these results. Exact pitch alone cannot establish sound quality.

## Results

Mean spectral distance fell from 1.393 to 0.834 across these 24 cases.
The hybrid improved both pitch and spectral distance on 22 cases and tied
on two. Each method used 766 candidate evaluations in total.

| Full patch reconstruction | Mean spectral distance | Mean absolute error (cents) | Exact final pitch sets |
| --- | ---: | ---: | ---: |
| Single note, inverse + search | 0.992 | 120.08 | 0/12 |
| Single note, hybrid | 0.590 | 0 | 12/12 |
| Triad, inverse + search | 1.793 | 422.42 | 0/12 |
| Triad, hybrid | 1.077 | 22.31 | 10/12 |

After the comparison, we checked the first proposals in the [saved results](results.json).
The hybrid initially found every pitch. On `chord-07` and `chord-10` the starting
patch scored better than the proposal overall, so the search continued from
the starting patch. Both final submissions reproduced the baseline audio.
Even with every pitch correct, `chord-09` scored 2.269. Its brightness setting
was 672 Hz against a target of 4,659 Hz and its gain was 10 dB higher.

## Reproduce

Use Python 3.12 on Linux/WSL with the `learn` extra. Run the
[budget comparison](../budget_probe/report.py) first. Set `BUDGET` to its
output and `STUDY` to the unpacked [v2 study archive](../README.md).
Run these commands from the source checkout with a new output directory.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m research.sound_matching.hybrid_probe.evaluate \
  --budget "$BUDGET" --seed0 "$STUDY/models/seed0" --output /tmp/harpy-hybrid
python -m research.sound_matching.hybrid_probe.report \
  --budget "$BUDGET" --hybrid /tmp/harpy-hybrid --replay
```

For each case, compare the target and submitted WAVs under
`/tmp/harpy-hybrid/<case>/audio/` with the original submission under
`$BUDGET/<case>/32/audio/`. The optional replay checks every candidate's
audio and score against the stored records.

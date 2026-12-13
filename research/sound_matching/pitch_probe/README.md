# One-note pitch diagnostic

## Protocol fixed before running the comparison (2026-12-12)

Can a pitch specialist recover the note from a two-second synthesized target
when all other synth controls are already correct? This is a development
diagnostic, separate from the frozen v2 study.

Draw 48 new targets with Python 3.12 `random.Random(20261212)`, 12 each in
the order sine, triangle, saw, square. For each case, draw the target pitch
then the starting pitch independently from 4800–7200 cents inclusive, redrawing
the start if equal. Draw brightness, attack, decay, sustain, release and gain
in that order. All draws are uniform integer samples over the full legal
range. Share those settings between start and target. Reject duplicates and
overlaps with any of the 2,688 existing calibration, training, validation and
test targets by structural patch hash or rendered audio hash.

Run pitch-probe, pattern-search and the published seed-0 inverse model plus
pattern search on these same cases. Allow 32 evaluations and 64 decisions
per run, including the initial evaluation. Only pitch can change.

Count exact pitch submissions out of 48. Report mean, median and maximum
absolute pitch error in cents, mean spectral distance and mean evaluations.
Retain failure counts and use only submitted cases for pitch and distance
averages. Report exact counts by waveform. A perfect pitch here says nothing
about recovering unknown synth settings or matching chords. No listening
threshold or perceptual success rate is defined.

## Results

The [FFT pitch estimator](actor.py) recovered all 48 notes. Its submitted
WAVs matched their targets byte for byte. The inverse model followed by
search missed three sawtooth notes. All three methods had a median absolute
error of zero, which hides the size of the misses.

| Method | Exact pitch | Mean absolute error (cents) | Largest error (cents) | Mean spectral distance | Mean evaluations |
| --- | ---: | ---: | ---: | ---: | ---: |
| FFT pitch estimate | 48/48 | 0 | 0 | 0 | 2 |
| Inverse + search, seed 0 | 45/48 | 54.25 | 1,200 | 0.114 | 16.75 |
| Pattern search | 33/48 | 330.06 | 2,165 | 0.609 | 17 |

For example, on `pitch-32`, the largest inverse-model miss, the final note
was one octave below the target. Pattern search alone was 702 cents flat.
The FFT estimate found the target in one edit.

All 144 runs submitted without errors, truncations or invalid actions.
The [results file](results.json) includes per-waveform counts and the run
hashes. The specialist is a research actor. It leaves the starting patch
unchanged for other tasks. The published package and models are unchanged.

## Reproduce

Use Python 3.12 on Linux/WSL with the `learn` extra installed. From the
repository root, set `STUDY` to the unpacked [v2 study archive](../README.md)
and choose a new output directory. The driver checks the original seed-0
model manifest before loading weights.

```bash
python -m research.sound_matching.pitch_probe.evaluate \
  --seed0 "$STUDY/models/seed0" --output /tmp/harpy-pitch-run
harpy summarize /tmp/harpy-pitch-run/bundle --verify-replay
```

The output contains the exact draws, protocol and source hashes, a durable
bundle with the paired WAVs and editable patches, and a JSON summary. See the
[audio inspection example](../../../docs/v2-getting-started.md) for reading
the bundle. Run-specific timing changes the completion hash on each run.

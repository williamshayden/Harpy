# Matcher development panels

Read the [method and limitations](../../../docs/v2-matchers.md) before interpreting
these measurements. All cases here have been used. Reserve new memberships
for qualification. No learned weights are fitted on these panels.

## Cases

The checked-in case files are sufficient to repeat the comparisons.

- [Fixed](episodes.json) uses RNG seed 2026121205. It crosses three gain ranges,
  three envelope-duration bands, four waveforms and two voice counts. The
  duration bands vary attack, decay and release together. Hold stays fixed
  at one second. Sustain is independent. Nominal decay is canonicalized when
  sustain is 0 dB because decay then has no audible effect.
- [Stress](stress.json) uses seed 2026121206. The lower pair of a close chord
  is 7–58 cents apart. Octave chords include both the bass and its exact
  octave with an off-grid note between them. This panel did not select the
  ranking.
- [Variable](variable.json) uses seed 2026121212 for new patches and RNG
  seed 2026121312 for the 72 performance seeds. The assigned onset, hold and
  oscillator phases repeat across each target and its candidate auditions.
  The first 16 cases informed the measured filter correction.

Generation in [cases.py](cases.py) excludes the 2,688 prior study targets and
all initial and target patches in the budget, pitch, confirmation and dynamics
diagnostics, by structural hash and by the rendered fixed-synth audio hash.
Stress additionally excludes the fixed panel. The variable draw excludes both
fixed and stress panels under the same canonical rendering for identity.
Generating memberships again requires the earlier local episode files under
`runs/v2-20261212`. Re-running the actors uses the checked-in memberships.

## Reproduce

Run from the checkout root on Linux with Python 3.12, CPU inference and the
`learn` extra. Each output directory must be new. The packaged seed-0 reference
artifact is checked by hash. An alternative is the published study archive's
`models/seed0` directory.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT=$(mktemp -d)
MODEL=src/harpy/tasks/sound_match/reference
M=research.sound_matching.v21_development
python -m "$M.evaluate" --seed0 "$MODEL" --output "$OUT/dev"
python -m "$M.report" "$OUT/dev" --replay > "$OUT/results.json"
python -m "$M.evaluate" --seed0 "$MODEL" --output "$OUT/ladder" --ladder
python -m "$M.report" "$OUT/ladder" --replay > "$OUT/ladder.json"
python -m "$M.variable" --seed0 "$MODEL" --output "$OUT/variable"
python -m "$M.independent" --seed0 "$MODEL" --output "$OUT/independent"
```

## What the reports cover

The [development comparison](results.json) contains 576 trajectories, six
methods on 96 cases. Three hybrid ranks use the same proposal algorithm and
retain the original objective for evaluation. Select the lowest mean submitted
spectral distance across the ordinary 72 and prefer the original spectral
ranking on ties. All three tied. The [budget comparison](ladder.json) contains
72 additional real runs with fresh controllers and twice as many decisions
as evaluations. Each ceiling has eight ordinary cases covering every waveform
and voice count, plus four stress cases. The stored reports check completed
bundle inventories, costs and matched membership. They record `replayed: false`.
The example adds a full synthesis replay when regenerating them.

The [variable comparison](variable-results.json) contains 216 trajectories.
The three methods are the original inverse model, DSP and the selected hybrid.
Each method sees the same target and initial patch. A further
[independent-phase check](independent-results.json) changes only the candidate
phases on that panel, leaving the target audio unchanged. The check uses
the ordinary bounded decision loop and a separate renderer adapter with no
candidate cache. Every comparison includes one reference using the target patch
under the candidate phases. The actor never receives this evaluator-only
reference. Its score quantifies an attainable residual. An actor can score
lower than the reference. The adapter saves its own records and WAVs outside
the standard CLI bundle format.

The fixed reports retain the package hashes from before variable-performance
support was added. Reproduction with later source revisions records new
source hashes. Timings include concurrent CPU load. Per-episode times cover
the runner's decision loop. Wall times include setup inside the worker pool
and file export.

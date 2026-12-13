# Does hearing an edit help?

Start with a two-second synth clip and a set of knobs. A trained network
guesses the settings, then a second model decides which knob to move. A
separately trained control gets the same first guess and remembers its edits
but never hears their results. The difference between those two editors is
the main question in the [2.1 experiment](../research/sound_matching/v21/PROTOCOL.md).

## Try the experiment

Use Python 3.12 on Linux or WSL. From this checkout, run the following.

```bash
python -m pip install '.[learn]'
harpy evaluate --task sound-match-v1 --suite chord-smoke --performance-seed 571 \
  --actor inverse --actor iterative --actor iterative-open-loop \
  --actor inverse-refine --actor dsp --actor hybrid-refine --output runs/compare
harpy summarize runs/compare --verify-replay
```

Use a fresh output directory each time. To resume an interrupted run,
use `harpy evaluate --output runs/compare --resume`. Keep the same code,
weights and runtime. The [listening guide](v2-getting-started.md) explains
where to find the recordings and patch files. A base install can run
`--actor dsp` on its own without Torch.

| Actor | What makes the decisions? |
| --- | --- |
| `inverse` | One neural prediction |
| `iterative` | The same prediction followed by a learned editor that listens after each change |
| `iterative-open-loop` | A matched editor that keeps hearing the original starting patch |
| `inverse-refine` | The original inverse network followed by pattern search |
| `dsp` | Measurements of pitch, timbre, level and envelope followed by metered corrections |
| `hybrid-refine` | Signal analysis, a learned timbre and gain proposal, then corrections and search |

Each method gets up to 32 auditions, including the starting patch. The
[editor](v2-iterative.md) learns the measured change in spectral distance
from a single legal edit. It has no explicit pitch reader. The
[analytical methods](v2-matchers.md) know the oscillator and filter design.
They can recover a patch without demonstrating that a neural network has
learned to do so.

## Why timing matters

The published synth always started at sample zero with the same oscillator
phase and a one-second hold. With `--performance-seed`, the evaluator draws
onset between 0 and 150 ms, hold duration between 760 and 1,090 ms, and
a separate phase for each voice over a full cycle. The public observation
omits the random seed and reports an unknown note-off. The runner saves the
seed for replay and uses a separate waveform cache entry for each performance.
The CLI increments the supplied seed by suite index, modulo 2⁶³. Omit it
to reproduce the original fixed schedule.

Timing and phase stay the same across auditions of a given target. That
makes the exact target sound attainable. It also lets a signal-processing
method compare two responses to the same excitation. A matching audio hash
can hide different settings, for example when sustain at 0 dB makes decay
unobservable. These tests say little about matching a recording with noise,
room reverberation, nonuniform note timing or an unfamiliar instrument.

## What counts as evidence

The [December investigation](v2-december-audit.md) found cases where a
fifth scored closer than a semitone. A [transport-distance check](../research/sound_matching/score_research/README.md)
corrected that ordering on the twelve reused chords, but discarded level and
time. We retained the original objective to compare methods and report pitch,
level, envelope, cost and individual regressions separately.

The [confirmation set](../research/sound_matching/v21/membership.json)
contains 144 full matches and 48 restricted edits. The two editors share
training trajectories, initial predictions and audition limits. The
prespecified analysis tests paired differences on the full matches, with
a separate guard for each edit type. Final acceptance also requires a
blinded owner review. The [LLM pilot](v2-llm-pilot.md) remains independent.

These tasks are useful for testing an optimizer, isolating the effect of
feedback, or studying how scoring choices affect sound design. A project
that needs MIDI transcription, commercial plug-in control or unrestricted
recording reconstruction will need a different task and validation set.

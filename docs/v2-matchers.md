# Matching a known synthesizer

Two actors can estimate a patch from two seconds of sound. Start with `dsp`
for a CPU baseline with no learned weights. `hybrid-refine` also auditions a
proposal from the [inverse model](v2-inverse.md) using the optional `learn`
extra. Both actors operate on the built-in synthesizer.

## Try a chord

```bash
harpy run --task sound-match-v1 --suite chord-smoke --episode chord-002 \
  --actor dsp --performance-seed 42 --output runs/chord-dsp
harpy summarize runs/chord-dsp --verify-replay
```

Use a new output path for each run. To compare actors on the same sounds,
install the `learn` extra and run the following.

```bash
harpy evaluate --task sound-match-v1 --suite chord-smoke --performance-seed 42 \
  --actor dsp --actor inverse --actor hybrid-refine --output runs/chord-compare
```

The [audio guide](v2-getting-started.md#run-hear-and-inspect-a-sound) shows how
to locate each target and submission in a saved bundle. Listen first for the
pitch of each voice, then for the attack, harmonic color and release. Compare
levels at the same playback gain.

## What an audition reveals

The actors receive the target audio, current audio, current patch, sample
rate, editable controls and remaining budget. Each new patch, including a
return to a previous best, costs one evaluation. The initial patch also costs
one. Every submission is a patch the actor has already heard.

1. **Pitch.** Find local maxima in the windowed spectrum and interpolate
   their frequencies to the nearest cent. Very close notes and overlapping
   harmonics can produce misleading peaks.
2. **Timbre.** Estimate waveform and filter cutoff together. The saw has a
   strong second harmonic. Square and triangle primarily differ in the
   relative strength of their odd harmonics. The hybrid also auditions the
   network's timbre and gain when it gives a distinct proposal.
3. **Dynamics.** Fit the initial attack and decay to 5 ms RMS measurements.
   Compare the target with a charged candidate. When the two carriers match,
   their amplitude ratio reveals the target's gain and envelope relative to
   the candidate controls. If that check fails, try a measured gain correction.
4. **Refinement.** When a residual remains, try a neighbor of each editable
   field in rotation. An improvement moves the search center without restarting
   at pitch. This gives late controls such as release and gain a turn. Locked
   values stay fixed.

### Timing and phase

With no performance seed, the original task uses zero oscillator phase and
a one-second hold. The phase lag of the measured fundamentals then identifies
the two-stage filter's cutoff. This depends on the known phase convention.

With `--performance-seed`, the evaluator varies onset, hold and oscillator
phases. It repeats that performance across the target and all auditions in
each case. The actors infer the gate from the measured onset and the end of
the current sound, whose release control is known. Harmonic magnitudes replace
the absolute-phase measurement. During the first 5 ms both attacks are
linear. A second-order filter recurrence on a target and a paid audition can
cancel their common excitation and recover the pole, even when the initial
oscillator phases are unknown. The actors receive no performance seed or
timing labels for that calculation.

These are strong assumptions. A shared performance, digital silence after
release, discrete controls and a known filter make exact recovery possible
in cases where recordings of two separate performances would differ.
A zero-distance result does not establish general-purpose audio matching.

For direct Python use, select the mode that corresponds to the episode.

```python
from dataclasses import replace
from harpy.tasks.sound_match.matchers import dsp_actor_spec
from harpy.tasks.sound_match.protocols import smoke_episodes
from harpy.tasks.sound_match.runner import run

episode = replace(smoke_episodes("chord-smoke")[0], performance_seed=42)
result = run(episode, dsp_actor_spec(variable=True))
print(result.records[0].metrics)
```

Use `hybrid_actor_spec(model_directory, variable=True)` for a custom inverse
artifact. Omit `variable=True` on both factories for fixed timing.

## Development evidence

These panels were used during development and are consumed. The 72 ordinary
cases cross three gain ranges, three envelope-duration ranges, four waveforms
and one or three voices. Sustain varies independently. Every pair starts
from the same independently drawn patch. The model methods use seed 0.
Exact audio means identical float32 sample hashes. Mean distance is the
original multiresolution spectral score, where lower is better.

| Fixed performance, 32-evaluation limit | Exact audio | Mean distance | Mean evaluations |
| --- | ---: | ---: | ---: |
| Inverse proposal alone | 0/72 | 2.009 | 2.00 |
| Original inverse plus pattern search | 0/72 | 1.349 | 31.81 |
| DSP | 72/72 | 0 | 3.00 |
| Hybrid | 72/72 | 0 | 3.97 |

The model supplied no accuracy advantage here. One acoustically identical
patch differed in decay time because sustain was at the peak. The original
inverse confused 10 of 18 squares with saws. The analytical proposals
resolved all 18 on this panel.

On a separate 24-chord stress panel, both DSP and hybrid recovered 19 exact
pitch sets and 12 exact clips. These included just 3 of 12 chords with
near-coincident notes, compared with 9 of 12 octave chords. Hybrid mean
distance was 0.196, versus 0.233 for DSP. A separate upper-cutoff test using
a saw chord, a 5 ms attack and a 20 ms decay estimated 11,997 Hz at a true
12,000 Hz. This small residual still fails an exact audio check.

The hybrid also tried two alternative internal rankings. One added the
Wasserstein-1 distance between normalized power spectra in log-frequency
octaves. The other added absolute level error divided by six and twice the
L2 distance between normalized 10 ms RMS envelopes. All three rankings tied
on the 72 ordinary cases. The declared tie-break kept the original score.
Stress cases were excluded from selection. See the [paired runs](../research/sound_matching/v21_development/results.json).

### What more evaluations buy

These are separate runs of the selected hybrid at each ceiling. A controller
can submit early. The eight ordinary examples cover every waveform and voice
count. The four stress chords are a small diagnostic subset.

| Candidate ceiling | Ordinary exact | Stress exact | Stress mean distance | Stress mean evaluations used |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 5/8 | 1/4 | 0.381 | 4.00 |
| 8 | 8/8 | 2/4 | 0.297 | 6.00 |
| 16 | 8/8 | 2/4 | 0.275 | 10.00 |
| 32 | 8/8 | 2/4 | 0.199 | 17.75 |
| 64 | 8/8 | 2/4 | 0.107 | 33.75 |
| 128 | 8/8 | 2/4 | 0.067 | 66.00 |

The lower mean on the hardest four examples did not produce more exact
matches beyond eight evaluations. [Budget runs](../research/sound_matching/v21_development/ladder.json)
record the actual counts, model calls, residuals and timings.

### Shared variable performance

On a [fresh 72-case development panel](../research/sound_matching/v21_development/variable-results.json)
with variable gates and oscillator phases, DSP and hybrid each recovered
71 exact clips, 72 exact pitch sets and 68 exact control patches. The one
audio miss had a 1 ms attack error. DSP used 3.72 evaluations on average
and hybrid used 4.67. The inverse proposal alone recovered zero exact clips
and had mean distance 2.190. The first 16 cases were examined while developing
the variable estimator. This is a development result.

### Independent oscillator phases

A [separate robustness check](../research/sound_matching/v21_development/independent-results.json)
reused those same 72 targets without updating either actor. Each audition
repeated the target's onset and hold, but used an independently drawn set of
oscillator phases, kept fixed within that case. The candidate with the true
target controls gives an attainable comparison under the new phases.

| Mean error against the original target | Spectral distance | Absolute level, dB | Envelope RMSE | Exact pitch sets |
| --- | ---: | ---: | ---: | ---: |
| Target controls with changed phases | 0.17945 | 0.0225 | 0.003392 | 72/72 |
| DSP | 0.18119 | 0.0422 | 0.003339 | 71/72 |
| Hybrid | 0.18130 | 0.0437 | 0.003339 | 71/72 |

Neither method nor the reference produced an identical target waveform.
Both methods recovered 17 exact control patches and used 31.93 evaluations
on average. With the true controls alone, changing phase produced a mean
spectral distance of 0.0367 for single notes and 0.3222 for chords. DSP
scored below the true-control reference on eight cases and the hybrid on
seven. Optimizing that distance can therefore favor a different patch.
This test retains the same synthesizer and note gate throughout.

See the [development guide](../research/sound_matching/v21_development/README.md)
for membership, reproduction commands and evidence limits.

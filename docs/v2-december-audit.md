# harPY v2 release and experiment audit

12 December 2026 · Python 3.12, Linux/WSL, CPU · [Published prerelease](https://github.com/williamshayden/Harpy/releases/tag/v2.0.0)

**Keep v2 experimental.** Show the published results and actual audio now. The
promising changes below are opt-in research actors. The public wheel, stable
installer, original study and scoring function are unchanged.

## Why a match can sound wrong

The [network](../src/harpy/tasks/sound_match/inverse_network.py) learns known
patch settings. It predicts active pitches in 2,401 one-cent bins, a waveform
class and six continuous controls. Its supervised loss treats different wrong
pitch bins as different labels, without a built-in measure of how far the
miss was. The [decoder](../src/harpy/tasks/sound_match/inverse_features.py)
takes the highest one or three distinct pitch predictions. Adjacent bins can
occupy two chord slots. This is a possible failure mode, not a diagnosis for
every miss.

The [spectral score](../src/harpy/tasks/sound_match/objective.py) guides checkpoint
selection and pattern search. There is no reinforcement learning reward in
this v2 comparison. Magnitude error relative to the target and log-magnitude
error are summed and averaged over three analysis windows. Pitch, level and
envelope errors are diagnostics. Two practical problems follow.

1. **Overlap can beat proximity.** In a controlled test, 3 of 12 chords scored
   better shifted by seven semitones than by one. Each chord spanned a fifth.
   A shift by that interval put one voice and its harmonics back onto an existing
   note. Matching RMS preserved all three reversals. Replacing both sides with
   sine voices removed them. In a separate test, reducing gain by 6 dB on the
   wrong chord improved the score while worsening level error in 6 of 8 eligible
   cases. [Measurements, ablations and related work](../research/sound_matching/score_research/README.md).
2. **Some controls never get a turn.** After an improvement the
   [search](../src/harpy/tasks/sound_match/actors.py) rebuilds the list from
   pitch onward. In the 48 dynamics baseline runs, it tried a pitch change in
   48, waveform in 47, brightness in 46, attack in 34, decay in 6, sustain
   in 1, release in 0 and gain in 0. These are actual local proposals after
   the initial model guess, excluding restorations. The initial guess itself
   can change all fields. Adding a dynamics penalty alone left both final
   controls at zero trials. [Queue replay](../research/sound_matching/dynamics_probe/coverage.json).

The [published study](v2-results.md) also gives six editing tasks 75% of its
headline average. A single average obscures full reconstruction errors. The
original reference check asks whether the three models beat a fixed patch on
validation. It does not require a win over search or a listener preference.

## What changed in fresh tests

Each comparison holds targets and starts fixed between methods. All use
the built-in two-second synthesizer. The model comparisons use the archived
seed-0 weights and one forward pass per run. The first patch and any return
to a previous patch count toward the evaluation budget.

| Question | Paired result | Evidence |
| --- | --- | --- |
| Does raising the ceiling help? | On 24 reconstructions, 128 vs 32 improved spectral distance in 24, but pitch improved in 5, tied in 18 and worsened in 1. Only 9 runs tried a release edit and 7 tried gain even at 128. | [Budget comparison](../research/sound_matching/budget_probe/results.json) |
| Can a pitch specialist help? | With only one pitch editable, FFT interpolation matched 48/48 targets byte for byte, versus 45/48 exact pitches from the model plus search. | [Pitch-only study](../research/sound_matching/pitch_probe/README.md) |
| Does it help when all controls can change? | Replacing only the model's first pitches with interpolated peaks at 32 evaluations improved 22 spectral scores and tied 2 on the same 24 budget cases. | [Exploratory reuse](../research/sound_matching/hybrid_probe/README.md) |
| Does the pitch result hold on fresh patches? | On 12 singles and 36 chords the new method recovered 48/48 exact pitch sets versus 1/48. Mean distance fell 40.5% on singles and 44.8% on chords. No whole waveform matched exactly. | [Independent confirmation](../research/sound_matching/confirmation/README.md) |

## Dynamics experiment

On another [48 patches](../research/sound_matching/dynamics_probe/PROTOCOL.md),
compare two changes separately and together against the FFT-based pitch method.
Every method gets 32 evaluations and 64 decisions.

- **Initialization.** Fit linear attack and decay to 5 ms RMS bins, estimate
  sustain from the held note, infer release from the silent tail, and use
  the first measured level difference for a charged gain adjustment.
- **Ranking.** Add absolute RMS level error in dB divided by six and twice the
  distance between unit-length 10 ms RMS envelopes to the search score.
  Those weights are experimental. The evaluator still reports original scores.

| Method | Level error (dB) | Shape error | Attack error (ms) | Release error (ms) | Spectral distance | Exact pitch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pitch method | 4.727 | 0.429 | 43.0 | 81.6 | 0.973 | 46/48 |
| Dynamics initialization | 0.660 | 0.041 | 3.2 | 0.0 | 0.275 | 48/48 |
| Dynamics ranking | 3.527 | 0.422 | 43.8 | 91.7 | 1.039 | 45/48 |
| Both | 0.365 | 0.033 | 1.8 | 0.0 | 0.281 | 48/48 |

All error columns are means, lower is better. Level is absolute RMS error.
Shape isolates the envelope from overall gain. All 192 runs submitted and
passed strict replay. [Code](../research/sound_matching/dynamics_probe/actor.py)
and [paired results](../research/sound_matching/dynamics_probe/results.json)
include costs and regressions.

**The better initial patch accounts for most of the gain.** Combining both
changes improved shape on all 48 and level on 46 versus the pitch method.
Compared with initialization alone, the combined method improved spectral
distance on 6, tied on 28 and worsened it on 14. All three spectral losses
relative to the pitch method replaced a target square wave with a sawtooth.

## What the clips sounded like

These are informal AI audio judgments. Each trial presented a target followed
by randomized A and B clips. Method letters were hidden until choices were
recorded. Aggregate results and some example diagnostics were already known.
Listening copies were 24 kHz PCM16, with no independent level matching. In
the dynamics pass each trio shared one gain. No human ratings were collected.

- [Pitch confirmation choices](../research/sound_matching/confirmation/audio-review.csv)
  favored the FFT version 40 times, the original 4 times, with 4 ties.
  In saw-single-2 the original landed more than an octave low. The pitch
  fix recovered the note. In sine-major-2 the new chord was still 9.28 dB
  too loud. Its sustain was about 21 dB too loud just before note-off,
  even though the release was 398 ms shorter.
- [Dynamics choices](../research/sound_matching/dynamics_probe/audio-review.csv)
  favored both changes on 16/16 short, soft trials and 14/16 long, loud trials.
  On ordinary patches the pitch baseline won 8, both changes won 6 and 2 tied.
  In short-soft-saw-chord-2 the first sound lost its quick decay. The new
  version restored it. In ordinary-square-single-2 the new version got the
  timing right but lost the square wave's hollow tone.

## Decision

Carry the direct pitch and envelope estimates into the next candidate.
First test whether a search that gives every editable field an early turn
can preserve timbre while improving dynamics. Compare initialization alone
with the combined method on unseen cases. Vary duration and gain independently,
including quiet sustained sounds and loud short transients. Split results by
waveform, note count and edit type, and run a counterbalanced human audition.

The present study couples duration and level within each group. Every note
has a known 1 s hold, deterministic synthesis and a digital silent tail.
Exact release recovery is specific to this setup. The search explicitly uses
the level and shape measures being evaluated. The apparent gains on those
measures do not establish a perceptual success rate, transfer to recordings,
or a stable release. Requalify the selected package and both distributions
after integrating any new actor.

## Reproduce the supplemental checks

The [budget report](../research/sound_matching/budget_probe/report.py) includes
commands for creating the 24 development cases. Set BUDGET to its output
directory and DYNAMICS to the four-method output directory above.

```bash
python -m research.sound_matching.objective_probe "$BUDGET/episodes.json"
python -m research.sound_matching.score_research.analyze "$BUDGET/episodes.json"
python -m research.sound_matching.dynamics_probe.coverage "$DYNAMICS" "$BUDGET"
```

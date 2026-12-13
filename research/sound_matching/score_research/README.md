# Why the fifth sometimes scored closer

**A fifth left one note and its overtones in place.** Every triad in the
[December probe](../objective_probe.json) spans exactly 700 cents. Shifting
the whole chord by 700 cents puts one outer voice exactly on the opposite
outer voice of the target. A 100-cent shift moves every voice off every
target note. The [frozen score](../../../src/harpy/tasks/sound_match/objective.py)
rewards overlap in individual frequency bins. It has no measure of how far
each note moved.

The fifth scored closer on **3 of 12** development triads. On average the
semitone still scored closer (1.307 vs 1.431). No listener rated these pairs.

## Where the ranking changed

The score averages two terms summed at each of three FFT sizes. Convergence
measures magnitude error relative to the target norm. The other term averages
absolute log-magnitude errors, so even weak resolved harmonics can contribute.
Below, each delta is the fifth minus the semitone. Negative favors the fifth.

| Triad | Wave | 100 cents | 700 cents | Δ convergence | Δ log magnitude | Δ total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 08 | Saw | 1.875 | 1.665 | −0.004 | −0.205 | −0.209 |
| 09 | Saw | 1.836 | 1.443 | −0.079 | −0.313 | −0.393 |
| 11 | Square | 2.529 | 2.494 | +0.194 | −0.230 | −0.036 |

At 512 and 2,048 samples the convergence term favored the semitone on all
12 chords. At 8,192 samples it favored the fifth on 11. The finer bins resolve
separate peaks. When peaks no longer overlap, shifting one still farther can
cost little extra. For example, two equal-norm magnitude spectra with no
overlapping bins always give convergence √2, regardless of the frequency gap.
In the three reversals, bins at or above 1 kHz, above
every fundamental, contributed −0.211, −0.311 and −0.267 to the log deltas.

Three checks help separate the causes.

- Switching all voices to sine waves in both target and candidates eliminated
  all three reversals. These three originals had the highest brightness
  cutoffs in this small sample. Waveform and cutoff effects can interact.
- Moving the shared candidate note back one semitone removed two reversals.
  Moving the opposite outer note instead removed none. Triad 09 still favored
  the larger shift even after breaking the exact overlap.
- Matching each candidate's RMS to the target preserved all three reversals.

**Gain has a separate effect.** On six of eight eligible triads, reducing the
semitone candidate by 6 dB improved the score while increasing the absolute
level error. Convergence improved in all six. For target and candidate
magnitude arrays T and C, the gain minimizing ‖T − gC‖ at one resolution
is ⟨T,C⟩ / ‖C‖². Poor overlap can push that gain below one. The log term
also matters. Level error is recorded separately and has no explicit penalty.

## What to test next

[Schwär and Müller](https://www.audiolabs-erlangen.de/content/05_fau/professor/00_mueller/03_publications/2023_SchwaerM_MultiScaleSpecLoss_IEEE-SPL.pdf)
show how windowing and compression affect frequency estimation.
[Torres, Peeters and Richard](https://arxiv.org/abs/2312.14507) measure
spectral energy displacement for harmonic estimation. Inspired by that work,
we tried one exploratory comparison using 1D Wasserstein distance on
normalized power pooled over time at 8,192 samples, excluding DC, with
frequency on a cents axis. All 12 reused triads ranked the semitone closer
(mean displacement 100.45 vs 661.18 cents). This measure loses absolute
level and timing. It cannot judge an entire patch by itself.

On new development draws, compare the frozen score, an audio-derived pitch
set distance and spectral transport with separate level and envelope errors.
Include chords without fifths, inversions, varied brightness and both shift
directions. Freeze methods and criteria before drawing fresh confirmation
cases. Keep the original study untouched.

For a blinded check, play the reference then randomized A/B candidates.
Ask separately which is closer in pitch and which better matches the whole
sound. Allow ties. Counterbalance order, hide scores and method names, and
repeat a subset. Separate level-matched pitch trials from original-level
gain trials. Report agreement and uncertainty by listener and by target.

## Reproduce

From the checkout, point `BUDGET` to the original [budget run](../budget_probe/evaluate.py).
The [analysis](analyze.py) verifies the input hash and reproduces the original
100- and 700-cent scores and eligible attenuation trials before reporting
[per-case details](results.json).

```bash
python -m research.sound_matching.score_research.analyze "$BUDGET/episodes.json"
```

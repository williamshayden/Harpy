# harPY 2.1 candidate qualification

Freeze before the first confirmation run. No candidate selection on these cases.
The December results, training and 72 development examples may inform design.
Source, actor artifacts, model IDs, protocol, membership and analysis code are
bound together in freeze.json. Preserve the original 2.0.0 study.

## Primary comparison

Seed 0 is the packaged reference. The primary learned actor starts with the
same archived inverse guess as its two controls. Require lower mean submitted
spectral distance than both inverse alone and the separately trained open-loop
editor. The upper endpoints of both 95% paired bootstrap intervals must fall
below zero. Use 10,000 replicates, resampling within waveform and voice count,
and preserve the seed. Report the other two training seeds separately.
A positive result concerns the supplied synth and controls only.

Use hybrid-refine as the recommended full reconstruction system, evaluated
against the published seed-0 inverse-refine algorithm. At each voice count
require at least 25% mean spectral improvement. Require at least 95% of targets
with every voice within five cents, mean absolute level error under 1 dB,
mean unit-normalized 10 ms envelope error under 0.10 and no waveform group
with higher mean spectral error. No worse mean spectral score in each edit
mask. Report DSP independently even if it matches or exceeds the hybrid.

## Membership and evidence

The primary test varies onset from 0 to 150 ms, hold from 760 to 1,090 ms and
oscillator phase independently per voice. Performance stream 2026121213 assigns
a different hidden seed to every case, independent of patch selection. The
target and every audition share the resulting performance. Each actor can
exploit the repeated excitation and silence in the observed clips. Independent
phase between target and audition is a separate development stress test.
The inverse controls retain the original fixed-performance training. Both
editor variants use performance stream 2026121210 for training. The initial
inverse proposal must be identical across the learned comparisons.

Seed 2026121206. 144 full reconstructions cross four waveforms, one or three
voices, three envelope bands and three independent gain bands. Each cell
has a default start and an independent random start on different targets.
48 edit guards cross waveform, voice count and pitch, envelope or brightness.
The 32 evaluation and 64 decision limits include the initial evaluation and
charged restoration. Time and call counts are descriptive. Any missing or
invalid submission, illegal edit or replay failure blocks promotion. Do not
average away failure cases. Report confidence intervals on paired differences,
including the per-voice recommended method, and retain the individual results.

The eight web examples and 24 listening IDs were drawn before outcomes.
Compare hybrid-refine with inverse-refine using randomized target/A/B trials
at original relative levels, hiding scores and identities until completion.
Require at least 17 clear wins and 20 acceptable candidate sounds, including
nine or more acceptable sounds per voice count, and no severe rendering fault.
The owner makes the final call. Record timing and device context privately.
AI review is supplemental. A failed gate needs a new candidate and fresh cases.

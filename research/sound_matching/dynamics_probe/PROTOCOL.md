# Dynamics comparison

Plan fixed before evaluation. Seed 2026121204. Compare four approaches to
reconstructing the same synthetic targets from the same independent starts.
Use the fixed FFT hybrid, dynamics initialization alone, dynamics ranking alone,
and both changes together. Each gets the seed-0 model, all controls editable,
32 evaluations including the initial patch, and 64 decisions. Rotate method
order, clear the objective cache before each run, and report actual costs.
Keep the original evaluation objective and the original target and submission
audio for every method. No tuning or reuse of this cohort.

Each regime has two independently sampled patches per waveform and voice count
(four waveforms, single tones or triads). These are deliberately different
control ranges, with a common one-second note hold.

| Regime | Attack ms | Decay ms | Sustain dB | Release ms | Gain dB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short and soft | 5–45 | 20–120 | −24 to −16 | 20–140 | −18 to −12 |
| Long and loud | 140–250 | 300–500 | −5 to 0 | 450–750 | −5 to 0 |
| Ordinary | 46–139 | 121–299 | −15 to −6 | 141–449 | −11 to −6 |

Draw legal integer controls and bass notes uniformly, brightness log-uniformly.
Use independent triad types and inversions. Draw starts from the full legal
ranges at the same voice count. Canonicalize inactive decay. Exclude by structural
and actual rendered audio hashes all other new patches, all 2,688 frozen targets,
and starts and targets from the 24 budget, 48 pitch and 48 confirmation cases.
Only use prior memberships for exclusion. Save the cases before scoring.

Joint primary outcomes are mean absolute whole-clip level error in dB and
mean envelope shape error. For shape, compute 200 non-overlapping 10 ms RMS
bins from each two-second WAV, normalize each vector to unit L2 norm, then
take the L2 distance between them. Also report raw envelope RMSE, absolute
attack and release control errors in ms, original spectral distance, mean
absolute sorted-note error in cents and exact pitch sets. Report unrounded
paired changes versus the fixed hybrid for all 48 and each regime. Keep every
regression and identify any incomplete comparison. No perceptual claims.

## Reproduce

From the repository root with Python 3.12 and the learn extra installed, use
the same exclusion files as the [confirmation](../confirmation/README.md).
Set OUT to a new working directory containing those budget.json and pitch.json
files. Set EVIDENCE_ROOT to the extracted v2 archive. Set ACTOR_SHA to the
dynamics source hash in the published run plan.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m research.sound_matching.dynamics_probe.evaluate prepare \
  --budget "$OUT/budget.json" --pitch "$OUT/pitch.json" --output "$OUT/run"
python -m research.sound_matching.dynamics_probe.evaluate run \
  --seed0 "$EVIDENCE_ROOT/models/seed0" --actor-sha "$ACTOR_SHA" --output "$OUT/run"
python -m research.sound_matching.dynamics_probe.report "$OUT/run" --replay > "$OUT/results.json"
```

# Learning to edit a synth patch

Can a model improve its next edit by hearing the patch it just proposed?
Both editors start with the same [inverse model](v2-inverse.md). One listens
after each edit. The other plans edits without hearing their results.

## Try both editors

Use Python 3.12 on Linux or WSL with the `learn` extra installed. From a
source checkout, install it with `python -m pip install '.[learn]'`. Use new
output paths for every run.

```bash
harpy evaluate --task sound-match-v1 --suite chord-smoke \
  --actor inverse --actor inverse-refine \
  --actor iterative --actor iterative-open-loop \
  --output runs/editor-comparison
harpy summarize runs/editor-comparison --verify-replay
```

This checkout includes the variable-performance training pair for optimizer
seed 0. By default, the evaluation command uses fixed timing. To test an
unfamiliar performance, repeat the evaluation with `--performance-seed 731`
and a new output directory. Both editors hear the same performance per case.

The [listening guide](v2-getting-started.md) shows how to find the target,
submitted audio and editable patch. Listen for pitch, waveform character,
level and the attack and release of each note. A lower spectral score can
coexist with a more obvious pitch error.

## What the editor learns

For each training intervention, render the current patch, take one legal
action, render the changed patch and measure the change in distance from
the target.

```text
training label = distance(target, current) − distance(target, changed)
```

The network predicts this improvement for each possible action. Only the
action actually tried contributes to the training loss. The trainer never
labels the best of a set of unseen alternatives. This is supervised regression
on one-step outcomes. The editor learns no estimate of longer-term return.
The shared inverse initializer was separately trained on patch labels.

At each decision, the model receives 128 frequency and 64 time averages of
each log spectrogram, plus 40 log RMS envelope bins per clip. The input
concatenates the target features, the comparison features, their signed
difference, the current patch and editable fields, the previous edit and the
two remaining budgets. The model gets no objective value, target patch,
evaluator pitch error, episode identifier, seed or timing labels.

- **Feedback** uses the most recent candidate audio and public patch.
- **Open loop** uses a separately fitted model. Its comparison audio stays
  fixed at the starting sound heard before the inverse proposal. It remembers
  its own planned patch. Both policies train on the same interventions, in
  the same order, with the same architecture and optimizer settings.

The [edit vocabulary](../src/harpy/tasks/sound_match/editor/core.py) has 40
slots covering pitch, waveform, brightness, ADSR and gain. The controller
excludes illegal changes, locked fields and previously visited patches.
It proposes the remaining edit with the highest predicted improvement,
or submits the current patch if no edit has positive predicted value.
The final heard patch can score worse than an earlier one.

The standard budget is 32 candidate evaluations and 64 decisions. The initial
sound costs one evaluation and the first model proposal costs another.
Subsequent proposals cost one evaluation each. The runner counts the inverse
call, every editor call and a model-directed stop. A forced submission at the
budget boundary costs no further model call. There is no hidden lookahead,
score query or automatic restoration of a better past patch.

## Training and reproducibility

```bash
harpy train iterative --profile quick --seed 0 --output runs/editor-quick
harpy evaluate --task sound-match-v1 --suite tone-smoke \
  --actor iterative=runs/editor-quick \
  --actor iterative-open-loop=runs/editor-quick \
  --output runs/editor-quick-check
harpy summarize runs/editor-quick-check --verify-replay
```

The quick profile checks training, loading and execution on two training
targets. Its scores have no benchmark interpretation. For the full training
profile, use the packaged seed-0 initializer or supply that same inverse
artifact explicitly with `--warm-start`.

```bash
harpy train iterative --profile reference --seed 0 --workers 8 \
  --output runs/editor-fixed
harpy train iterative --profile reference --seed 0 --workers 8 \
  --performance-seed 2026121210 --output runs/editor-variable
```

The reference profile uses all 504 single-note and 504 triad **full
reconstructions** from the original training split. No editing-only tasks,
validation, final tests or December diagnostic cases enter the new editor
fit. The inverse initializer retains its original validation-based selection.

Each target contributes two eight-edit trajectories. The first draws legal
actions uniformly. A six-epoch pilot fitted on those records proposes edits
for the second trajectory, with a 50% probability of a random action at each
step. Each trace includes the starting render and the common inverse proposal
before its eight measured edits. Both final policies use the resulting
16,128 transitions. Longer rollouts extend beyond the training horizon.

Fixed training preserves the original zero-phase one-second hold. In the
variable run, each target gets a reproducible onset, hold and oscillator
phases from the [performance generator](../src/harpy/tasks/sound_match/performance.py).
Onsets range from 0 to 150 ms and holds from 760 to 1,090 ms. Each voice
starts at a random phase. For training example index `i` (zero-based), the
first four bytes of SHA-256 over the UTF-8 string
`harpy-editor-performance-v1/{performance_seed}/{i}`, interpreted as an
unsigned big-endian integer, seed the performance generator.
The target, starting patch and every candidate in both traces share that
performance. The seed selects the performance, independently of the optimizer
seed. These are controlled two-second synth clips with known voice count.
Evaluation on fresh performances is necessary to test transfer.

Each final model uses a 96-unit then 64-unit multilayer perceptron, Huber
loss, AdamW, batches of 128 and 16 epochs. All three optimizer seeds (0, 1,
2) share the same seed-0 initializer and training corpus within a performance
condition. The last epoch is used throughout. Each output directory contains
both checked weight files, a copy of the initializer, a training record with
source and trajectory hashes and the final manifest. Treat incomplete
directories as failed runs.

## Interpreting a comparison

An improvement over the inverse proposal demonstrates the effect of extra
edits. To test the value of feedback, compare the two trained editors on
identical unseen starts, targets, performances and budgets. Report actual
costs, submitted distances, pitch, level and envelope errors, and individual
regressions separately for single notes and chords. Compare against ordinary
pattern search as well. A blinded human listening comparison is needed before
drawing conclusions about audible quality.

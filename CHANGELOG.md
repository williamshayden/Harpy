# Release notes

## 2.1.0rc1 — Candidate

- Randomize onset, hold duration and initial oscillator phases reproducibly
  with `--performance-seed`. Keep historical results replayable.
- Train an iterative patch editor and a matched control that hears only
  the starting patch. Package both models and their inverse initializer.
- Compare signal processing and hybrid reconstruction with the original
  search and learned controls. See the [candidate guide](docs/v2-candidate.md).

### Documentation since 2.0.0

- Update current documentation with the published v2 downloads, completed hosted
  base CI, and a separate listening-review record. Preserve the original study,
  package artifacts, and dated qualification records.
- Prepare the v2 source and contribution guidance for the default branch. This
  patch adds no sound-matching feature or new model-quality claim.
- Record listening feedback received on 2026-11-10: no obvious audio errors, but
  significant matching misses in the reviewed examples. Defer stable promotion
  until matching improves and prioritize the LLM/HarnessBridge pilot; see the
  [review record](docs/v2-listening-review.md).

## 2.0.0 — 2026-10-26 (experimental prerelease)

Published as [v2.0.0](https://github.com/williamshayden/Harpy/releases/tag/v2.0.0)
with wheel, source distribution, the complete scientific archive, installation
proof, and checksums. See the [release notes](docs/v2-release-notes.md) for access
and qualification details. The packaged October preparation records retain
their original pre-publication status.

- Prepare package `2.0.0` with the `sound-match-v1` task: deterministic
  single-note/chord synthesis, bounded patch proposals and explicit submission,
  fixed/random/pattern-search actors, strict saved bundles, and exported audio
  and editable patches. Freeze continuous distance reporting after a 96-target
  calibration pilot; no perceptual success cutoff is asserted.
- Add Torch-only inverse training and ordinary-runner inverse/refinement actors,
  frozen train/validation/test manifests, all-seed checkpoint selection evidence,
  and tensor-only artifact loading. Keep quality qualification separate from
  training workflow correctness.
- Complete the frozen 6,336-episode, three-seed sound-matching study and retain
  exact paired comparisons, source/checkpoint identities, and portable evidence.
  All episodes submitted; all three inverse seeds passed the declared validation
  criterion. Formal listening acceptance remains open after limited informal
  audition feedback on 2026-09-24; perceptual success remains unclaimed.
- Add append-only, single-writer evaluation bundles for sound matching and opt-in
  v1 pitch work, with committed-member resume, interrupted-attempt accounting,
  portable artifact identities, incomplete readout, and model-free replay.
- Read and strictly decode current result JSON once, preserving recomputed
  metrics and readout; extract neutral JSON, file hashing, and create-only
  publication primitives behind compatible historical imports.
- Add base and optional CPU-training CI jobs, including installed wheel/sdist
  checks. The [hosted base job](https://github.com/williamshayden/Harpy/actions/runs/40428101600)
  passed at the release commit. Hosted optional training was skipped; the
  separately recorded local optional CPU suite passed all 335 tests.
- Specify headless v2 sound/chord matching, constrained patch editing, and a
  supervised inverse-model workflow; record phased delivery and source-backed v1
  reliability cleanup. The specification describes the full intended release;
  the development guide identifies currently executable features.
- Correct the waveform FFT guide to link the published portable study and
  distinguish its original-result, portable-result, and compressed-download hashes.

## 1.0.0 — 2026-09-09

The first public package release uses tag `v1` and implements the revised v1
research specification. The older `v1.0.0` tag is a historical development
checkpoint, retained with its workflows and scientific evidence.

- Present the project as **harPY — harmonic research in python**. The distribution,
  CLI, Python imports, artifact formats, and historical release tag retain their
  existing names.

- Re-spec v1 as an extensible headless audio-control research toolkit; `docs/v1-spec.md` is authoritative and the old `v1.0.0` tag remains intact.
- Add one `harpy` CLI for training, matched evaluation, traced episodes, and validated text/Markdown/CSV result views.
- Add custom actor factories with fresh episode state, separate estimator/decoder/controller identities, and ordinary experiment results with explicit provenance.
- Match supervised pitch and Spectrum Peak with public feasibility decoding and committed zero-tolerance plans; label repeated replanning separately.
- Add waveform observations, eight controlled static-corruption conditions, a 128 MiB evidence cache, and a frozen 1,000-pair clean confirmation protocol.
- Add optional `waveform-fft`, a NumPy-only classical actor preserving the separately evaluated quadratic FFT estimator, five-cent decoder, and committed controller. Keep the qualified learned reference and spectrum bytes unchanged; further representation research is outside this v1 scope.
- Add a Torch-only `pitch` extra, retain experimental PPO through `train`, and retire BC from the new active training interface.
- Include the predesignated seed-0 reference checkpoint. Seeds 0, 1, and 2 each passed 650 clean benchmark and 1,000 clean confirmation episodes, with zero invalid actions or truncations. Preserve complete eight-condition results, including failures under strong noise; no learned superiority claim is made.
- Preserve historical readers and prototype evidence. Revised qualification and packaging evidence are tracked in `docs/v1-acceptance.md`.
- Remove the duplicate historical command module; use the single `harpy` CLI for current work and the original tag for historical execution. Retain saved-report readers and installed-package training checks.
- Avoid repeated action-history reconstruction in result summaries while preserving serialized metrics and readout output. Validate membership for the reserved clean smoke protocol.
- Promote the practical guide to `docs/v1-getting-started.md`, label historical workflow documents, and keep website presentation drafts outside the headless package repository. Retain the scientific figure-data exporter with the research tools.
- Add a contribution guide and document custom adapters for general-purpose models, with explicit model inputs, tools, and provenance.

## Historical development checkpoint (v1.0.0)

This development checkpoint provided a toolkit for clean, procedural single-sine audio-control research. Its supported surface was the documented synthesis/analysis API, three registered Gymnasium environments, the baseline CLI, and the optional learning CLI with strict persisted evidence formats. It was not published as a package release.

Internal learning helpers are implementation details, not a stable extension API.

### Included

- Deterministic synthesis, bounded controls, explicit submission, classical baselines, and separate observation tracks.
- Optional pitch-estimation, behavior-cloning, and PPO training, including working installed-wheel workflows with package-content provenance.
- Explicit single-model exploratory evaluation and diagnostics, portable traces with model identity, and validated text/Markdown result summaries.
- Clearer command help and progress, finite-input validation, and faster constant-envelope rendering with unchanged audio output.
- MIT licensing and installation, research, and reproduction guidance.

### Migration from the development workbench

- The desktop UI, audio playback/capture adapters, and `harpy` GUI command are retired. Use `harpy-sine-gym`, `harpy-sine-learn`, or the documented Python API.
- Install the optional learning dependencies with `harpy-audio[train]`; contributors use `uv sync --locked --extra train`. The former `--group train` command is obsolete.
- Remove `RenderConfig.block_frames` arguments; pass the desired frame count to each render call. GUI-only envelope preview/inverse helpers are removed.
- Existing Git-backed artifacts and historical evidence formats retain their byte contracts. New package-source artifacts and exploratory/provenance envelopes require this release's readers. Environment and evidence schema versions are independent of the package's `1.0.0` version.

### Scope and qualification

Release correctness means that experiments run, persist, evaluate, and report accurately. The learned models remain experimental; their recorded scientific criteria were not met. Dependable learned tuning, recorded/noisy/polyphonic audio, and a future website visualization are outside this release's promise.

Python 3.12 on Linux/WSL is the verified environment. Native Windows/macOS and fresh CUDA training have not been qualified. Scientific reproduction requires the source checkout and committed lockfile; installed-package artifacts are explicitly ineligible for the frozen source-cohort claims. See the README and research workflow guide for the supported workflows and limitations.

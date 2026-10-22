# Project instructions

- Target PHP 8.5 and newer. Use `php85` on Helge's machine; its default `php`
  executable is not the project runtime. Do not add compatibility shims.
- Prefer modern PHP syntax and features when they make the code clearer. Use
  pipe operators for natural transformation sequences, property hooks for
  derived properties, and readonly/asymmetric visibility for ownership. Keep
  simple expressions simple; do not add closures or abstractions merely to
  force a pipe.
- Write the language-model implementation ourselves. Packages are appropriate
  for Pest, CLI argument handling, formatting, and similarly routine tooling.
  Keep the tokenizer, model graph, gradients, optimizer, and sampler in this
  repository.
- Keep the transformer and training orchestration in PHP. Native code may
  implement generic tensor primitives and call BLAS. Both drivers must retain
  the same model behavior and checkpoint format.
- Use pinned, checksummed existing datasets. TinyStories and TinyStoriesInstruct
  are authorized; keep their dataset-specific parsing out of training/model code.
  Do not generate new training data,
  call generation APIs, or spend money on data generation without Helge's
  explicit approval.
- Before changing numerical code, run relevant Pest gradient/parity tests.
  Run `make test` and `make lint` before completing significant implementation
  changes.
- Preserve run artifacts and dataset manifests. Do not overwrite checkpoints,
  silently reset training schedules, or describe an early sample as evidence
  of general coherence.
- Never use `umask` or modify the inherited process creation mask.

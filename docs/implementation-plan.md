# Implementation contract

PHP 8.5 only; Pest tests; no compatibility shims. Production ML code is our own.
Symfony Console supplies argument parsing/help/completion; Pint formats code.
Native C exposes numerical primitives, never a model, training loop or sampler.

The same PHP decoder must train and generate through both native float32 and
pure-PHP reference drivers. Native checkpoints must load in the PHP driver.

## Commands

- `doctor`: runtime, native ABI and numerical backend health.
- `data:download`: pinned existing TinyStories train/validation files.
- `data:prepare`: train our byte-fallback BPE tokenizer and stream token files.
- `train RUN --config=... --backend=native --steps=...`: train from random
  weights, validate, checkpoint and resume.
- `sample CHECKPOINT PROMPT --backend=native`: seeded generation.
- `evaluate CHECKPOINT`: held-out loss on fixed validation windows.
- `completion`: shell completion supplied by Symfony Console.

All commands support `--help`; the application supports `--version`. Logs go to
stderr and data/samples to stdout. SIGINT checkpoints at an update boundary.

## Verification gates

1. Pest tests for tensor shapes, native/reference forward and backward parity,
   finite-difference gradients, causal masking and shared-embedding gradients.
2. Tiny-batch overfit, native/PHP checkpoint parity, deterministic resume.
3. Download pinned existing corpus; preserve source provenance and license;
   tokenizer learns from train only, held-out data stays separate.
4. Full-step throughput measurement and actual training pilot, with validation
   loss and unselected sample outputs retained in the run directory.
5. Increase to the roughly 6M model and assess coherence on unseen prompts.

Generated training data is prohibited until Helge explicitly approves it.
No API-backed data generation or paid model calls are part of this project.

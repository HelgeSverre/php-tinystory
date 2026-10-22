# PHP Tinystory

A small causal language model, trained from random weights, written in PHP 8.5.
The tokenizer, transformer, backward pass, optimizer, training loop, checkpoint
format, and sampler are ours. Pest tests the math. Symfony Console handles
arguments and help; Pint handles formatting.

Two interchangeable drivers run the same model:

| Driver   | Storage and computation                                             | Intended use                                              |
|----------|---------------------------------------------------------------------|-----------------------------------------------------------|
| `native` | Contiguous float32 buffers, our C kernels, Accelerate BLAS on macOS | Actual training                                           |
| `php`    | PHP arrays and our scalar loops, double arithmetic                  | Understanding the implementation and demonstrating parity |

Both drivers have generated the same complete passage from a trained
5.85M-parameter checkpoint, with byte-for-byte identical output. The
[comparison record](docs/results/driver-story-5500.json) preserves the text,
settings, and hashes.

The native library exposes tensor primitives. It contains no transformer,
training loop, tokenizer, or generation policy. There is no Python subprocess,
PyTorch, pretrained model, or remote inference service.

Pretraining uses the existing **TinyStoriesV2-GPT4** corpus. Instruction tuning
uses **TinyStoriesInstruct**, with whole prompt/answer records and loss only on
answer tokens. Text, JSONL, and CSV readers also support other pinned corpora;
see the [dataset guide](docs/datasets.md).
Generating additional training data requires Helge's explicit approval.

**Status: built and trained.** The 5.85M-parameter model completed **100,007,936
training tokens in 5h 57m 53s** on an Apple M2 Max, using CPU/Accelerate kernels.
That elapsed time includes two short pauses and excludes corpus preparation;
other workloads shared the machine. The complete pipeline includes both
drivers, checkpoint recovery, and 56 passing Pest tests / 60,084 assertions.

Final validation loss is **1.59478** on the original fixed windows, down from
8.36766. A separate 65,536-token evaluation gives **1.63588** (perplexity 5.13397).
The model can produce coherent simple passages, but character changes,
repetition, contradictions, and poor prompt following remain common. This is a
working small-model experiment, not a reliable general-purpose story writer.
See the [measured results and all 24 final samples](docs/experiments.md#completed-main-run),
[training audit](docs/results/stories-6m-training.json), and
[unsuccessful 366K-model pilot](docs/results/tiny-366k.json).

## An actual generated story

This complete example comes from checkpoint **5,500**, temperature **0.5**,
top-k **40**, seed **2000**, with the prompt “One day, a little rabbit”. Both
drivers reproduced it byte for byte. It is a selected successful example; the
[full eight-story set](docs/results/stories-6m-step-5500-free-temperature-05.json)
also contains failures, and the final checkpoint does not improve every seed.

> One day, a little rabbit named Remy went to the park. He saw a big tree with a long string hanging from it. He wanted
> to play with the string. Remy ran to his friend, a squirrel named Benny.
>
> "Hi, Benny!" said Remy. "Can I play with you?" Benny looked at Remy and said, "Yes, Remy. Let's play together."
>
> They played with the string and had fun. Remy and Benny became good friends. They played with the string every day.
> Remy was very happy to have a new friend.

With the local run artifacts present, reproduce it using either `native` or
`php`:

```sh
php85 -d ffi.enable=1 -d memory_limit=2G bin/tinystory sample \
    runs/stories-6m/checkpoints/step-0005500 "One day, a little rabbit" \
    --backend=native --tokens=256 --temperature=0.5 --top-k=40 --seed=2000
```

Checkpoints and corpus files remain in the local `runs/` and `data/` directories;
they are not committed to Git. The repository contains the implementation,
configuration, provenance, and recorded results. Train a new run below to
create your own checkpoint.

## Setup

Requirements: PHP 8.5, Composer, a C compiler, and `make`. Downloading needs
`ext-curl`, preparation needs `ext-sqlite3`, and the native driver needs
`ext-ffi`. `ext-pcntl` enables graceful interruption.

```sh
composer install
make native
php -d ffi.enable=1 bin/tinystory doctor
make test PHP=php
```

Use a **PHP 8.5 binary** for every command. On Helge's machine that binary is
`php85`; the default `php` currently points to another version. For example:

```sh
php85 "/Users/helge/Library/Application Support/Herd/bin/composer" install
make test
php85 -d ffi.enable=1 bin/tinystory doctor
```

The macOS build links the system Accelerate framework and is tested on an
M2 Max. The Linux Makefile path links OpenBLAS and requires its development
headers/libraries; that path has not yet been verified. There is no GPU driver.

## Prepare the existing corpus

Run commands from this repository's root. The following commands use `php85`;
substitute your PHP 8.5 executable when necessary.

```sh
php85 bin/tinystory data:download
php85 -d memory_limit=2G bin/tinystory data:prepare \
    --records=200000 --tokenizer-records=20000 --vocabulary=4096
```

The download is about 2.25 GB. Source URLs use a pinned Hugging Face revision;
both files must pass SHA-256 checks before preparation.

Preparation fits our byte-fallback BPE on training stories, reserves validation
stories, removes exact duplicates, and writes little-endian uint16 token streams.
It refuses to replace an existing prepared directory. Use a new `--destination`
for a different experiment. `--records=0` processes the full training file.

The prepared initial subset contains:

| Split      | Stories |     Tokens |
|------------|--------:|-----------:|
| Training   | 200,000 | 41,113,791 |
| Validation |  27,630 |  5,642,165 |

This is the first 200,000 unique training stories in source order. Token windows
are sampled uniformly with replacement; an “epoch” is therefore only an
approximate accounting concept. The manifest records the tokenizer, corpus,
limits, and token-file hashes. See [data provenance](docs/data-provenance.md).

## Train, interrupt, and resume

```sh
# A short plumbing check: 366K parameters, 50 optimizer updates.
php85 -d ffi.enable=1 -d memory_limit=2G bin/tinystory train runs/tiny-demo \
    --config=config/tiny.json --stop-after=50

# The main 5.85M-parameter experiment, approximately 100M training tokens.
php85 -d ffi.enable=1 -d memory_limit=2G bin/tinystory train runs/my-stories \
    --config=config/stories.json

# Continue the latest checkpoint after an interruption.
php85 -d ffi.enable=1 -d memory_limit=2G bin/tinystory train runs/my-stories \
    --resume=runs/my-stories
```

`--stop-after=N` limits this invocation without changing the saved learning-rate
schedule. `--steps=N` changes the schedule for a fresh run. Resume preserves the
saved configuration, optimizer moments, random state, and data fingerprint.
Specifying `--config` on resume has no effect; the checkpoint owns its settings.
Use a new run directory to branch from an older checkpoint.

Ctrl-C or SIGTERM requests a stop after the current optimizer update, followed
by evaluation and a checkpoint. A crash or forced kill loses updates since the
last checkpoint; resume uses that checkpoint. A lock prevents concurrent writers.

Each run writes:

- `metrics.jsonl`: every training update, validation result, and lifecycle event.
- `status.json`: the latest event; inspect the process before treating this as a live status.
- `samples-NNNNNNN.json`: fixed prompts and seeds, retained without selection.
- `checkpoints/step-NNNNNNN/`: weights, AdamW moments, tokenizer, and metadata.
- `latest.json`: the most recent published checkpoint.

The default main run validates every 100 updates and checkpoints every 500.
Training steps contain 8 microbatches × 8 windows × 256 tokens = 16,384 tokens.
6,104 updates process 100,007,936 tokens, about 2.43 times the prepared subset's
token count.

## Generate and evaluate

```sh
php85 -d ffi.enable=1 bin/tinystory sample runs/my-stories \
    "Mia found a tiny dragon in her garden." --tokens=128 --seed=42

php85 -d ffi.enable=1 bin/tinystory evaluate runs/my-stories --batches=32

# Save every continuation in the fixed eight-prompt assessment suite.
php85 -d ffi.enable=1 examples/sample-suite.php runs/my-stories \
    > runs/my-stories/assessment.json

# Optional comparison: all eight prompts with greedy decoding.
php85 -d ffi.enable=1 examples/sample-suite.php runs/my-stories 0 \
    > runs/my-stories/assessment-greedy.json

# Eight free stories: two openings, four seeds each, up to 256 tokens.
php85 -d ffi.enable=1 examples/sample-suite.php runs/my-stories 0.8 free \
    > runs/my-stories/free-stories.json

# The exact same checkpoint format also works with our PHP implementation.
# Start with a small checkpoint and short continuation: scalar PHP is slow.
php85 -d memory_limit=2G bin/tinystory sample runs/tiny-demo \
    "A cat" --backend=php --tokens=8 --temperature=0
```

Sampling defaults to temperature 0.8 and top-k 40. Temperature 0 selects the
highest logit. EOS stops generation. Both drivers cache attention keys and
values while the context grows. Once the window slides, generation recomputes
it because every learned position changes. The assessment script retains full
forward passes to keep its original comparison protocol.

After profiling on the M2 Max, native top-k selection and ARM NEON/vForce
kernels increased generation throughput from **765 to 1,216 tokens/s** on the
same 108-token story (median of 20 generations per version, alternating order).
Two full-training comparisons showed **1.15× and 1.23× higher throughput**.
All 48 checked historical samples still match exactly. The
[performance report](docs/performance.md) includes profiles, raw timings,
numerical checks, and a Metal feasibility benchmark. Rebuild with `make native`
after updating; the native ABI is now version 2, while checkpoints are unchanged.

Before those optimizations, the cached PHP driver generated the complete cookie-sharing passage in **24.6–26.6
seconds**, excluding checkpoint loading, on the M2 Max during training. A timed
full-forward PHP run took 17 minutes 28 seconds. The native cached driver took
0.088 seconds for the same passage. All text matched. Machine load varied during
these runs; see the [measurements and parity checks](docs/results/inference-cache.json)
for their scope. Scalar PHP is still a demonstration driver.

Validation reports mean next-token cross-entropy in nats and its exponential,
perplexity. These values are comparable only with the same tokenizer and
evaluation protocol. A decreasing loss is necessary evidence of learning, but
coherence must also be checked in the saved continuations.

## Instruction tuning and other datasets

The first instruction round completed **1,000 updates in 24m 9s**, learning from
5.16M supervised answer/EOS tokens. On 128 held-out briefs, all requested words
appeared in **18/71** applicable outputs, up from **1/71** before fine-tuning.
Test loss fell **15.0%**, but exact sentence inclusion stayed at **0/26** and
plot/role errors remain common. The [instruction experiment report](docs/instruct-experiment.md)
includes every output, a fixed-order qualitative review, and measured throughput.

`config/instruct.json` starts a 1,000-update fine-tune of the existing 5.85M model.
Preparation reuses its tokenizer, keeps whole examples fitting the context, and
masks prompt/padding targets. `--initialize` starts with trained weights and a
fresh optimizer; `--resume` continues an interrupted run exactly.

```sh
# After preparing data/instruct-4096-c256 with the dataset guide:
php85 -d ffi.enable=1 -d memory_limit=2G bin/tinystory train runs/my-instruct \
    --config=config/instruct.json --data=data/instruct-4096-c256 \
    --initialize=runs/stories-6m/checkpoints/step-0006104

php85 -d ffi.enable=1 bin/tinystory sample runs/my-instruct \
    --prompt-file=examples/prompts/boat.txt --tokens=192 --temperature=0.5
```

The [dataset guide](docs/datasets.md) covers download, preparation, adding a
different corpus, and held-out evaluation. Mapped text/JSONL/CSV sources need a
source manifest; new formats need a reader yielding prompt/answer examples.
The tokenizer, transformer, and trainer remain independent of source syntax.

## Configuration and PHP showcase

`config/stories.json`: 6 transformer blocks, width 256, 4 attention heads,
feed-forward width 1024, context 256, vocabulary 4096, tied token embeddings.
Total: **5,853,184 parameters**.

`config/tiny.json`: 2 blocks, width 64, context 64, **366,336 parameters**.
This is useful for quick development runs; it has much less modeling capacity.

The code uses PHP 8.5's pipe operator, `clone($object, [...])`, `#[NoDiscard]`,
and `array_first`/`array_last`, alongside property hooks, asymmetric visibility,
readonly value objects, enums, and typed constants from earlier PHP releases.
There are no project compatibility shims. Dependency packages may retain their
own transitive polyfills.

For example, model configuration flows from a path to JSON data to a validated
value object:

```php
return $path
    |> Json::read(...)
    |> self::fromArray(...);
```

Modern syntax is the default when it improves clarity. Numerical loops stay
explicit, and simple expressions stay simple.

The [architecture notes](docs/architecture.md) explain the math, driver contract,
and Vapor CLI-inspired application structure. [Experiment results](docs/experiments.md) separate measured results
from estimates and quality claims.

## Development

```sh
make test
make lint
make format
php85 bin/tinystory --help
php85 bin/tinystory completion bash
```

For a small, reproducible driver comparison, run
`examples/benchmark-driver.php CHECKPOINT_OR_RUN native` and then the same
command with `php`, using a small trained checkpoint. Both drivers receive the
same weights, optimizer state, and data windows. See the
[measured comparison](docs/experiments.md#native-versus-pure-php).

Tests cover causal masking, native/reference gradient parity, finite differences
for every parameter family, repeated embedding indices, gradient accumulation,
tiny-sequence learning, tokenizer round trips, corrupt checkpoint rejection, and
deterministic training resume, whole-record batching, prompt/padding loss masks,
fine-tune initialization, and held-out answer deduplication.

Project code is MIT licensed. The corpus has its own license and attribution;
see [data provenance](docs/data-provenance.md).

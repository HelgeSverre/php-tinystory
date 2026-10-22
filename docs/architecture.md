# Architecture

The educational boundary is the computation graph. PHP constructs every layer,
keeps the backward tape, follows every gradient edge, batches the data, updates
the optimizer, and chooses generated tokens. The driver supplies array math.

```mermaid
flowchart TD
    App[Application: command registration] --> CLI[Commands: arguments and output]
    CLI --> Prepare[PrepareDataset: source readers, splits, BPE]
    Prepare --> Data[PreparedDataset: stream windows or whole records]
    CLI --> Start[StartTraining: initialize or resume]
    Start --> Trainer[PHP Trainer and AdamW]
    Data --> Trainer
    Trainer --> Model[PHP Decoder: forward and backward]
    CLI --> Sampler[PHP Sampler]
    Sampler --> Inference[PHP Inference: cached attention]
    Sampler --> Model
    Inference --> Backend
    Model --> Backend[Validated tensor operations]
    Backend --> PHP[Pure PHP scalar kernels]
    Backend --> Native[FFI and float32 buffers]
    Native --> C[Our C kernels]
    C --> BLAS[Accelerate or OpenBLAS matrix operations]
```

## Application structure

The entrypoint constructs `Application`, which explicitly registers invokable
commands in `src/Commands`. Commands translate CLI arguments into workflow calls;
`Data/Preparation/PrepareDataset` owns preparation and `Training/StartTraining`
owns run creation, initialization, and recovery. Domain code does not depend on
console output. Progress callbacks keep long workflows usable from other callers.

This organization takes inspiration from the actual
[Laravel Vapor CLI source at `4f9c5e3`](https://github.com/laravel/vapor-cli/tree/4f9c5e3f14111366cacac50f349d71b690ea4638):
its executable bootstrap, `Application`, `Commands`, and `BuildProcess` steps.
We use those boundaries without introducing a service container or a broad
base-command class. Symfony 8's invokable commands and argument/option attributes
keep the composition explicit; their usage was checked against the
[Symfony 8 Console documentation](https://github.com/symfony/symfony-docs/blob/8.0/console.rst)
through Context7.

Dataset-specific syntax belongs in `Data/Readers`. Each reader yields an
`Example(completion, prompt)`. Derived `text` and `hash` property hooks provide
tokenizer input and answer identity. `config/datasets/*.json` pins the source and
chooses a reader. Adding a mapped text, JSONL, or CSV dataset requires a manifest;
a new source syntax requires a reader, not changes to the transformer or trainer.
See the [dataset guide](datasets.md).

## Decoder

Input tokens and learned position embeddings produce `[batch × time, width]`
activations. Each block applies:

1. Layer normalization, then separate query, key, and value projections.
2. Head permutation and scaled dot-product attention.
3. Causal softmax: a token can attend only to its own position and earlier ones.
4. Output projection and a residual addition.
5. Layer normalization, an expanding linear layer, tanh-approximate GELU, a
   contracting linear layer, and another residual addition.

A final layer norm precedes the vocabulary projection. The projection shares
the input embedding parameter, so its gradient includes both output-projection
and input-lookup contributions. Biases and layer-norm parameters avoid weight
decay; matrix parameters use decay.

`Decoder::backward()` explicitly traverses these operations. There is no
general-purpose automatic differentiation engine. A training forward pass owns
a single-use tape; inference forward passes retain no backward tape.

Initialization uses a checkpointable PRNG and Box–Muller normal samples.
Attention output and feed-forward down projections scale their initialization
by `1 / sqrt(2 × layers)` to control residual growth.

## Generation

Each sampler invocation owns an `Inference` session with fixed model weights.
It projects one new token through the blocks, retaining each block's earlier
key/value rows. The new query attends to all retained rows; they are all past
or current positions, so no future-token mask is needed. Only the newest hidden
row is projected to the vocabulary. Cache concatenation uses native memory
copies or PHP double copies without a float32 serialization round trip.

The model has learned absolute positions. When the context window slides,
every retained token moves to a different position, invalidating its cached
activations. Inference then uses the original full-window forward pass for
each further token. This preserves the existing context-cropping behavior;
it does not pretend a simple cache shift is equivalent.

`Sampler(cached: false)` keeps the original implementation available, and the
assessment script selects it explicitly. Tests compare incremental logits with
full forwards on both drivers, including one-token contexts, several heads,
rollover, invalid tokens, independent sessions, and seeded generation. The
optimized inference graph is intentionally separate from the backward tape;
changes to the decoder must continue to pass these parity checks.

## Tensor contract

`Backend` validates shapes, indices, and driver compatibility before dispatching.
GEMM accepts rank-two matrices or rank-three batches; rank-two operands broadcast
across batches. Explicit transposes and accumulation avoid materializing
transposed matrices during backpropagation.

Native tensors own FFI float arrays. Calls pass pointers to those arrays, so
activations do not repeatedly become PHP arrays. The C ABI contains generic
GEMM, top-k selection, normalization, GELU, softmax, cross-entropy, gather/scatter, head-layout,
vector, and optimizer primitives. CBLAS supplies GEMM and vector operations;
the remaining kernels are written here.

On macOS, GELU evaluates its hyperbolic tangent through Accelerate's
[vForce](https://developer.apple.com/documentation/accelerate/vforce-library)
vector math. The GELU formula and its derivative remain in our C code. This
replaces per-element `tanhf` calls with an in-place `vvtanhf` call; Linux uses
the scalar math path. The build publishes a newly linked library by renaming
a temporary file, so rebuilding does not overwrite a live process's mapped
library.

The native sampler passes only the top-k row values back to PHP. A bounded
min-heap in C selects and orders them in O(n log k) time with O(k) scratch space;
equal scores prefer the lower column index, matching PHP's stable numeric sort.
The PHP driver retains the full-sort implementation. Exclusion of BOS,
temperature, random draws, and stopping decisions remain in the PHP sampler.
Greedy generation requests only the largest eligible score. Both drivers reject
non-finite eligible scores. The ABI is version 2; older libraries fail with a
rebuild instruction before resolving new functions.

On ARM64, NEON reductions retain double-precision accumulators for sums,
variance, softmax backward dot products, and squared gradient norms. They handle
non-multiple-of-four tails explicitly. macOS softmax and cross-entropy use
in-place vForce `vvexpf` for rows of at least 32 values. Smaller rows use scalar
exponentials. No fast-math flags, reduced-precision weights, or model changes
are involved. Reduction order and vector math may change float32 results
slightly; mathematical parity uses tolerances, not universal bitwise equality.
See [profiling and measurements](performance.md).

The PHP driver independently implements the same operations with scalar loops.
It uses doubles because that is PHP's native floating-point type. Numerical
parity therefore uses tolerances. Checkpoints serialize float32 in either
driver, so resuming a PHP run introduces float32 rounding; bitwise resume is
tested for the native driver on this machine.

Tensor buffers are intentionally low-level mutable storage. Model code changes
elements in place, and checkpoint loading replaces buffers with validated data.
`reshape()` is used as a read-only view: native storage is shared while PHP
arrays use copy-on-write. Callers must not rely on cross-driver write-through
aliasing.

## Optimization and data

Cross-entropy is averaged over supervised targets. Target `-1` excludes a position:
the backend gathers valid logit rows, runs the existing driver primitive, and
scatters gradients back with zeros at ignored rows. Both drivers share this
behavior. Accumulation weights each microbatch by its supervised-token count,
so unequal answer lengths still produce the same mean gradient as one combined
batch. AdamW then applies one update. Global gradient norm clipping precedes
Adam's moment calculation.
Defaults are β₁ = 0.9, β₂ = 0.95, ε = 1e-8, clipping norm 1, and weight decay 0.1.
The learning rate warms up linearly and decays with a cosine to 10% of its peak.

The default text reader splits on `<|endoftext|>`. Byte-fallback BPE starts with all
256 byte values plus BOS/EOS and learns deterministic merges within pretokens.
Weighted pair counts and an inverted word index avoid rescanning the whole
training sample after each merge.

For plain pretraining, each story becomes `BOS, tokens…, EOS`. Training reads
random contiguous windows from the packed stream, with targets shifted one token to the right.
Windows may span story boundaries; attention remains causal but does not reset
at EOS. EOS/BOS teach the model where documents end and begin. There is no
padding in this mode.

Instruction preparation instead writes complete `BOS, prompt, answer, EOS`
records and a fixed-width random-access index. Prompt and answer are encoded
separately to keep the token boundary exact. A batch samples whole records with
replacement, pads them on the right, and masks prompt/padding targets. The first
answer token and EOS are supervised. Causal attention allows answer tokens to use
the prompt while preventing padding from affecting earlier positions. Examples
too long for the context are counted and excluded, never silently truncated.

The v2 prepared manifest records the sampling mode, objective, token/index/example
hashes, tokenizer, and source definition. Existing v1 stream datasets remain
readable so the original trained checkpoints retain their data provenance.
Training metrics distinguish processed positions (including prompt and padding)
from supervised answer tokens.

Exact story deduplication uses SQLite to keep the index off the PHP heap.
Validation answer hashes are reserved before selecting training/tokenizer examples.
Optional deterministic hash partitioning produces separate validation and test
splits. For fine-tuning, prior pretraining answers can also be excluded from these
held-out splits using the original prepared dataset's deduplication index.
Near-duplicate detection and semantic contamination checks are not implemented.

## Recovery and evidence

Checkpoints use JSON metadata and little-endian float32 files. A checkpoint
contains named parameter layouts, optimizer moments, step count, tokenizer,
training settings, PRNG state, data fingerprint, and a source-code fingerprint.
Files are checksummed; a temporary directory is renamed into place only after
the write succeeds. This protects against incomplete publication, but is not
a power-loss durability guarantee.

`--initialize` starts a new fine-tune using existing weights and the exact same
tokenizer mapping, with a fresh optimizer, RNG, and learning-rate schedule. The
architecture must match. Parent checkpoint, weight, tokenizer, and data hashes
are retained as lineage. `--resume` instead restores optimizer moments, RNG,
schedule, counters, and data identity to continue an interrupted run.

The run directory has an exclusive writer lock. Resume requires the latest
checkpoint when continuing in that directory. A different directory allows an
explicit experiment branch. Every update goes to JSONL, and validation uses
fixed sampled windows or records without consuming the training PRNG.

The tests deliberately check independent properties: numerical derivatives,
causal invariance, native/PHP agreement, accumulation equivalence, learning a
fixed sequence, and recovery reproducing uninterrupted updates. Those gates
verify the implementation; real held-out loss and unselected completions
determine whether a trained model meets the story-generation goal.

`evaluate:instructions` selects held-out briefs by answer hash and preserves every
output, seed, and literal constraint check. Required-word checks use whole words;
sentence checks are exact apart from whitespace. Neither measures summary
adherence, plot consistency, grammar, or general instruction-following ability.

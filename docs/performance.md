# M2 Max performance pass

Measured on Helge's Apple M2 Max, 32 GiB, PHP 8.5.10. Baseline:
`a014d35409e010814ae628e6cb489a371eb8f2b3`. Model, weights, tokenizer, corpus,
context size, precision, and training batch configuration are unchanged.

## Results

| Workload | Before | After | Throughput ratio |
| --- | ---: | ---: | ---: |
| Generate the same 108-token story | 141.17 ms / 765 tokens/s | 88.80 ms / 1,216 tokens/s | 1.59× |
| Full training update, comparison 1 | 3.602 s | 2.939 s | 1.23× |
| Full training update, comparison 2, order reversed | 2.628 s | 2.293 s | 1.15× |

Values are medians. Generation has one warmup per variant followed by 10 ABBA
rounds: 20 measured generations per version in one process. It includes prompt
prefill and the EOS decision, but excludes loading the model. Counts exclude
prompt tokens and EOS. Both versions generated the same text in every run.
This is the Remy-and-Benny story from checkpoint 5,500, temperature 0.5, top-k
40, seed 2000. [Every inference measurement](results/m2-inference.json).

Each training comparison uses two independent models with identical initial
weights, token windows, RNG seeds, and learning-rate schedules. After one
warmup update each, three ABBA rounds provide six measured updates per variant.
The second process reverses which variant runs first. Each full update includes
8 microbatches × 8 sequences × 256 tokens, backward passes, clipping, and AdamW.
It never writes a checkpoint. [Every training measurement](results/m2-training.json).

Other workloads were active on the machine. Individual training updates ranged
from 1.90 to 6.77 seconds. Earlier sequential measurements were confounded by
changing load, so the reported comparisons alternate variants. These are
observed improvements on this host, not a claim of isolated peak throughput.
Process CPU times and the training-run load averages are preserved too.

## What the profiles showed

Separate five-second macOS `sample` profiles used one-millisecond intervals.
During generation, PHP's `arsort` appeared in 819 of 3,656 main-thread samples,
about 22%. The main GEMM callsite appeared in 1,001 samples. Its stack already
entered Accelerate's GEMV implementation: adding another GEMV dispatch would
largely repeat work the library already does.

During training, buffer zeroing was a prominent cost, along with BLAS, scalar
exponentials, normalization, and softmax backward. The
[profile summary](results/m2-profile.json) records counts and raw-profile hashes.
Complete profiles and exploratory measurements remain in `runs/performance-m2`.
Profiling runs are not included in the final timing comparisons.

## Changes retained

**Native top-k selection.** Previously each generated token copied 4,095 scores
individually through FFI into a PHP array and sorted them all. A generic C
primitive now maintains a bounded heap and returns only the requested values.
The default is 40 candidates; greedy decoding needs one. Equal values retain
the original column order. PHP still controls BOS exclusion, temperature,
random sampling, and EOS. The pure-PHP driver retains its independent sort.

**ARM NEON reductions.** Sums, variance, softmax-gradient dot products, and
squared gradient norms accumulate in double-precision SIMD lanes. Explicit
tail handling supports arbitrary widths. Softmax backward retains float32
products before double summation; squared norms multiply in double precision
to avoid float32 overflow. Non-ARM builds retain scalar reductions.

**Accelerate vector exponentials.** On macOS, softmax and cross-entropy evaluate
rows of at least 32 elements through `vvexpf`. Shorter rows retain scalar calls.
This complements the existing vectorized GELU. The implementation uses our C
math primitives and Apple's system libraries; there are no new dependencies or
model operations in native code. No fast-math flags or weight quantization are
used. Apple's [vForce function](https://developer.apple.com/documentation/accelerate/vvexpf(_:_:_:))
documents the array exponential API.

The native ABI is now **2**. Run `make native` after updating. The loader checks
the ABI before resolving the new symbol and gives an explicit rebuild error
for an older library. Checkpoint serialization is unchanged.

## Numerical verification

- **44 Pest tests / 57,350 assertions pass**, plus Pint and `doctor`.
- Top-k matches the PHP reference across ties, exclusions, row offsets, large
  k, signed zero, and non-finite input rejection.
- Vector tests cover short rows, SIMD tails, the exponential threshold, extreme
  scores, causal masks, and normalization with a large offset.
- Existing finite-difference gradients, every-parameter backend parity,
  accumulation, tiny overfit, cached/full inference, and deterministic resume
  tests still pass.
- All **48 historical samples** from checkpoints 5,500 and 6,104 match byte for
  byte, including the samples originally generated without the attention cache.
- Final-checkpoint loss on the same **65,536 held-out tokens** changes from
  1.6358795931495913 to 1.6358795923206026: an absolute difference of 8.29×10⁻¹⁰.
- Across the matched seven-update training sequences, the largest loss
  difference is 4.75×10⁻⁹; the largest gradient-norm difference is 4.53×10⁻⁸.

[Sample and validation verification](results/m2-verification.json) includes the
unchanged final weights hash. Vector reductions reorder additions and vForce
can round differently from scalar `expf`; these results do not promise bitwise
identical weights after arbitrary future training.

## Metal experiment

The standalone [Metal probe](../examples/benchmark-metal.m) compares Accelerate
with `MPSMatrixMultiplication` on representative model dimensions. It warms and
reuses shared float32 buffers, alternates CPU/GPU timing blocks, and checks the
results. Each GPU operation encodes, commits, and waits, matching the current
synchronous primitive boundary. Allocation, PHP, and FFI costs are excluded.

| Matrix operation | Accelerate median, probe 1 / 2 | Metal median, probe 1 / 2 |
| --- | ---: | ---: |
| 1×256 times 256×256 | 0.87 / 0.80 µs | 237.59 / 202.25 µs |
| 1×256 times 256×1024 | 3.18 / 2.79 µs | 193.62 / 157.16 µs |
| 1×256 times transposed 4096×256 | 25.33 / 24.12 µs | 228.16 / 237.66 µs |
| 2048×256 times 256×1024 | 515.40 / 787.30 µs | 532.85 / 320.10 µs |
| 2048×256 times transposed 4096×256 | 2,655.35 / 6,171.75 µs | 842.00 / 1,677.65 µs |

[Both probes' raw measurements](results/m2-metal.json) retain the variability.
The largest training projection benefits from Metal in both probes, while
single-token projections lose substantially to submission/synchronization
overhead. A per-operation GPU replacement is therefore unsuitable for our
current inference path. A GPU training backend remains plausible, but needs
buffers kept on the GPU and multiple operations encoded together. These probes
do not measure a complete GPU model and omit any additional copies needed to
bridge the current PHP-owned buffers. Apple's
[command-buffer guidance](https://developer.apple.com/library/archive/documentation/3DDrawing/Conceptual/MTLBestPracticesGuide/CommandBuffers.html)
also discusses the CPU stalls introduced by frequent submissions.

## Repeat the measurements

```sh
make native
php85 -d ffi.enable=1 examples/benchmark-generation.php \
    runs/stories-6m/checkpoints/step-0005500 native cached 20
php85 -d ffi.enable=1 -d memory_limit=2G examples/benchmark-step.php \
    native/build/libtinystory.dylib

# Compare two libraries implementing the current ABI, with alternating updates.
php85 -d ffi.enable=1 -d memory_limit=2G examples/benchmark-training-pair.php \
    native/build/libbaseline-kernels.dylib native/build/libtinystory.dylib

clang -O3 -fobjc-arc -Wall -Wextra -Werror examples/benchmark-metal.m \
    -framework Foundation -framework Metal -framework MetalPerformanceShaders \
    -framework Accelerate -o native/build/benchmark-metal
native/build/benchmark-metal
```

The general generation benchmark uses its fixed cookie prompt, not the Remy
prompt used in the matched comparison above, and reports each repetition's
actual token count. Corpus/checkpoint files and the baseline library are local
artifacts, not committed binaries. The training comparison's baseline library
contains the original numerical kernels from `a014d35`, with only the ABI
version and current top-k function added so both libraries load through the
same PHP graph. Top-k is not used during training. The full inference comparison
also uses the archived PHP sampler for its baseline. All model definitions and
training configuration stay the same.

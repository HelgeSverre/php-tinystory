# Experiment log

Measured on Helge's Apple M2 Max with 32 GiB memory, PHP 8.5.10, native float32
kernels, and Accelerate. These are CPU/BLAS measurements, not GPU measurements.

## Correctness gates

29 Pest tests pass. This includes:

- Pure-PHP/native forward and every-parameter gradient parity.
- Finite differences through every parameter family.
- Future-token changes leaving earlier logits unchanged.
- Both drivers learning a fixed tiny sequence to loss below 0.05.
- Accumulated gradients matching a combined batch.
- Native checkpoints loading in PHP.
- Native optimizer recovery producing identical next-update bytes.
- Full trainer recovery reproducing uninterrupted final weights and moments.

## Small real-corpus pilot

Run: `runs/tiny-pilot`; configuration: `config/tiny.json`.

| Measurement | Result |
| --- | ---: |
| Parameters | 366,336 |
| Updates | 50 |
| Training tokens | 102,400 |
| Initial fixed-window validation loss | 8.33074 |
| Final fixed-window validation loss | 7.76744 |
| Observed update throughput | roughly 31,000–33,500 tokens/s |
| PHP peak memory reported | about 40 MB |

The fixed prompts still produce disconnected words and fragments after 50
updates. This pilot confirms the training pipeline learns; it does not establish
story coherence. Raw samples are retained in the run directory.

## Completed small-model run

The same run was resumed to its full 5,000-update schedule.

| Measurement | Result |
| --- | ---: |
| Training tokens | 10,240,000 |
| Total time inside optimizer updates | 358.25 seconds |
| Mean update throughput | 28,583 tokens/s |
| Final loss on the original fixed validation windows | 3.16510 |
| Final loss on 32 validation batches / 16,384 tokens | 3.10619 |
| Perplexity on those 32 batches | 22.33582 |

The larger run was running concurrently for most of this experiment. Timings
exclude initialization, evaluations, sampling, checkpoint writes, and the pause
between the first pilot and its resume.

The [eight-prompt assessment](results/tiny-366k.json) preserves every output
with its seed, settings, and weights hash. A literal search found none of the
complete prompt strings in either raw source file. This checks exact strings;
it does not establish semantic novelty.

My assessment: the model has learned frequent vocabulary and many sentence
patterns, but none of these eight continuations consistently maintains the
prompt's premise. Characters change, objects appear without explanation, and
grammatical errors remain. The 366K configuration is a useful pipeline demo;
this run does **not** satisfy the coherent-story quality goal.

## Main model pilot

Run: `runs/stories-6m`; configuration: `config/stories.json`.
The model has 5,853,184 parameters and uses 16,384 tokens per optimizer update.
The first full accumulated updates ran at roughly 4,650–4,700 tokens/s.
After 20 updates (327,680 tokens), fixed-window validation loss fell from
8.36766 to 7.44424. The full run resumed from that checkpoint.
At step 100, after 1,638,400 tokens, that loss was 4.25793. Its samples still
drift and repeat. Validation values from this model must not be directly ranked
against the small run: their sequence lengths and sampled windows differ.

At 4,650 tokens/s, 100,007,936 training tokens take approximately 6 hours of
optimizer work, plus validation, sampling, checkpointing, and initialization.
This is an extrapolation from early steps, not a completed-run timing. Thermal
conditions and other workloads can change throughput.

Validation and all fixed-prompt samples are saved throughout the run.
Coherence is unproven until the trained continuations have been reviewed.
The running trainer started from the source state recorded in local commit
`48baa0e`; later configuration-reading refactors do not alter that running
process. Each startup and checkpoint records its own source fingerprint.

## Recovery smoke check

A separate CLI run was sent SIGINT during training. It finished its active
update, evaluated, and saved step 102. Resuming that checkpoint for one further
update successfully saved step 103. This complements the deterministic recovery
tests with an actual process-signal check.

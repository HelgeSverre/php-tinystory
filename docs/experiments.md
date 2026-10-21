# Experiment log

Measured on Helge's Apple M2 Max with 32 GiB memory, PHP 8.5.10, native float32
kernels, and Accelerate. These are CPU/BLAS measurements, not GPU measurements.

## Completed main run

The configured run finished successfully at step **6,104** on
2026-10-21 at 01:18:41 UTC. The sections below retain the chronological experiment
record; statements about training continuing describe their earlier checkpoints.
No new training data or paid generation APIs were used.

| Measurement | Result |
| --- | ---: |
| Parameters | 5,853,184 |
| Training tokens | 100,007,936 |
| Elapsed time from first trainer start, including pauses | 5h 57m 53s |
| Active trainer time, excluding pauses | 5h 55m 22s |
| Time inside training updates | 5h 49m 53s |
| Mean update throughput | 4,763.8 tokens/s |
| Peak PHP-reported memory | 522.2 MB |
| Initial / final loss on the same 16,384 validation tokens | 8.36766 / 1.59478 |
| Final loss on 65,536 held-out tokens | 1.63588 |
| Perplexity on those 65,536 tokens | 5.13397 |

These are observed timings for this run, not isolated machine benchmarks.
They exclude corpus preparation and model/checkpoint loading before each
trainer-start event. Active trainer time includes validation, sampling, and
checkpoint publication; update time excludes those activities. Two pauses
totaled 151 seconds. Host load varied substantially, including our measurement
jobs and unrelated workloads.

The [completion audit](results/stories-6m-training.json) records every validation
result, lifecycle boundaries, timing scope, configuration, and artifact hashes.
It verified all 6,104 updates are contiguous, the optimizer state is complete,
the latest checkpoint is the completed checkpoint, and the model/training
configuration is unchanged. Both complete raw corpus files and both prepared
token files were rehashed and match the manifest. The final weights hash is
`6277909de86f58d944ea7d60b8a7600125bc3d14401f4dffa0a022955bfe0cca`.

### Final quality assessment

All **24** final outputs were read and retained under the same assessment
protocol as step 6,000:

- [Eight prescribed continuations](results/stories-6m-step-6104.json),
  temperature 0.8, top-k 40, seeds 1000–1007, up to 128 new tokens.
- [Eight free stories](results/stories-6m-step-6104-free.json), temperature 0.8,
  two openings × four seeds, up to 256 new tokens.
- [The same eight free stories at temperature 0.5](results/stories-6m-step-6104-free-temperature-05.json).

Most prescribed continuations still fail to maintain their premise. Nora's
plant becomes a bug and a bed; the one-word robot speaks full sentences; the
puppy story confuses Dad with the puppy. The cookie story retains a conflict
over a cookie, but it becomes unreachable after being taken, and birds take it
repeatedly. The fox-sharing and dragon-help stories have recognizable themes
but unexplained actions and confused dialogue. Mia's feather story invents
“puffs”, and Ben's boat rescue turns into a hostile conversation with a duck.

Free stories are mixed. At temperature 0.8, rabbit seed 2002 keeps Remy and
Bella playing together, but introduces a new home without explanation. Other
outputs change identities, lose and rediscover objects inconsistently, or
contain impossible actions. At temperature 0.5, “Once upon a time,” seed 2002
has a followable simple plot: Lily finds a magic ball, wishes for toys, and gets
them. It repeats the wish at the end. Seed 2003 follows Tim helping a scared
bird, but reverses who should thank whom. Other samples still have substantial
errors: Remy and a bird eat an entire tree, Lily introduces herself as Remy,
and a large object becomes a small friend without an explanation.

The [expanded evaluation](results/stories-6m-step-6104-evaluation.json) is
essentially unchanged from step 6,000: loss 1.63587959 versus 1.63585123 on the
same 65,536 tokens. The final checkpoint is not consistently better than earlier
checkpoints on these seeded samples. Lower temperature sometimes helps maintain
a simple theme, but does not repair the underlying failures.

The modest proof-of-concept goal is met: a model trained from random weights
with our PHP implementation can generate coherent short passages. The complete
Remy-and-Benny story at step 5,500 is a reproducible example, verified through
both drivers with identical output in the
[comparison record](results/driver-story-5500.json). This is evidence of
capability on a selected example, not a claim of reliable generation across
prompts. The complete retained sets show the practical quality limit of this
configuration and training budget.

## Correctness gates

44 Pest tests pass, with 57,350 assertions. This includes:

- Pure-PHP/native forward and every-parameter gradient parity.
- Finite differences through every parameter family.
- Future-token changes leaving earlier logits unchanged.
- Both drivers learning a fixed tiny sequence to loss below 0.05.
- Accumulated gradients matching a combined batch.
- Native checkpoints loading in PHP.
- Native optimizer recovery producing identical next-update bytes.
- Full trainer recovery reproducing uninterrupted final weights and moments.
- Cached inference matching full-forward logits, including context rollover.
- Seeded cached/full sampling and independent sessions on both drivers.
- Stable native/reference top-k selection, ties, exclusions, and invalid scores.
- SIMD reduction and vector-exponential parity across tails and extreme inputs.

The subsequent [M2 performance pass](performance.md) preserves all 48 checked
samples from checkpoints 5,500 and 6,104. It improves inference and training
without changing the model or retraining the saved weights.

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
The trainer initially started from source state `48baa0e` and later resumed
with the optimization below. Each startup and checkpoint records its own
source fingerprint.

### Step 500 assessment

After 500 updates / 8,192,000 tokens, loss on the same fixed validation windows
fell to **2.72787** (perplexity 15.30024). The
[eight-prompt assessment](results/stories-6m-step-500.json) retains every output,
with the same prompts, seeds, and sampling settings used for the small model.

None of these eight continuations consistently maintains its premise. Most
sentences are readable, but characters and objects change without explanation,
dialogue is often disconnected, and phrases repeat. For example, Ben's stranded
toy boat becomes a truck, then a frog; the cookie-sharing prompt turns into an
unrelated conversation about toys. This checkpoint has learned local language
patterns but does **not** yet meet the coherent-story goal. Training continues
on the existing corpus toward the configured 100M-token budget.

### Step 1,000 assessment

At 1,000 updates / 16,384,000 tokens, the original fixed-window validation loss
is **2.24863**, down from 2.72787 at step 500. An expanded evaluation on 32
batches / 65,536 held-out tokens gives loss **2.28781** and perplexity **9.85329**;
its [measurement record](results/stories-6m-step-1000-evaluation.json) identifies
the checkpoint and evaluation dimensions.

The [standard eight-prompt assessment](results/stories-6m-step-1000.json) uses
the original temperature 0.8, top-k 40, and seeds. None of the continuations
consistently maintains the opening premise. Semantic errors remain: a character
eats a song, the cookie is something to climb, and the one-word robot delivers
full sentences. More fluent local phrasing has not yet become reliable story
continuity.

A separate [greedy assessment](results/stories-6m-step-1000-greedy.json) retains
all eight outputs at temperature 0. These also fail to maintain the premises
and often repeat phrases or whole sentences. Lowering sampling randomness
alone therefore does not solve the current quality problem. Both assessments
use the same weights; neither output set has been filtered or selected.

An additional [free-generation check](results/stories-6m-step-1000-free.json)
uses two broad openings, four fixed seeds each (2000–2003), and the same
temperature 0.8 / 128-token limit. These also drift between characters and
unconnected situations. The quality problem therefore appears in simple story
generation as well as continuations with a prescribed premise. These are
length-limited samples, not a test that every story reaches its natural ending.
Each can be reproduced with the normal `sample` command using the recorded
prompt, seed, and generation settings.

The assessment script now accepts an optional temperature. Its default output
was checked against the original step-500 artifact and matched byte-for-byte.
Training continues with the existing model, data, and learning-rate schedule.

### Step 1,500 assessment

At 1,500 updates / 24,576,000 tokens, the same fixed-window validation loss is
**2.00958** (perplexity 7.46018). Three complete sample sets are retained:

- [Standard continuations](results/stories-6m-step-1500.json): the original
  eight prompts, temperature 0.8, top-k 40, and 128-token limit.
- [Temperature 0.5 comparison](results/stories-6m-step-1500-temperature-05.json):
  the same prompts, seeds, checkpoint, and length limit.
- [Free generation](results/stories-6m-step-1500-free.json): the same two broad
  openings and four seeds per opening used at step 1,000, with the length limit
  increased to 256 tokens so stories have more room to finish.

The standard continuations still change characters, abandon the premise, and
sometimes produce nonsensical phrases. Temperature 0.5 does not consistently
fix these problems. The longer free samples show recognizable themes: one
follows Lily trying to clean a room, making a mess, and getting help. Yet its
wording and references remain confused, and the other outputs frequently drift
or contradict themselves. This is partial progress, not a reliable coherent
story generator. The longer free-generation limit also means that complete
outputs are not an identical-length comparison with the step-1,000 set.

Training continues toward the configured 100M-token budget using the existing
corpus. No output selection, new training data, or sampling-default changes were
used to improve the reported result.

### Step 2,000 assessment

At 2,000 updates / 32,768,000 tokens, fixed-window validation loss is **1.89142**.
The expanded 32-batch evaluation gives **1.93141** over 65,536 held-out tokens
(perplexity 6.89924). The [evaluation record](results/stories-6m-step-2000-evaluation.json)
includes the checkpoint hash and evaluation dimensions.

The [standard eight continuations](results/stories-6m-step-2000.json) still fail
to maintain their prescribed premises. The
[free stories at temperature 0.8](results/stories-6m-step-2000-free.json) and
[temperature 0.5 comparison](results/stories-6m-step-2000-free-temperature-05.json)
use the same two openings, four seeds each, and 256-token limit.

There are now some followable simple plots. At temperature 0.5, the story from
“Once upon a time,” with seed 2003 follows Tim wanting to play with a ball,
his mother asking him to clean it, their cleaning it together, and his return
to playing. It contains awkward phrasing and repetition but keeps its central
characters, problem, and resolution. At temperature 0.8, the rabbit opening
with seed 2002 leads to Tim feeding a sad bird and becoming its friend, though
the opening ball is abandoned and some wording is confused.

Most of the other outputs still contradict themselves, change characters, or
lose the plot. These are early coherent examples within the complete retained
sets, not evidence of reliable generation across prompts. The overall quality
goal remains open, and training continues on the existing corpus.

### Step 2,500 assessment

At 2,500 updates / 40,960,000 tokens, the same fixed-window validation loss is
**1.80823** (perplexity 6.09963). The
[eight prescribed continuations](results/stories-6m-step-2500.json),
[eight free stories at temperature 0.8](results/stories-6m-step-2500-free.json),
and [eight free stories at temperature 0.5](results/stories-6m-step-2500-free-temperature-05.json)
retain the previous prompts, seeds, and length limits.

The lower loss has not yet translated into consistent plots. In the prescribed
continuations, the cookie-sharing story returns to sharing but invents more
cookies and another character along the way. Other outputs abandon the premise
or contradict it: Nora's dry plant immediately becomes wet, and the one-word
robot still speaks full sentences.

Free stories at temperature 0.5 tend to stay with the same characters and theme
longer, but they still repeat actions or omit the action needed for a resolution.
For example, Remy climbs toward a bird that cannot fly; the bird then thanks him
without the story explaining how he helped it. Another rabbit identifies itself
as a bug. At temperature 0.8, character changes and disconnected events remain
common. This checkpoint does not establish a clear improvement in coherence over
step 2,000, despite its better next-token loss. All 24 outputs are retained;
training continues with the same existing corpus and configured schedule.

The checked-in sampling script can reproduce either free-story set directly:

```sh
php85 -d ffi.enable=1 examples/sample-suite.php runs/stories-6m/checkpoints/step-0002500 0.8 free
php85 -d ffi.enable=1 examples/sample-suite.php runs/stories-6m/checkpoints/step-0002500 0.5 free
```

Both commands were checked against the earlier saved sets: all 16 generated
outputs and settings match, after resolving the checkpoint path. The original
continuation command also remains byte-for-byte identical for all eight outputs.

### Step 3,000 assessment

At 3,000 updates / 49,152,000 tokens, fixed-window validation loss is **1.75508**.
The [expanded evaluation](results/stories-6m-step-3000-evaluation.json) gives
**1.79643** over 65,536 held-out tokens (perplexity 6.02811), compared with 1.93141
at step 2,000 under the same protocol. Three complete sets are retained:

- [Eight prescribed continuations](results/stories-6m-step-3000.json).
- [Eight free stories at temperature 0.8](results/stories-6m-step-3000-free.json).
- [Eight free stories at temperature 0.5](results/stories-6m-step-3000-free-temperature-05.json).

The cookie-sharing continuation is a clear, short success: Sam and Ella both
want the cookie, decide to share it, and do so. The text repeats itself, but
keeps its characters and resolves the opening problem. The boat continuation
also begins with a relevant action, using the stick to move the boat, before
drifting into an unrelated ball game. Most other prescribed continuations still
lose the premise or confuse identities.

At temperature 0.5, the free story beginning “Once upon a time,” with seed 2000
follows Lucy to the park, where she meets a sad dog, offers to help, and plays
with it. Its repeated reference to a bed and the tree-hole episode are weak
lead-ins, but the central interaction and ending are understandable. Other
outputs still expose major gaps: fruit becomes reachable without an explanation,
a ball fits inside itself, and a bird is also called a turtle. Temperature 0.8
continues to produce more disconnected events and character changes.

These are concrete examples of limited proof-of-concept coherence within the
full retained sets. They do not establish reliable story generation or prompt
following. The same run continues toward its configured 100M-token budget.

### Step 3,500 assessment

At 3,500 updates / 57,344,000 tokens, fixed-window validation loss is **1.70716**.
The [eight prescribed continuations](results/stories-6m-step-3500.json),
[free stories at temperature 0.8](results/stories-6m-step-3500-free.json), and
[free stories at temperature 0.5](results/stories-6m-step-3500-free-temperature-05.json)
use the same prompts, seeds, and generation limits as before.

The cookie-sharing continuation that held its premise at step 3,000 now changes
Sam into Tim and Lucky and fails to resolve the disagreement within the limit.
Other prescribed continuations also change identities or abandon their openings.
A lower next-token loss therefore does not imply that every fixed seeded
continuation improves.

At temperature 0.5, “Once upon a time,” with seed 2001 produces a simple scene
of Lily and Tim playing with a ball at the park. It is repetitive and has a weak
ending, but keeps its central characters and activity. Most other free outputs
still have significant gaps: the rabbit develops wings, a girl flies to a bird
without explanation, and characters' roles change during dialogue. The model
can produce limited coherent passages, but generation remains inconsistent.
All 24 outputs are retained, and the configured training run continues.

### Step 4,000 assessment

At 4,000 updates / 65,536,000 tokens, fixed-window validation loss is **1.66812**.
The [expanded evaluation](results/stories-6m-step-4000-evaluation.json) gives
**1.71480** over 65,536 held-out tokens (perplexity 5.55556), down from 1.79643
at step 3,000 under the same protocol. Complete sample sets are retained:

- [Eight prescribed continuations](results/stories-6m-step-4000.json).
- [Eight free stories at temperature 0.8](results/stories-6m-step-4000-free.json).
- [Eight free stories at temperature 0.5](results/stories-6m-step-4000-free-temperature-05.json).

The prescribed continuations still fail to sustain their opening situations.
The feather remains present briefly before an unrelated road scene; Nora becomes
Mora and abandons watering the plant; the cookie-sharing scene turns into a
chase. The free stories at temperature 0.8 also retain frequent identity and
cause-and-effect errors.

At temperature 0.5, “Once upon a time,” with seed 2000 produces a followable
central plot: Sue's ball blows away, her parents help search, and they find it
under a tree. Sue and her parents retain their roles, and the search explains
the resolution. There is still an awkward transition from forgetting the ball
to playing with it. Other lower-temperature samples continue to confuse roles
or actions, including a rabbit and a bear both called Remy whose roles are hard
to follow, and a ball being given to a shelf. This is further evidence that
simple coherent passages are possible,
while reliability remains limited. Training continues toward the configured
100M-token budget.

### Step 4,500 assessment

At 4,500 updates / 73,728,000 tokens, fixed-window validation loss is **1.64380**.
The original full-forward assessment protocol is unchanged. All outputs are
retained:

- [Eight prescribed continuations](results/stories-6m-step-4500.json).
- [Eight free stories at temperature 0.8](results/stories-6m-step-4500-free.json).
- [Eight free stories at temperature 0.5](results/stories-6m-step-4500-free-temperature-05.json).

The prescribed continuations still break their premises: Mia's blue feather
becomes orange, the boat falls off itself, and the one-word robot speaks full
sentences. Lower loss has not solved reliable continuation of these openings.

Some free stories are more followable. At temperature 0.5, the “Once upon a
time,” sample with seed 2001 has Sue find a box, ask her mother about it, open
it, and share the cake inside. The rabbit sample with seed 2002 keeps Remy and
Benny's roles clear: the ball is too heavy for Remy, Benny helps push it, and
they play together. Its final sentence repeats. At temperature 0.8, seed 2003's
Tim-and-Sue ball scene also sustains a simple activity, despite an invented
sound and awkward wording.

Other outputs still contain major contradictions, including a dog that is
“not a dog, but a big, friendly dog,” and characters opening a shadow like a
box. These samples support the modest proof-of-concept goal of producing
some coherent passages, while showing that generation is not reliable.
Training continues toward the configured 100M tokens.

### Step 5,000 assessment

At 5,000 updates / 81,920,000 tokens, fixed-window validation loss is **1.61727**.
The [expanded evaluation](results/stories-6m-step-5000-evaluation.json) gives
**1.66115** over the same 65,536 held-out tokens (perplexity 5.26536), down from
1.71480 at step 4,000. Complete sample sets are retained:

- [Eight prescribed continuations](results/stories-6m-step-5000.json).
- [Eight free stories at temperature 0.8](results/stories-6m-step-5000-free.json).
- [Eight free stories at temperature 0.5](results/stories-6m-step-5000-free-temperature-05.json).

The prescribed continuations remain unreliable. Nora's plant scene changes
into a scene with Meff the frog and Jack, the robot ignores its one-word
constraint, and the cookie becomes an unrelated apple. The boat continuation
starts with a relevant rescue but loses consistency afterward.

At temperature 0.8, “Once upon a time,” with seed 2001 sustains a central
sharing scene: Tim wants to join Sue, she initially refuses, then they agree
to take turns. The setup around finding and owning the pipe is awkward, but
the dialogue keeps their roles. Seed 2002 keeps Tim's spaghetti-sharing scene
followable, with repetition and weak transitions. Other outputs confuse
identities or positions, including a second character also named Remy and an
apple on the ground that is too high to reach.

Lower temperature still does not guarantee coherence. One sample buys money
at a store and gives contradictory instructions about taking a ball; another
has an owl offer help with a heavy rock but never perform the action. The
model continues to produce some understandable passages, alongside substantial
failures. The remaining configured training continues without changing data,
model dimensions, or the evaluation protocol.

### Step 5,500 assessment

At 5,500 updates / 90,112,000 tokens, fixed-window validation loss is **1.60331**.
All three complete sample sets are retained:

- [Eight prescribed continuations](results/stories-6m-step-5500.json).
- [Eight free stories at temperature 0.8](results/stories-6m-step-5500-free.json).
- [Eight free stories at temperature 0.5](results/stories-6m-step-5500-free-temperature-05.json).

The feather continuation is now short and faithful: Mia shows the feather to
her grandmother, who smiles and responds. It is a modest continuation rather
than a developed plot. Most other prescribed outputs still fail: Ben's mother
calls him Lily, Nora's plant becomes unrelated objects, and the robot changes
color and leaves its opening situation behind.

The temperature-0.8 “Once upon a time,” sample with seed 2003 keeps Tim's simple
ball-playing scene understandable, including asking his mother and later
playing with friends. At temperature 0.5, the rabbit opening with seed 2000
produces a coherent short scene: Remy finds a hanging string, invites Benny
to play, and they play together. It repeats the friendship idea, but retains
the characters and activity throughout.

The rest of the set still contains substantial failures. A rabbit develops a
beak and picks up a tree, the bird Red thanks itself, and a rock scene becomes
an unexplained sequence of keys and doors. Lower loss continues to coexist
with unreliable individual samples. The full configured run is still active.

Both cached CLI drivers reproduced the complete Remy-and-Benny passage
byte-for-byte, and both matched the original full-forward assessment. The
[comparison record](results/driver-story-5500.json) retains all 461 output bytes,
the checkpoint hash, and the sampling settings. Reproduce it with either
`--backend=php` or `--backend=native`:

```sh
php85 -d ffi.enable=1 -d memory_limit=2G bin/tinystory sample \
    runs/stories-6m/checkpoints/step-0005500 "One day, a little rabbit" \
    --backend=php --tokens=256 --temperature=0.5 --top-k=40 --seed=2000
```

### Step 6,000 assessment

At 6,000 updates / 98,304,000 tokens, fixed-window validation loss is **1.59668**.
The [expanded evaluation](results/stories-6m-step-6000-evaluation.json) gives
**1.63585** over 65,536 held-out tokens (perplexity 5.13383), compared with
1.66115 at step 5,000. All samples are retained:

- [Eight prescribed continuations](results/stories-6m-step-6000.json).
- [Eight free stories at temperature 0.8](results/stories-6m-step-6000-free.json).
- [Eight free stories at temperature 0.5](results/stories-6m-step-6000-free-temperature-05.json).

The cookie continuation keeps Sam and Ella and a simple consequence: a bird
takes the cookie while they both want it, leaving neither with it. It remains
repetitive and has awkward wording. The short, faithful feather response from
step 5,500 is gone; this version abandons the feather for a hill and tree scene.
Other prescribed outputs still confuse identities, locations, or actions.

The temperature-0.8 free stories frequently drift. Lower-temperature outputs
are mixed: the rabbit sample with seed 2002 keeps Remy and Rosie in a simple
playing-and-resting scene, while other outputs repeat whole actions or switch
who needs help. Lily's toy-sorting story repeats putting the toys in a box;
the tree-climbing story has an owl ask for help without a clear cause. The
better held-out loss does not imply uniformly better stories. The final 104
configured updates continue on the same existing corpus.

## Cached inference

Both drivers now support a per-generation attention key/value cache. Training
math and the live training process are unchanged. Generation falls back to full
forward passes when the context slides, because learned absolute positions
make the old cache invalid. The assessment script explicitly retains full
forward passes for continuity with previous results.

On checkpoint 3,000, the same seeded cookie-sharing passage was measured with
both inference paths:

| Driver and mode | Generation time |
| --- | ---: |
| Native, full forward | 0.239 s |
| Native, cached | 0.088 s |
| PHP, cached, first measurement | 26.645 s |
| PHP, full forward | 1,047.873 s (17 min 28 s) |
| PHP, cached, immediately after the full run | 24.618 s |

All five outputs are byte-identical. Timings include prompt prefill and exclude
checkpoint loading. The observed PHP full/cached wall-time ratio is **42.6×**,
but this is not a controlled estimate of the cache's speedup: training ran
concurrently, and unrelated host load varied substantially. During the full
run, the machine's one-minute load average reached 50.94. The practical result
is that the cached pure-PHP showcase produced this complete passage in about
25 seconds, while the native driver remains far faster.

The cache also reproduced all 24 saved checkpoint-4,000 native samples exactly.
That is a regression check on these inputs, not a claim of bitwise agreement for
every floating-point execution or sampled continuation. [Raw evidence](results/inference-cache.json)
contains settings, outputs, hashes, timings, and the comparison count. Reproduce
the timed sample with:

```sh
php85 -d ffi.enable=1 examples/benchmark-generation.php \
    runs/stories-6m/checkpoints/step-0003000 php cached
```

Select `native` or `php`, and `full` or `cached`. The full PHP mode can take many
minutes. No generated sample is added to the training dataset.

## Vectorized GELU

A five-second sample of the running process attributed roughly 40% of the
main thread's sampled work to GELU's scalar hyperbolic-tangent calculations.
The macOS kernel now evaluates the same tanh approximation with Accelerate
vForce. No model structure, training data, or optimizer setting changed.

Five complete training updates from identical initial weights and data seeds:

| Measurement | Scalar tanh | Vectorized tanh |
| --- | ---: | ---: |
| Total time | 21.889 s | 14.539 s |
| Mean tokens/second | 3,742 | 5,634 |

This is a **1.51× speedup** in full updates, not only a kernel microbenchmark.
The main trainer was running concurrently during both benchmark runs, so these
absolute throughputs include contention. The maximum corresponding loss
difference over the five updates was 1.76×10⁻⁹. Raw measurements are saved as
[baseline](results/gelu-baseline.json) and
[vectorized](results/gelu-vectorized.json).

All gradient, finite-difference, recovery, and parity tests pass, along with an
additional GELU test covering vector tails and saturated inputs. A comparison
using trained checkpoint 264 found loss difference 2.06×10⁻⁸ and relative L2
difference 6.56×10⁻⁷ across all parameter gradients.

Training stopped cleanly at step 264 and resumed from that exact checkpoint
with source state `260a7cc`, preserving weights, moments, schedule, and RNG.
Early resumed updates run around 6,600–7,100 tokens/s. At that rate, the remaining
95.7M tokens require roughly 3.7–4.0 hours of update time, plus evaluation and
checkpoint overhead. This remains an estimate.

To repeat a five-update benchmark with a separately built native library:

```sh
php85 -d ffi.enable=1 -d memory_limit=2G examples/benchmark-step.php PATH_TO_LIBRARY
```

## Microbatch sizing

A short sweep kept each optimizer update at 64 windows × 256 tokens and changed
only the number of windows processed together. Every case started from the same
random weights and data seed, running five full updates. The main trainer stayed
active throughout. Measurements are listed in execution order:

| Microbatch × accumulation | Time for five updates | Peak PHP memory |
| --- | ---: | ---: |
| 8 × 8 | 28.49 s | 516 MB |
| 16 × 4 | 15.26 s | 908 MB |
| 8 × 8, repeated | 18.17 s | 516 MB |
| 16 × 4, repeated | 17.05 s | 908 MB |
| 32 × 2 | 25.94 s | 1,692 MB |
| 16 × 4, repeated again | 27.29 s | 908 MB |

Corresponding losses differed by at most 3.84×10⁻⁹. Memory use increases clearly,
but timing varies substantially even for identical configurations. The best
16-window result is encouraging; these measurements do not establish a stable
speedup under the machine's changing load. The live run retains 8 × 8.

All [raw measurements](results/microbatch-sweep.json) are retained. To repeat a
case, pass an optional microbatch to the benchmark; accumulation is adjusted
automatically to keep the effective batch unchanged:

```sh
php85 -d ffi.enable=1 -d memory_limit=2G examples/benchmark-step.php native/build/libtinystory.dylib 16
```

## FFI allocation experiment

A five-second profile after step 3,000 placed 859 of 4,211 main-thread samples
inside buffer zeroing called by `FFI::new` (about 20%). An isolated copy of the
native driver therefore tested `FFI::new(..., owned: true, persistent: true)`.
PHP documents this as allocating on the system heap while retaining automatic
release with the owning CData object; see the [FFI allocation reference](https://www.php.net/manual/en/ffi.new.php).
The production driver and live trainer kept the default request-heap allocator.

Four five-update benchmarks used identical initial weights, data seeds, model,
native library, and effective batch. They ran in the following order while the
main trainer remained active:

| Allocator | Five-update time | Peak resident memory | PHP-reported peak memory |
| --- | ---: | ---: | ---: |
| Request heap | 15.15 s | 580 MB | 516 MB |
| System heap | 13.90 s | 1,173 MB | 4 MB |
| System heap, repeated | 15.01 s | 1,198 MB | 4 MB |
| Request heap, repeated | 14.63 s | 575 MB | 516 MB |

Resident memory comes from macOS `/usr/bin/time -l`; the PHP counter does not
include system-heap tensor storage. Both metrics are retained in the
[full measurements](results/allocation-comparison.json), along with individual
update timings, losses, gradient norms, page reclaims, and source hashes.

All corresponding losses and gradient norms were identical. The first timing
pair favored the system heap, while the reverse-order pair favored the request
heap. There is no consistent speedup in these short measurements, and peak
resident memory increased with the candidate. The current allocator remains
in use. This experiment does not establish that a reusable tensor-buffer pool
would or would not help; that would be a separate ownership and memory-lifetime
change.

## Native versus pure PHP

The independent PHP driver can also resume a trained checkpoint, calculate
gradients, and apply AdamW. A small matched benchmark used the completed
366,336-parameter checkpoint and its saved optimizer moments. Each driver ran
three updates with batch 1, sequence length 16, and learning rate 0.0001, using
identical token windows from the existing training split.

| Measurement | Native | Pure PHP |
| --- | ---: | ---: |
| Total time for three updates / 48 tokens | 0.00974 s | 3.69297 s |

The native driver was roughly **379× faster in this small measurement**. This
includes gradient clearing, forward/backward, clipping, and AdamW; checkpoint
loading is excluded. Corresponding losses differed by at most 2.47×10⁻⁷.
The main training run was active concurrently. Three short
updates are a demonstration, not a reliable throughput estimate for the larger
model or its production batch size. In particular, do not multiply the main
run's duration by this ratio to predict a full PHP training run.

Raw [native](results/driver-native.json) and [PHP](results/driver-php.json) results
include matching weights, optimizer, and sampled-window hashes. Repeat with:

```sh
php85 -d ffi.enable=1 -d memory_limit=2G examples/benchmark-driver.php runs/tiny-pilot native
php85 -d memory_limit=2G examples/benchmark-driver.php runs/tiny-pilot php
```

The benchmark only changes its in-memory copy; it does not save a checkpoint.

The trained **5,853,184-parameter** checkpoint at step 2,000 was also loaded
through both CLI drivers. With the same prompt, seed, temperature, and a limit
of 12 new tokens, their outputs were byte-for-byte identical. The
[comparison record](results/driver-generation-6m.json) preserves both outputs
and their hashes. This checks practical interchangeability on the larger trained
model; it does not imply that float32 and PHP double arithmetic will produce
identical text for every long sampled continuation.

```sh
php85 -d ffi.enable=1 bin/tinystory sample runs/stories-6m/checkpoints/step-0002000 \
    'Once upon a time,' --tokens=12 --temperature=0.5 --seed=2003
php85 -d memory_limit=2G bin/tinystory sample runs/stories-6m/checkpoints/step-0002000 \
    'Once upon a time,' --tokens=12 --temperature=0.5 --seed=2003 --backend=php
```

The comparison was extended to the complete cookie-sharing passage from
checkpoint 3,000. Both CLI drivers exited successfully and produced the same
311-byte output, including the prompt and final newline. The
[full-passage record](results/driver-story-6m.json) includes both outputs,
generation settings, and hashes. This case comes from the already retained
eight-prompt assessment, whose quality limitations are described above.

```sh
php85 -d ffi.enable=1 bin/tinystory sample runs/stories-6m/checkpoints/step-0003000 \
    'Sam and Ella found one cookie. They both wanted it, so' \
    --backend=native --tokens=128 --temperature=0.8 --seed=1004
php85 -d memory_limit=2G bin/tinystory sample runs/stories-6m/checkpoints/step-0003000 \
    'Sam and Ella found one cookie. They both wanted it, so' \
    --backend=php --tokens=128 --temperature=0.8 --seed=1004
```

## Recovery smoke check

A separate CLI run was sent SIGINT during training. It finished its active
update, evaluated, and saved step 102. Resuming that checkpoint for one further
update successfully saved step 103. This complements the deterministic recovery
tests with an actual process-signal check.

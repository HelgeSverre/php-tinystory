# Working with datasets

The model learns next-token prediction. A dataset gives that prediction task a
purpose: plain stories teach continuation; prompt/answer records teach answers
conditioned on a brief. Instruction tuning uses the same transformer and tensor
drivers, with a different record layout and loss mask.

## Reproduce the instruction round

These commands use the existing local base checkpoint. A fresh checkout first
needs to train that base model using the README's pretraining instructions.
The instruction source download is about 2.69 GB.

```sh
php85 bin/tinystory data:download \
    --dataset=tinystories-instruct --directory=data/raw-instruct

php85 -d memory_limit=2G bin/tinystory data:prepare \
    --dataset=tinystories-instruct --raw=data/raw-instruct \
    --destination=data/instruct-4096-c256 --records=50000 \
    --tokenizer=runs/stories-6m/checkpoints/step-0006104/tokenizer.json \
    --context=256 --completion-only --test-fraction=0.2 \
    --exclude-training-data=data/stories-4096

php85 -d ffi.enable=1 -d memory_limit=2G bin/tinystory train runs/my-instruct \
    --config=config/instruct.json --data=data/instruct-4096-c256 \
    --initialize=runs/stories-6m/checkpoints/step-0006104

# Continue after interruption, preserving the saved schedule and optimizer.
php85 -d ffi.enable=1 -d memory_limit=2G bin/tinystory train runs/my-instruct \
    --resume=runs/my-instruct

php85 -d ffi.enable=1 bin/tinystory sample runs/my-instruct \
    --prompt-file=examples/prompts/boat.txt --tokens=192 --temperature=0.5

# Use validation while developing; reserve test for a final comparison.
php85 -d ffi.enable=1 bin/tinystory evaluate runs/my-instruct \
    --split=test --batches=64
php85 -d ffi.enable=1 bin/tinystory evaluate:instructions runs/my-instruct \
    --data=data/instruct-4096-c256 --split=test --limit=128
```

`--initialize` copies weights, not the old optimizer or schedule. It requires the
same architecture and exact tokenizer mapping. Vocabulary size alone is not
enough: changing which token ID means which word would invalidate the embeddings.
To train from scratch, omit `--initialize` and let preparation fit a tokenizer;
set the model's vocabulary size to match it.

TinyStoriesInstruct's adapter turns the existing metadata into a prompt ending
in `Story:\n`, followed by the existing story as its answer. Some source records
put their summary after the story; preparation moves those metadata sections
before the answer. It generates no new briefs or answers. Pin-specific damaged
fragments and split statistics are documented in [data provenance](data-provenance.md).

## Add a mapped dataset

Create `config/datasets/my-corpus.json` with a stable revision, license, source
files, byte sizes, and SHA-256 hashes. For a Hugging Face repository, `name` is
`owner/dataset` and `revision` is a commit SHA. An explicit HTTPS `url` per file
can point elsewhere. Locally supplied files need no URL: place them under the
`--raw` directory and run preparation directly. Source hashes are always checked.

This JSONL example maps top-level string fields `question` and `answer`. Replace
the placeholders with the actual source metadata before running it:

```json
{
    "name": "owner/my-corpus",
    "revision": "<pinned commit or local source version>",
    "license": "<source license>",
    "reader": {
        "format": "jsonl",
        "prompt": "question",
        "completion": "answer",
        "separator": "\n\n"
    },
    "files": {
        "train": {
            "file": "train.jsonl",
            "bytes": 12345,
            "sha256": "<64 lowercase hexadecimal characters>"
        },
        "validation": {
            "file": "validation.jsonl",
            "bytes": 1234,
            "sha256": "<64 lowercase hexadecimal characters>"
        }
    }
}
```

For example, a source row `{"question":"How do I list files?","answer":"ls"}`
becomes prompt `How do I list files?\n\n` and completion `ls`. The separator is
part of the prompt; use the same format when sampling. For task labels or chat
turn markers, store the complete formatted prompt in a source column or implement
an adapter. The field mapper does not guess a chat template.

```sh
php85 bin/tinystory data:download --dataset=my-corpus --directory=data/raw-my-corpus
php85 bin/tinystory data:prepare --dataset=my-corpus \
    --raw=data/raw-my-corpus --destination=data/my-corpus-4096 \
    --context=256 --completion-only --test-fraction=0.2
```

The supplied source must have train and validation files. With a positive
`--test-fraction`, answer hashes deterministically divide the official validation
file into validation and test. This is a local partition, not a claim that the
upstream dataset supplies an official test split.

Available readers:

| Format | Settings | Meaning |
| --- | --- | --- |
| `text` | `delimiter`, default `<\|endoftext\|>` | Each delimited document is a completion with no prompt. |
| `jsonl` | `completion`, optional `prompt`, `separator` | One object per line; mapped fields must be strings. |
| `csv` | Same field mapping as JSONL | Header names select columns; quoted commas and multiline cells work. |
| `tinystories-instruct` | Pin-specific `exclude_records` on source files | Parses metadata sections and the story body. |

JSONL/CSV default to completion field `text`, no prompt, and separator `\n\n`.
The current readers do not load Parquet, nested chat arrays, or run Hugging Face
Python loading scripts. Such sources need a new reader or a pinned export.
A novel reader implements `Data\Readers\Reader`, yields `Example` objects, and
adds one case to `DatasetDefinition::reader()`.

## Choose a training layout

Without `--context`, preparation creates a continuous token stream for random
windows. This is the original plain-story pretraining mode. With `--context=N`,
it writes whole indexed records, each fitting at most N input/target positions.
`--completion-only` requires that record mode and excludes prompt and padding
from loss. It still teaches the model to predict the end-of-answer EOS token.

Long examples are excluded and counted. This avoids training on chopped answers,
but biases the prepared subset toward shorter texts. Increasing context requires
matching model configuration; this implementation rejects initializing from a
checkpoint with a different architecture. It does not automatically extend learned
position embeddings.

Deduplication hashes trimmed answers, not prompts. Different briefs for exactly
the same answer therefore share one identity. Held-out identities are reserved
before tokenizer fitting and training selection. `--exclude-training-data` also
checks held-out answers against the earlier prepared training set; retain its
`dedup.sqlite` and manifest. These checks detect exact overlap, not paraphrases.

Preparation refuses an existing destination. Use a new directory for changed
settings. `--records=0` processes all eligible training records; otherwise the
first N eligible unique records are retained. The tokenizer is fitted on up to
`--tokenizer-records` eligible training records before context-length filtering,
unless `--tokenizer` supplies an existing mapping.

The manifest records all settings and hashes. Each split contains a uint16 LE
`.bin` token file and a `.jsonl` copy of its normalized examples. Record mode
also writes a `.idx` file with 16-byte entries: uint64 LE token offset, uint32 LE
token count, and uint32 LE first supervised token. Training verifies the token,
index, and tokenizer fingerprints; instruction evaluation additionally verifies
the example file it reads.

## Interpret evaluation

`evaluate` reports teacher-forced mean cross-entropy and perplexity, weighted by
supervised tokens. It uses deterministic sampled batches; increase `--batches`
for a larger sample. Compare checkpoints on the same dataset, tokenizer, and
settings. Comparing different corpora's losses does not measure improvement.

`evaluate:instructions` is currently a TinyStories-style literal adherence check:
whole required words and whitespace-normalized exact sentences. It retains every
prompt, reference, generated answer, seed, limit flag, and score. It does not grade
summaries, narrative features, factual correctness, or shell-command safety.
A different purpose should supply its own evaluation criteria alongside the data.

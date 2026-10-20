# Data provenance

The experiment uses Ronen Eldan and Yuanzhi Li's
[TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories),
specifically its existing `TinyStoriesV2-GPT4` training and validation files.
The dataset is described in [TinyStories: How Small Can Language Models Be and
Still Speak Coherent English?](https://arxiv.org/abs/2305.07759).

The source dataset declares **CDLA-Sharing-1.0**. Its license is separate from
this project's MIT code license. See the
[dataset card](https://huggingface.co/datasets/roneneldan/TinyStories/blob/main/README.md)
and [Community Data License Agreement – Sharing 1.0](https://cdla.dev/sharing-1-0/).
Downloaded corpora and checkpoints are excluded from Git.

Pinned source revision:
`f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `TinyStoriesV2-GPT4-train.txt` | 2,227,753,162 | `6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443` |
| `TinyStoriesV2-GPT4-valid.txt` | 22,502,601 | `6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d` |

`src/Data/Corpus.php` holds the pinned URLs and digests. Download writes
`data/raw/source.json`; preparation writes a manifest containing source hashes,
tokenizer hash, selection limits, deduplication counts, and output-file hashes.

For the initial prepared subset, BPE was fitted on the first 20,000 eligible
training stories. The tokenized training set contains the first 200,000 unique
eligible training stories. All 27,630 validation stories are kept separately.
Deduplication compares SHA-256 of trimmed full story text and reserves
validation examples before admitting training examples. No exact duplicates
were removed in this particular subset.

A spot-check selected four training stories with seed 20261020: zero-based
indices 33,263, 60,037, 139,963, and 176,578. Their prepared token sequences were
located by story boundaries, decoded, and compared with the trimmed source
text; all four matched exactly. The [check record](results/prepared-story-check.json)
retains byte offsets, token counts, and both text hashes. These four source
stories have stable characters and understandable plots. This is a small
content and preparation check, not a quality audit of the whole corpus.

No additional generated training data or paid generation API calls are used.
Strings inside unit tests are test fixtures, not additions to the training set.

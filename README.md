# Subword Tokenizer Lab

**A reproducible byte-level tokenizer for product titles and SKUs, from scratch.**

Why does an LLM use different numbers of tokens for the same amount of text? Train a small tokenizer on fictional catalog titles, then test how well it compresses unseen titles and multilingual text without losing a byte.

[Concepts](docs/concepts.md) · [Revision exercise](docs/exercise.md) · [Results](results/metrics.json) · [LinkedIn draft](docs/linkedin.md)

## Results

All 36 held-out titles round-trip exactly, including unseen scripts, emoji, combining marks and leading zeros.

| Merge budget | Actual vocabulary | Familiar titles (24) | Stress titles (12) |
| ---: | ---: | ---: | ---: |
| 0 | 256 | 834 tokens | 375 tokens |
| 20 | 276 | 540 | 298 |
| 80 | 336 | 310 (−62.83%) | 288 (−23.20%) |
| 160 | 377 | 265 | 288 |

![Byte baseline versus BPE](results/compression.svg)

The 80-merge model needs fewer sequence positions than raw bytes. The multilingual stress corpus improves much less: the training distribution is English-heavy. These counts are not a benchmark against commercial LLMs, model quality, latency, or actual billing.

## Run

Python 3.12, standard library only (no downloads or API credentials).

```bash
python -m unittest discover -s tests -v
python benchmark.py
python tokenizer.py encode results/model.json "navy cotton shirt | SKU TE-0002-00"
python tokenizer.py decode results/model.json '[99,97,102,195,169]'
# café
# Train your own from a UTF-8 text file, one document per line:
python tokenizer.py train titles.txt custom.json --merges 80
```

## How it works

```
UTF-8 text → bytes 0..255 → count adjacent pairs → frequent pair merge
         → ordered merge table → encode unseen text → token IDs
         → expand token bytes → UTF-8 decode → exact original text
```

At each training step, count adjacent token pairs independently inside each document; choose highest count (ties: lexicographic token ID order), then replace non-overlapping occurrences left-to-right. New IDs start at 256. Stop at budget or when no pair occurs twice. Encoding replays learned merges; decoding expands the byte vocabulary. No normalization, unknown token or special token injection.

The experiment uses distinct synthetic SKUs for 48 training and 24 familiar evaluation documents (same title templates, new IDs), plus 12 shifted evaluation examples. It is a controlled demonstration of distribution shift, not a representative corpus. The same fixed held-out sets illustrate the budget tradeoff; no model selection or independent final test is claimed.

## Course ledger

| Lesson | Status in this lab |
| --- | --- |
| [05.01 Text processing](https://aiengineeringfromscratch.com/learn/nlp-foundations-to-advanced/text-processing) | Lossless tokenization implemented; stemming/lemmatization pending |
| [05.19 Subword tokenization](https://aiengineeringfromscratch.com/learn/nlp-foundations-to-advanced/subword-tokenization) | Byte BPE implemented; WordPiece and Unigram explained only |
| [10.01 Tokenizers](https://aiengineeringfromscratch.com/learn/llms-from-scratch/tokenizers) | BPE vocabulary tradeoff measured; external library comparison pending |
| [10.02 Building a tokenizer](https://aiengineeringfromscratch.com/learn/llms-from-scratch/building-a-tokenizer) | Training, encoding, decoding, serialization and tests implemented; production optimizations pending |

Original AI-assisted learning artifact inspired by the linked curriculum, not a course solution or proof of learner completion. All inputs are fictional. No employer data.

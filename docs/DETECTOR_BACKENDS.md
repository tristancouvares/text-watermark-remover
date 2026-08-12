# Detector backend contribution guide

Detector output is the boundary between “rewritten” and “verified removed,” so
new backends must fail closed and reproduce a public reference implementation.

## Required contract

Implement `Detector.detect(text, prompt=None) -> DetectionResult` and provide:

- a finite scheme score and threshold;
- an explicit `is_watermarked` decision;
- the scheme identifier;
- a p-value when the reference scheme defines one;
- no positive or clear result when tokenization, key material, or scoring fails.

The exact generation-time tokenizer, vocabulary size, key, prefix/seeding
scheme, green-list fraction, and threshold are part of the detector. A score
from “close enough” parameters is not usable verification.

## Built-in reference math

Install `pip install ".[detectors]"` for PyTorch, Transformers, and NumPy. KGW
and EXP deliberately use PyTorch’s seeded random number generator to match the
reference implementation; Unigram uses its SHA-256-derived NumPy seed.

Example configuration (use a synthetic key in the repository):

```json
{
  "scheme": "kgw",
  "tokenizer": "path-or-hugging-face-tokenizer-id",
  "vocab_size": 50272,
  "gamma": 0.5,
  "hash_key": 15485863,
  "prefix_length": 1,
  "threshold": 4.0,
  "device": "cpu"
}
```

KGW's `device` must match the reference generation/detection RNG device.
Unigram accepts `gamma`, `hash_key`, and `threshold`. EXP accepts `hash_key`,
`prefix_length`, and `threshold`. Values must match watermark generation.

## Parity tests

Every backend contribution should include frozen, synthetic fixtures produced
by the cited implementation:

1. tokenizer IDs and vocabulary size;
2. key and all public scheme parameters;
3. expected raw score to a documented tolerance;
4. expected threshold decision;
5. short-input, invalid-ID, missing-dependency, and non-finite failure cases.

Test at least one watermarked and one clear sequence. Do not download a model in
the default unit-test suite; place slow integration tests behind an explicit
marker or workflow.

## Benchmark use

The dataset is JSONL with `id`, `text`, and `prompt`. Paper mode requires the
original prompt.

```bash
watermark-remove benchmark \
  --input benchmark/cases.jsonl \
  --detector-config detector.json \
  --output benchmark/results.json \
  --provider local --model llama3.2 \
  --seeds 0,1,2
```

The report retains before/after scores, decisions, quality, accepted steps,
proposal count, latency, model token usage, optional estimated cost, and 95%
confidence intervals for paper, paraphrase, back-translation, and structural
baselines.

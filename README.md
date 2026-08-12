# Signal Shift / text-watermark-remover

**Research alpha v0.4.0.** A local-first, detector-aware, quality-gated toolkit
for testing statistical text watermarks.

It rewrites text and measures before/after watermark scores when—and only
when—you supply the exact keyed detector. A changed string is not proof of
watermark removal.

## Easiest private setup (Mac)

1. Install and open [Ollama](https://ollama.com/download).
2. Download this repository, then double-click **`Start Signal Shift.command`**.
3. Approve the one-time `llama3.2` download. A local browser window opens.

There is no account, paid API key, upload, or telemetry. The launcher creates a
private Python environment in the folder and the browser talks only to Ollama
on this computer.

Already comfortable with a terminal?

```bash
pip install .
ollama pull llama3.2
watermark-remove app
```

Run `watermark-remove doctor` if the browser says the model is unavailable.

## What the result means

| Claim | Supported? |
|---|---|
| Rewrites text with quality checks | Yes |
| Keeps local-mode text on the computer | Yes; the model endpoint is restricted to loopback |
| Verifies a watermark was removed | Only with the matching real detector |
| Implements the paper’s empirical attack | Partially; paper mode implements the local span walk and prompt-relative quality gate |
| Proves the paper’s mixing assumptions | No |

Without a usable detector, the status is `unverified`. `verified_removed`
requires `before=watermarked` and `after=clear` under the same keyed detector.

This project intentionally does not scrub PDF, Office, image, or filesystem
metadata. That is a different product with document-corruption risks.

## Local provider security

The `local` provider supports Ollama and OpenAI-compatible servers at exactly
`localhost`, `127.0.0.1`, or `[::1]`. HTTP is allowed only for those loopback
hosts and no API key is read or sent. Remote and lookalike hostnames are
rejected. All non-loopback custom endpoints require HTTPS and a separately
named credential environment variable.

```bash
# Local Ollama/OpenAI-compatible rewrite; no key
watermark-remove rewrite --provider local --model llama3.2 \
  -i input.txt -o rewritten.txt

# Optional xAI path; content leaves the computer
export XAI_API_KEY=your-key
watermark-remove rewrite --provider xai --model grok-4.5 \
  -i input.txt -o rewritten.txt
```

The xAI host is locked to `https://api.x.ai`. `OPENAI_API_KEY` is never reused
for xAI, and a custom provider cannot use `XAI_API_KEY`.

## Two rewriting modes

### Heuristic (default)

A global, multi-chunk rewrite walk with source-relative fidelity checks. It
samples paraphrase, restructuring, synonym-heavy, and back-translation-style
proposals from a fixed mixture.

### Paper

Closer to Algorithm 1 in Zhang et al., *Watermarks in the Sand*
([arXiv:2311.04378](https://arxiv.org/abs/2311.04378)):

1. pick a chunk using token-weighted sampling;
2. replace a random 4–8 word, within-line span by character offsets;
3. stitch the entire document;
4. accept only when full-document prompt quality remains above the baseline;
5. stop on the global accepted-step/proposal budget or a real detector clearing.

Paper mode requires the original generation prompt.

```bash
watermark-remove rewrite --provider local --mode paper \
  --input input.txt --prompt-file prompt.txt --output rewritten.txt \
  --target-accepted 20 --max-proposals 200
```

Non-span bytes are preserved exactly for each proposal. The mathematical result
still depends on oracle mixing and quality assumptions this implementation does
not prove.

## Unicode inspection (separate and read-only by default)

```bash
watermark-remove inspect-unicode --input draft.txt
watermark-remove inspect-unicode --input draft.txt --json
```

Inspection reports invisible carriers, unusual spaces, joiners, variation
selectors, and bidirectional controls without modifying the text. Conservative
removal requires an explicit flag and a new output path:

```bash
watermark-remove inspect-unicode --input draft.txt --output reviewed.txt \
  --strip-suspicious
```

`--strip-suspicious` does not remove ZWJ/ZWNJ, variation selectors, or bidi
controls. `--include-contextual` does, and may change emoji, script shaping,
meaning, or display order. `--normalize-spaces` is also explicit. In-place
overwrites are refused.

## Real KGW, Unigram, and EXP detectors

Reference-compatible math is built in. It is optional because exact detection
requires PyTorch/Transformers and the tokenizer and parameters used at
generation time.

```bash
pip install ".[detectors]"
watermark-remove rewrite --provider local --input input.txt \
  --detector-config detector.json --output rewritten.txt
```

Example KGW configuration:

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

These values must match generation exactly. Do not commit production watermark
keys. See [the detector guide](docs/DETECTOR_BACKENDS.md) for scheme fields,
parity requirements, and failure behavior.

Verification outcomes:

| Before | After | Status |
|---|---|---|
| watermarked | clear | `verified_removed` |
| watermarked | watermarked | `verified_failed` |
| clear | clear | `not_watermarked_initial` |
| clear | watermarked | `detector_positive_after_clear` |
| missing/unusable | any | `unverified` |

An initially clear input returns immediately with zero proposals when
`stop_on_detector_clear=True`.

## Reproducible benchmark

Create JSONL cases containing `id`, `text`, and the original `prompt`:

```json
{"id":"case-1","prompt":"Explain the result.","text":"The generated response…"}
```

Then compare paper mode against ordinary paraphrasing, back-translation, and
structural outline/regeneration over multiple seeds:

```bash
watermark-remove benchmark \
  --input benchmark/cases.jsonl \
  --detector-config detector.json \
  --output benchmark/results.json \
  --provider local --model llama3.2 \
  --seeds 0,1,2
```

The JSON report records raw before/after detector scores and decisions, quality,
accepted steps, proposal count, latency, request/token counts, optional model
cost, and 95% confidence intervals. Pass current model prices explicitly with
`--input-price-per-million` and `--output-price-per-million`; prices are never
hard-coded. Local runs normally have zero API cost.

## Agent skill

The repository includes [`$research-text-watermarks`](skills/research-text-watermarks),
a Codex/Grok-style skill that routes agents through Unicode inspection, local
rewriting, detector verification, and benchmarking without overstating claims.
Copy that directory into your agent’s skills directory or reference it from the
repository.

## Python API

```python
from watermark_remover import Provider, RemoverConfig, WatermarkRemover

config = RemoverConfig(
    provider=Provider.LOCAL,
    model="llama3.2",
    target_accepted_steps=4,
)
result = WatermarkRemover(config).remove(open("input.txt").read())
print(result.rewritten)
print(result.verification_status)  # unverified without a detector
```

The public `Detector` protocol returns `DetectionResult(score, threshold,
is_watermarked, p_value, scheme)`. The legacy injected `score_fn` adapter path
remains supported for MarkLLM or another independently licensed backend.

## Privacy

- Local mode has no telemetry and restricts model requests to loopback.
- xAI/custom modes send source text, prompts, context, candidates, and quality
  checks to the configured endpoint, potentially multiple times.
- `--dry-run` uses local mocks and makes no model call; it is a plumbing demo,
  not a real rewrite model.
- Avoid `--text` and `--prompt` for sensitive content because command arguments
  can appear in history/process listings. Prefer input and prompt files.
- Candidate previews, model notes, and full exception chains are not retained by
  default. `--debug-sensitive-errors` is an explicit private-terminal opt-in.
- The browser binds only to `127.0.0.1`, uses a per-process request token, does
  not log requests, and caps request size. Browser extensions and other local
  processes remain outside the trust boundary.

Keep private cases and outputs outside the repository or under ignored
`inputs/` and `outputs/` directories.

## Development

```bash
python -m venv .venv
source .venv/bin/activate
pip install ".[dev]"
pytest -q
```

CI tests Python 3.10–3.12, builds and installs the wheel in a clean environment,
checks the legacy web package, and audits production Python/npm dependencies.
See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Release changes are in
[CHANGELOG.md](CHANGELOG.md).

The `site/` code is retained for development/history, but the paid hosted site
is intentionally disabled. The supported no-cost UI is `watermark-remove app`.

## Ethics and scope

Use this toolkit for research, red-teaming, and understanding watermark limits.
Do not use it to violate law, academic integrity, or platform terms. Watermarks
can still provide useful provenance friction even when not cryptographically
robust.

## References

1. Zhang et al., *Watermarks in the Sand*, ICML 2024 —
   [paper](https://arxiv.org/abs/2311.04378),
   [reference code](https://github.com/hlzhang109/impossibility-watermark)
2. Kirchenbauer et al., *A Watermark for Large Language Models* (2023).
3. Zhao et al., *Provable Robust Watermarking for AI-Generated Text* (2023).
4. Kuditipudi et al., *Robust Distortion-free Watermarks for Language Models* (2023).

MIT licensed. Detector attribution is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

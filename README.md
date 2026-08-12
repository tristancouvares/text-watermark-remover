# text-watermark-remover

**Status: research / alpha v0.3.0 — not a verified watermark product.**

A quality-gated LLM **rewriting** toolkit with an optional research mode inspired by:

> Zhang et al., *Watermarks in the Sand* — [arXiv:2311.04378](https://arxiv.org/abs/2311.04378) (ICML 2024)

### Read this first

| Claim | Supported? |
|---|---|
| Rewrites text with quality checks | Yes |
| Verifies a watermark was removed | **Only if you attach a real `Detector`** |
| Implements the paper’s full empirical attack | **Partially** (paper mode ≈ local span walk + prompt-relative Q) |
| Proves the paper’s mixing assumptions | **No** (theorem remains conditional) |

Without a detector, `RemovalResult.verification_status` is always **`unverified`**.  
`changed=True` only means the string differs. Output is named **`rewritten`**, not “cleaned.”

---

## Web quick mode

Version 0.3.0 adds the responsive **Signal Shift** web interface under [`site/`](site/).
It provides a bounded, one-pass rewrite followed by an independent structured
fidelity check. The server recomputes the overall score, rejects malformed or
weak candidates, applies per-user rate limits, keeps the xAI credential on the
server, and does not store source or rewritten text.

The web path is deliberately labeled **quick mode**. It is not the full paper
walk and always reports results as `unverified`; use the Python CLI with a real
detector for before/after verification and research-oriented paper mode.

To run it locally:

```bash
cd site
npm install
npm run dev
```

Production runtime requires `XAI_API_KEY`, `RATE_LIMIT_SALT`, and the Sites D1
binding declared in [`site/.openai/hosting.json`](site/.openai/hosting.json).

---

## Two explicit modes

### 1. `heuristic` (default)

Whole-core multi-pass rewriting with a **fixed** strategy mixture and **fixed** temperature.  
Optional source-relative **fidelity** gate. Product-oriented; **not** the theorem’s random walk.

### 2. `paper`

Closer to Algorithm 1 (global-state walk):

1. **Perturbation P** — fixed kernel: random 4–8 word span by **character offsets**, **within a single line** (never crosses CR/LF); Markdown structural tokens excluded when `preserve_formatting=True`; non-span bytes stay identical; constant temperature; no whole-document fallback on short cores  
2. **Quality Q** — prompt-relative on the **full** stitched document: require prompt \(x\); accept only if  
   \(Q(x, y') \ge Q(x, y) - \mathrm{allowed\_degradation}\)  
3. **Transition** — span proposals need only local span ≠ replacement (not a full-document 8% edit)  
4. **Budget** — global `target_accepted_steps` / `max_proposals`; chunks sampled token-weighted  
5. **Stop** — detector clear (if attached) and/or changed-token coverage; skip work if already clear  

Semantic equivalence to the original response is **not** the paper objective; a different but equally good answer to \(x\) is enough.

The paper’s experiments used ~hundreds of local proposals, **real** KGW/Unigram/EXP detectors, separate quality models, and independent GPT-4 evaluation (both orderings). Defaults here are smaller for interactive use.

---

## Privacy and data handling

**Live mode sends text off-device.** The CLI's live provider is xAI. During a
run, the source document, original prompt, neighboring context, candidate
rewrites, and model outputs may be sent to `api.x.ai` multiple times. Paper-mode
quality checks may send the full stitched document for each proposal. Python API
users can select a custom provider or attach detectors; those components have
their own data-handling behavior.

- `--dry-run` uses local mocks and makes no API calls. It is a plumbing/demo mode,
  not a private local implementation of the live rewriting model.
- Provider terms and retention settings apply. xAI currently documents 30-day
  default API request/response retention, with Zero Data Retention available for
  eligible teams: [xAI API Security](https://docs.x.ai/developers/faq/security).
- Do not process confidential, regulated, or personal information unless your
  provider agreement, account settings, and organizational policy permit it.
- This package has no telemetry or analytics. It writes document content only to
  the path explicitly supplied with `--output`; otherwise rewritten text goes to
  stdout.
- Candidate previews and provider-generated quality notes are not retained in
  `RemovalResult` diagnostics by default. Python callers must explicitly set
  `capture_content_previews=True` or `capture_model_notes=True` to retain them.
- `--text` and `--prompt` values can appear in shell history or process listings.
  Prefer stdin/`--input` and `--prompt-file` for sensitive material.
- Full exception chains are suppressed by default. The
  `--debug-sensitive-errors` option may print provider or document content and
  should be used only in a private terminal. Python callers have the equivalent
  `retain_sensitive_error_details=True` opt-in.

Keep source documents, prompts, and rewritten outputs outside the repository or
under the ignored `inputs/` and `outputs/` directories.

---

## Install

```bash
cd text-watermark-remover
python -m venv .venv && source .venv/bin/activate
pip install ".[dev]"          # preferred (copies package into site-packages)
# pip install -e ".[dev]"     # editable; see macOS note below
cp .env.example .env          # set XAI_API_KEY only — never reused as OpenAI
```

**macOS / Desktop note:** editable installs rely on `.pth` files. On some macOS setups (especially projects under iCloud Desktop), those files can get the `UF_HIDDEN` flag and Python’s `site` module will **silently ignore** them, so `import watermark_remover` fails. Prefer a normal `pip install ".[dev]"`, or run `chflags nohidden .venv/lib/python*/site-packages/*.pth` after editable install.

Provider/key coupling is strict: **`OPENAI_API_KEY` is never sent to xAI**.

---

## CLI

```bash
# Heuristic rewrite (unverified)
watermark-remove rewrite -i inputs/input.txt -o outputs/rewritten.txt --dry-run

# Paper-style span walk (requires prompt; still unverified without detector)
watermark-remove rewrite -i inputs/input.txt --prompt-file prompt.txt --mode paper \
  -o outputs/paper-rewritten.txt \
  --target-accepted 20 --max-proposals 200

# Toy detector plumbing only (NOT a real watermark scheme)
watermark-remove rewrite -i input.txt --mock-detector --dry-run

watermark-remove info
```

Primary command is **`rewrite`**. `remove` remains as a hidden alias.

---

## Python API

```python
from watermark_remover import (
    RemoverConfig,
    WatermarkRemover,
    PipelineMode,
    MockZScoreDetector,
    KGWDetectorAdapter,
    VerificationStatus,
)

# Unverified heuristic rewrite
cfg = RemoverConfig(mode=PipelineMode.HEURISTIC, dry_run=True, target_accepted_steps=4)
result = WatermarkRemover(cfg).remove(open("input.txt").read())
print(result.rewritten)
print(result.verification_status)  # unverified

# Paper mode
cfg = RemoverConfig(
    mode=PipelineMode.PAPER,
    context_prompt="Write a short news lede about…",
    target_accepted_steps=50,
    max_proposals=300,
    allowed_degradation=0.0,
)
# Attach a real detector when you have scheme keys / MarkLLM / reference impl:
# detector = KGWDetectorAdapter(score_fn=my_kgw_score)
# result = WatermarkRemover(cfg, detector=detector).remove(text, prompt=cfg.context_prompt)
```

### Detector protocol

```python
class Detector(Protocol):
    name: str
    def detect(self, text: str, *, prompt: str | None = None) -> DetectionResult: ...
```

`DetectionResult` includes `score`, `threshold`, `is_watermarked`, optional `p_value`.

**Verification status (before → after):**

| before | after | status |
|---|---|---|
| watermarked | clear | `verified_removed` |
| watermarked | watermarked | `verified_failed` |
| clear | clear | `not_watermarked_initial` |
| clear | watermarked | `detector_positive_after_clear` (CLI exit 6) |
| missing / unusable | * | `unverified` |

If the input is already clear and `stop_on_detector_clear=True`, the pipeline **does not rewrite**.

Adapters: `KGWDetectorAdapter`, `UnigramDetectorAdapter`, `ExpDetectorAdapter` — inject a real `score_fn` from [the authors’ repo](https://github.com/hlzhang109/impossibility-watermark) or MarkLLM. Without `score_fn`, they raise `NotImplementedError` (no silent fake verification).

`MockZScoreDetector` is for unit tests only.

---

## Quality gates

| Gate | Formula | Mode |
|---|---|---|
| Paper Q | \(Q(x,y') \ge Q(x,y)-\delta\) | `paper` (required) |
| Component floors | meaning ≥ min, fluency ≥ min | always |
| Fidelity | source-relative meaning (optional) | `heuristic` when `require_fidelity` |
| Transition | min token edit ratio | always (identical → `no_transition`) |
| Parse | structured JSON; **overall recomputed locally** | always fail-closed |

Contradictory model payloads like `{"meaning_score":0,"fluency_score":0,"overall":1}` yield **overall = 0**. Malformed output is a **reject**, not 0.5.

Untrusted text is framed in inert data delimiters; do not rely on this alone against prompt injection—use a separate `judge_model` when possible.

---

## Chunking

Non-overlapping **owned cores** + read-only neighbor context.  
Stitch = concatenate cores by stable id. **No proportional overlap trimming.**

Identity round-trip is exact for prose, Markdown, and code in tests.

---

## What still is not claimed

- Mixing / irreducibility of the span kernel (theorem hypothesis)
- Production parity with the paper’s 200–300-step GPU attack
- Built-in KGW/Unigram/EXP math (adapters only)
- “Stronger removal” from higher step counts without a detector benchmark

---

## Development

```bash
pytest -q
watermark-remove rewrite -i examples/sample_watermarked.txt \
  -o outputs/rewritten.txt --dry-run --quiet --no-stats
```

---

## Ethics

For research and understanding watermark limits. Do not use to violate law, academic integrity, or platform terms. Watermarks remain useful as mild friction / provenance signals.

---

## References

1. Zhang et al., arXiv:2311.04378 — https://arxiv.org/abs/2311.04378  
   Code: https://github.com/hlzhang109/impossibility-watermark  
2. Kirchenbauer et al., A Watermark for Large Language Models (2023).

## License

MIT — see [LICENSE](LICENSE).

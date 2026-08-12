# CLI command reference

## Local browser

```bash
watermark-remove doctor --model llama3.2
watermark-remove app --model llama3.2
```

The local base URL defaults to `http://127.0.0.1:11434/v1`. Only localhost,
127.0.0.1, and ::1 are accepted by `provider=local`.

## Inspect Unicode

```bash
watermark-remove inspect-unicode --input source.txt
watermark-remove inspect-unicode --input source.txt --json
watermark-remove inspect-unicode --input source.txt --output reviewed.txt --strip-suspicious
```

Use `--include-contextual` only when the user explicitly asks to remove joiners,
variation selectors, and bidi controls. Use `--normalize-spaces` explicitly for
unusual spaces. The CLI refuses in-place overwrite.

## Rewrite

```bash
watermark-remove rewrite --provider local --model llama3.2 \
  --input source.txt --output rewritten.txt
```

Paper mode:

```bash
watermark-remove rewrite --provider local --mode paper \
  --input source.txt --prompt-file prompt.txt --output rewritten.txt \
  --target-accepted 20 --max-proposals 200
```

Attach a configured detector with `--detector-config detector.json`. Install the
optional dependencies with `pip install ".[detectors]"`.

## Benchmark

Input is JSONL with string `id`, `text`, and `prompt` fields. The prompt is
required for the paper arm.

```bash
watermark-remove benchmark \
  --input cases.jsonl --detector-config detector.json \
  --output results.json --provider local --model llama3.2 \
  --strategies paper,paraphrase,backtranslation,structural \
  --seeds 0,1,2
```

Supply current remote model prices with `--input-price-per-million` and
`--output-price-per-million`. Do not invent prices; local Ollama has no API fee.

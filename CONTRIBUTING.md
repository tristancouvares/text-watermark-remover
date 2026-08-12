# Contributing

Contributions should preserve the project’s narrow position: a detector-aware,
quality-gated research toolkit for statistical text watermarks. Broad PDF/Office
metadata scrubbing belongs in a separate project because it has different
corruption and privacy risks.

## Set up

```bash
python -m venv .venv
source .venv/bin/activate
pip install ".[dev]"
pytest -q
```

For the optional reference-compatible detectors:

```bash
pip install ".[detectors,dev]"
```

For the legacy hosted web quick mode:

```bash
cd site
npm ci
npm run lint
npm run build
node --test tests/rendered-html.test.mjs
```

## Pull requests

- Add regression tests for changed behavior and run the relevant Python/web
  checks locally.
- Keep verification language exact: `verified_removed` requires a usable real
  detector that measured watermarked before and clear after.
- Never add silent network fallbacks, credential fallbacks, telemetry, or
  content logging.
- Use synthetic text and test keys in fixtures. Do not commit `.env`, benchmark
  corpora containing private prompts, model caches, or raw provider responses.
- Document behavior, compatibility assumptions, and source licenses.

Detector work must also follow [the detector backend guide](docs/DETECTOR_BACKENDS.md).

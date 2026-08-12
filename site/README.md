# Signal Shift web

The v0.3.0 responsive hosted-web experiment for `text-watermark-remover`.

**Deployment is intentionally disabled.** This code is retained for development
and regression tests, but the supported no-cost interface is now the loopback
Python app:

```bash
watermark-remove app
```

That path uses Ollama without a paid API key and never sends text to this web
project.

The former `.openai/hosting.json` project binding has been removed to prevent an
accidental redeploy and to keep the private hosting project identifier out of
the release.

## What it does

- accepts 40–5,000 characters
- performs one server-side xAI rewrite
- runs a second strict structured-output fidelity check
- recomputes the overall quality score on the server and fails closed
- labels every accepted result `Rewritten · unverified`
- stores only a salted rate-limit bucket and counter in D1; document text is not persisted

This quick mode is intentionally narrower than the Python CLI's research pipeline.

## Local development

```bash
npm install
npm run dev
```

The runtime needs a D1 `DB` binding plus `XAI_API_KEY` and `RATE_LIMIT_SALT`.
`XAI_MODEL` is optional and defaults to `grok-4.5`.

## Checks

```bash
npm run lint
npm test
```

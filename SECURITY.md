# Security policy

## Supported version

Security fixes are made on the latest release and the `main` branch. Older
alpha releases are not maintained.

## Report a vulnerability

Use [GitHub private vulnerability reporting](https://github.com/tristancouvares/text-watermark-remover/security/advisories/new).
Do not include private documents, API keys, watermark keys, prompts, or provider
response bodies in a public issue.

Include a minimal synthetic reproduction, affected version, expected impact,
and any suggested mitigation. You should receive an acknowledgment within seven
days. Please allow a reasonable remediation window before public disclosure.

## Security boundaries

- `provider=local` accepts only `localhost`, `127.0.0.1`, or `[::1]`. HTTP is
  allowed only there, no API key is read, and URLs containing user information
  are rejected.
- xAI is locked to `https://api.x.ai`; custom remote providers require HTTPS
  and their own non-reserved credential variable.
- The browser app binds to `127.0.0.1`, uses a random per-process request token,
  sets a restrictive content security policy, disables request logging, and
  applies request-size limits. Other local processes and browser extensions are
  outside this trust boundary.
- Provider and model output is untrusted. Structured quality results are parsed
  and recomputed locally, and exception chains are redacted by default.
- A detector key is a research credential. Do not commit production keys or
  proprietary tokenizer artifacts.

This project does not claim that rewritten text is safe, anonymous, or
watermark-free without a compatible before/after detector result.

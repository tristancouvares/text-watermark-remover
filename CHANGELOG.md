# Changelog

## 0.4.0 — local-first research release

- Added a keyless `local` provider for Ollama and loopback OpenAI-compatible
  servers. HTTP is restricted to exact loopback hosts; remote endpoints require
  HTTPS.
- Added `watermark-remove app`, `doctor`, and a double-click macOS launcher for
  the no-cost local browser workflow.
- Added read-only-by-default `inspect-unicode` with separate conservative and
  contextual normalization flags.
- Added reference-compatible keyed KGW, Unigram, and EXP detector mathematics
  behind optional research dependencies.
- Added a multi-case, multi-seed benchmark comparing paper mode, paraphrasing,
  two-step back-translation, and outline/regeneration. Reports include raw
  detector scores, quality, steps, latency, usage, optional cost, and confidence
  intervals.
- Added the `$research-text-watermarks` agent skill, CI across Python 3.10–3.12,
  clean wheel smoke tests, legacy web checks, production dependency audits,
  Dependabot, security/contribution policies, issue forms, and detector backend
  guidance.
- Removed the private hosted-site project manifest to prevent accidental paid
  redeployment. The hosted quick-mode source remains only for local regression
  testing; the supported UI is loopback-only.

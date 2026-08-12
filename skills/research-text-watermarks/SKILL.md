---
name: research-text-watermarks
description: Inspect, rewrite, verify, and benchmark statistical text watermarks with the text-watermark-remover CLI. Use for suspicious Unicode review, local Ollama rewriting, paper-style span-walk experiments, keyed KGW/Unigram/EXP before-after detection, or comparisons against paraphrase, back-translation, and structural baselines. Do not use it to claim removal without a compatible detector or to scrub broad document/file metadata.
---

# Research Text Watermarks

Use the repository CLI as a local-first research instrument. Keep the distinction
between a rewrite and a measured removal explicit in every result.

Confirm `watermark-remove --version` before acting. If it is unavailable and
this skill is still inside the project repository, install from the repository
root with `python -m pip install .`. If the skill was copied elsewhere, locate
or request the repository instead of guessing a package path.

## Choose the workflow

1. For invisible or unusual characters, run `inspect-unicode` first. Treat it as
   read-only unless the user explicitly requests a normalization flag.
2. For the simplest private rewrite, run `doctor`, then direct the user to
   `watermark-remove app`. Prefer `provider=local` for command-line work.
3. For paper-related experiments, require the original generation prompt and
   use `--mode paper`.
4. For verification, require the exact tokenizer, vocabulary, key, and scheme
   configuration used during generation. Use `--detector-config` and report the
   before/after score and status.
5. For comparative claims, run `benchmark` over multiple cases and seeds. Use
   the generated confidence intervals instead of a single anecdotal output.

Read [references/commands.md](references/commands.md) before constructing CLI
commands. Read [references/verification.md](references/verification.md) when a
detector or benchmark is involved.

## Safety and privacy rules

- Default to loopback Ollama when the user asks for private, free, offline, or
  local execution. Never route local-mode text to a remote endpoint.
- Never request or print an API key or production watermark key. Point the user
  to environment variables or a private detector config outside the repository.
- Preserve ZWJ/ZWNJ, variation selectors, and bidi controls during conservative
  Unicode normalization. Remove contextual formatting only on explicit request
  after warning that rendering or meaning may change.
- Do not describe `changed=True`, quality acceptance, or `unverified` as
  watermark removal. Use `verified_removed` only for a usable watermarked→clear
  detector pair.
- Do not expand this workflow into PDF, Office, image, or filesystem metadata
  cleaning. Flag that as a separate tool and corruption-risk domain.
- Avoid putting sensitive source text or prompts directly in shell arguments.
  Use files or stdin.

## Report results

State the provider locality, mode, detector scheme (or absence), score before
and after when available, verification status, quality result, accepted steps,
and the benchmark seed/case count. State remaining uncertainty plainly.

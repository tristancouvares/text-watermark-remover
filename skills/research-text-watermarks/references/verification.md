# Verification and detector requirements

The built-in KGW, Unigram, and EXP detectors reproduce the keyed scoring math
used by the cited reference implementation. They are not universal classifiers.

A usable detector configuration must match generation:

- tokenizer and vocabulary size;
- secret/synthetic hash key;
- scheme and RNG/seeding procedure;
- green-list fraction where applicable;
- prefix length where applicable;
- decision threshold.

Interpret pairs exactly:

| Before | After | Status |
|---|---|---|
| watermarked | clear | `verified_removed` |
| watermarked | watermarked | `verified_failed` |
| clear | clear | `not_watermarked_initial` |
| clear | watermarked | `detector_positive_after_clear` |
| missing, unusable, or non-finite | any | `unverified` |

Never compare scores across schemes as if they shared a scale. Report the
scheme, threshold, raw score, tokenizer/config provenance, case count, and seed
count. A benchmark removal success is only a detector decision; quality and
task correctness remain separate metrics.

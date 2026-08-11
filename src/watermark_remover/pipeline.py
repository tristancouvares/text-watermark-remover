"""Rewrite / research-attack pipeline.

Two explicit modes (see :class:`~watermark_remover.config.PipelineMode`):

* **heuristic** — multi-pass rewriter over cores with a **global** proposal budget
  sampled round-robin / token-weighted across chunks.
* **paper** — global-state random walk: pick a chunk (token-weighted), span-infill
  that core, stitch complete document, score Q(prompt, full candidate), detect
  on full candidate. Accept updates only that core in global state.

Neither mode claims watermark removal without a detector result that shows
before was watermarked and after is clear.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from .chunking import Chunk, chunk_text, stitch_cores
from .client import LLMClient
from .config import PipelineMode, RemoverConfig
from .detectors.base import (
    DetectionResult,
    Detector,
    VerificationStatus,
    verification_from_pair,
)
from .oracles.perturbation import NoEligibleSpanError, PerturbationOracle, Proposal
from .oracles.quality import QualityOracle, QualityScore, length_ratio_ok
from .textutil import (
    changed_token_coverage,
    is_document_transition,
    is_span_transition,
    restore_outer_whitespace,
)


@dataclass
class StepLog:
    proposal_index: int
    strategy: str
    kind: str
    accepted: bool
    reason: str
    quality: QualityScore | None
    preview: str
    chunk_id: str = ""


@dataclass
class RemovalResult:
    original: str
    rewritten: str
    """Output text. Named rewritten — not 'cleaned' — until verified."""

    proposal_count: int
    accepted_transitions: int
    chunk_count: int
    mode: str
    model: str
    dry_run: bool
    verification_status: VerificationStatus = VerificationStatus.UNVERIFIED
    before_detection: DetectionResult | None = None
    after_detection: DetectionResult | None = None
    baseline_quality: QualityScore | None = None
    final_quality: QualityScore | None = None
    logs: list[StepLog] = field(default_factory=list)
    stopped_reason: str = ""

    @property
    def cleaned(self) -> str:
        return self.rewritten

    @property
    def steps_run(self) -> int:
        return self.proposal_count

    @property
    def steps_accepted(self) -> int:
        return self.accepted_transitions

    @property
    def changed(self) -> bool:
        return self.original != self.rewritten

    def summary(self) -> str:
        q = (
            f"{self.final_quality.overall:.2f}"
            if self.final_quality is not None
            else "n/a"
        )
        return (
            f"mode={self.mode} proposals={self.proposal_count} "
            f"accepted={self.accepted_transitions} chunks={self.chunk_count} "
            f"quality={q} changed={self.changed} "
            f"verification={self.verification_status.value} "
            f"stop={self.stopped_reason or 'budget'}"
        )


ProgressCallback = Callable[[str], None]


class WatermarkRemover:
    """Sit-on-top rewriter / research attack runner."""

    def __init__(
        self,
        config: RemoverConfig | None = None,
        *,
        api_key: str | None = None,
        client: LLMClient | None = None,
        detector: Detector | None = None,
    ) -> None:
        self.config = config or RemoverConfig()
        self.client = client or LLMClient(self.config, api_key=api_key)
        self.quality = QualityOracle(self.client, self.config)
        self.rng = random.Random(self.config.seed)
        self.perturbation = PerturbationOracle(self.client, self.config, rng=self.rng)
        self.detector = detector

    def remove(
        self,
        text: str,
        *,
        prompt: str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> RemovalResult:
        text = text if text is not None else ""
        prompt = prompt if prompt is not None else self.config.context_prompt

        if self.config.mode == PipelineMode.PAPER:
            if not prompt or not str(prompt).strip():
                raise ValueError(
                    "paper mode requires the original generation prompt "
                    "(pass prompt=... or config.context_prompt). "
                    "Paper Q is prompt-relative: Q(x, y)."
                )

        if not text.strip():
            return RemovalResult(
                original=text,
                rewritten=text,
                proposal_count=0,
                accepted_transitions=0,
                chunk_count=0,
                mode=self.config.mode.value,
                model=self.config.model,
                dry_run=self.config.dry_run,
                verification_status=VerificationStatus.UNVERIFIED,
                stopped_reason="empty_input",
            )

        def log(msg: str) -> None:
            if on_progress:
                on_progress(msg)

        before_det = self._detect(text, prompt=prompt)
        if before_det:
            log(f"before: {before_det.summary()}")

        # If already clear and stop_on_detector_clear, do not rewrite
        if (
            self.detector is not None
            and self.config.stop_on_detector_clear
            and before_det is not None
            and before_det.is_usable
            and not before_det.is_watermarked
        ):
            log("initial text already clear — skipping rewrite")
            return RemovalResult(
                original=text,
                rewritten=text,
                proposal_count=0,
                accepted_transitions=0,
                chunk_count=1,
                mode=self.config.mode.value,
                model=self.config.model,
                dry_run=self.config.dry_run,
                verification_status=VerificationStatus.NOT_WATERMARKED_INITIAL,
                before_detection=before_det,
                after_detection=before_det,
                stopped_reason="already_clear",
            )

        baseline_q: QualityScore | None = None
        if prompt:
            baseline_q = self.quality.score_prompt_quality(prompt=prompt, response=text)
            log(
                f"baseline Q(prompt, original) overall={baseline_q.overall:.3f} "
                f"parse_ok={baseline_q.parse_ok}"
            )
            if self.config.mode == PipelineMode.PAPER and not baseline_q.parse_ok:
                raise RuntimeError("failed to score baseline quality")

        chunks = chunk_text(
            text,
            chunk_size=self.config.chunk_size,
            context_chars=self.config.context_chars,
        )
        log(
            f"mode={self.config.mode.value} chunks={len(chunks)} "
            f"target_accepted={self.config.target_accepted_steps} "
            f"max_proposals={self.config.max_proposals}"
        )

        # Both modes use a global-state walk over chunk cores
        cores: dict[str, str] = {c.id: c.core for c in chunks}
        final, stats = self._global_walk(
            chunks=chunks,
            cores=cores,
            original=text,
            prompt=prompt,
            baseline_q=baseline_q,
            on_progress=on_progress,
        )
        all_logs = stats["logs"]
        proposal_count = stats["proposal_count"]
        accepted = stats["accepted_transitions"]
        stopped = stats["stopped_reason"]

        after_det = self._detect(final, prompt=prompt)
        if after_det:
            log(f"after: {after_det.summary()}")

        vstatus = verification_from_pair(before_det, after_det)
        if self.detector is None:
            vstatus = VerificationStatus.UNVERIFIED

        final_q: QualityScore | None = None
        if prompt and len(text) <= self.config.chunk_size * 1.5:
            final_q = self.quality.score_prompt_quality(prompt=prompt, response=final)
        elif len(text) <= self.config.chunk_size * 1.5:
            final_q = self.quality.score_fidelity(source=text, candidate=final)

        return RemovalResult(
            original=text,
            rewritten=final,
            proposal_count=proposal_count,
            accepted_transitions=accepted,
            chunk_count=len(chunks),
            mode=self.config.mode.value,
            model=self.config.model,
            dry_run=self.config.dry_run,
            verification_status=vstatus,
            before_detection=before_det,
            after_detection=after_det,
            baseline_quality=baseline_q,
            final_quality=final_q,
            logs=all_logs,
            stopped_reason=stopped,
        )

    def _detect(self, text: str, *, prompt: str | None) -> DetectionResult | None:
        if self.detector is None:
            return None
        return self.detector.detect(text, prompt=prompt)

    def _pick_chunk(self, chunks: list[Chunk], cores: dict[str, str]) -> Chunk | None:
        """Token-weighted random chunk selection for the global walk.

        In paper mode, only chunks with at least one eligible within-line span
        site are considered (no whole-document fallback on short/structural cores).
        """
        if self.config.mode == PipelineMode.PAPER:
            eligible: list[Chunk] = []
            weights: list[int] = []
            for c in chunks:
                n = self.perturbation.span_site_count(cores[c.id])
                if n > 0:
                    eligible.append(c)
                    weights.append(max(1, c.token_count))
            if not eligible:
                return None
            return self.rng.choices(eligible, weights=weights, k=1)[0]
        weights = [c.token_count for c in chunks]
        return self.rng.choices(chunks, weights=weights, k=1)[0]

    def _global_walk(
        self,
        *,
        chunks: list[Chunk],
        cores: dict[str, str],
        original: str,
        prompt: str | None,
        baseline_q: QualityScore | None,
        on_progress: ProgressCallback | None,
    ) -> tuple[str, dict]:
        proposal_count = 0
        accepted = 0
        logs: list[StepLog] = []
        stopped = "budget"
        # Map chunk id → Chunk for context
        by_id = {c.id: c for c in chunks}

        while (
            proposal_count < self.config.max_proposals
            and accepted < self.config.target_accepted_steps
        ):
            # Build current full document
            current_full = stitch_cores(chunks, cores, restore_whitespace=True)

            # Detector early stop on full document
            if (
                self.detector is not None
                and self.config.stop_on_detector_clear
                and proposal_count > 0
            ):
                det = self._detect(current_full, prompt=prompt)
                if det is not None and det.is_usable and not det.is_watermarked:
                    stopped = "detector_clear"
                    if on_progress:
                        on_progress(f"  stop: detector clear ({det.summary()})")
                    break

            if self.config.min_changed_token_coverage is not None:
                cov = changed_token_coverage(original, current_full)
                if cov >= self.config.min_changed_token_coverage:
                    stopped = "token_coverage"
                    if on_progress:
                        on_progress(f"  stop: token coverage {cov:.2f}")
                    break

            chunk = self._pick_chunk(chunks, cores)
            if chunk is None:
                # No paper-mode eligible span sites anywhere in the document
                proposal_count += 1
                logs.append(
                    StepLog(
                        proposal_index=proposal_count,
                        strategy="span_infill",
                        kind="span",
                        accepted=False,
                        reason="no_eligible_span",
                        quality=None,
                        preview="",
                        chunk_id="",
                    )
                )
                if on_progress:
                    on_progress(
                        f"  [#{proposal_count}] no eligible within-line span sites"
                    )
                # If we never find sites, stop early rather than spinning
                if all(
                    log.reason == "no_eligible_span" for log in logs[-3:]
                ) and len(logs) >= 3:
                    stopped = "no_eligible_span"
                    break
                continue

            core_text = cores[chunk.id]
            try:
                proposal = self.perturbation.propose(
                    core_text,
                    prompt=prompt,
                    context_before=chunk.context_before,
                    context_after=chunk.context_after,
                    chunk_id=chunk.id,
                )
            except NoEligibleSpanError:
                proposal_count += 1
                logs.append(
                    StepLog(
                        proposal_index=proposal_count,
                        strategy="span_infill",
                        kind="span",
                        accepted=False,
                        reason="no_eligible_span",
                        quality=None,
                        preview="",
                        chunk_id=chunk.id,
                    )
                )
                continue
            proposal_count += 1

            # Transition gate (mode-specific)
            ok_transition, t_reason = self._transition_ok(proposal, core_text)
            if not ok_transition:
                logs.append(
                    StepLog(
                        proposal_index=proposal_count,
                        strategy=proposal.strategy,
                        kind=proposal.kind,
                        accepted=False,
                        reason=t_reason,
                        quality=None,
                        preview=self._content_preview(proposal.text),
                        chunk_id=chunk.id,
                    )
                )
                if on_progress:
                    on_progress(
                        f"  [{chunk.id} #{proposal_count}] {proposal.strategy} → {t_reason}"
                    )
                continue

            # Candidate core with outer whitespace restored
            new_core = restore_outer_whitespace(core_text, proposal.text)
            if proposal.kind == "span":
                # Span proposals already preserve full core layout via char splice
                new_core = proposal.text

            trial_cores = dict(cores)
            trial_cores[chunk.id] = new_core
            try:
                candidate_full = stitch_cores(chunks, trial_cores, restore_whitespace=True)
            except Exception as exc:  # noqa: BLE001
                logs.append(
                    StepLog(
                        proposal_index=proposal_count,
                        strategy=proposal.strategy,
                        kind=proposal.kind,
                        accepted=False,
                        reason=f"stitch_fail:{type(exc).__name__}",
                        quality=None,
                        preview=self._content_preview(new_core),
                        chunk_id=chunk.id,
                    )
                )
                continue

            if proposal.kind == "document" and not length_ratio_ok(core_text, new_core):
                logs.append(
                    StepLog(
                        proposal_index=proposal_count,
                        strategy=proposal.strategy,
                        kind=proposal.kind,
                        accepted=False,
                        reason="length_ratio",
                        quality=None,
                        preview=self._content_preview(new_core),
                        chunk_id=chunk.id,
                    )
                )
                continue

            # Quality on COMPLETE document vs baseline (paper) / fidelity (heuristic)
            if self.config.mode == PipelineMode.PAPER:
                assert prompt is not None and baseline_q is not None
                ok, score, reason = self.quality.accept_paper(
                    prompt=prompt, candidate=candidate_full, baseline=baseline_q
                )
            else:
                ok, score, reason = self.quality.accept_heuristic(
                    source=original if len(original) < 8000 else current_full,
                    candidate=candidate_full,
                    prompt=prompt,
                    baseline_prompt_q=baseline_q,
                )

            logs.append(
                StepLog(
                    proposal_index=proposal_count,
                    strategy=proposal.strategy,
                    kind=proposal.kind,
                    accepted=ok,
                    reason=reason,
                    quality=score,
                    preview=self._content_preview(new_core),
                    chunk_id=chunk.id,
                )
            )
            if on_progress:
                status = "ACCEPT" if ok else f"reject({reason})"
                qv = f"{score.overall:.2f}" if score else "n/a"
                on_progress(
                    f"  [{chunk.id} #{proposal_count}] {proposal.strategy} → {status} q={qv}"
                )
            if ok:
                cores[chunk.id] = new_core
                accepted += 1

        final = stitch_cores(chunks, cores, restore_whitespace=True)
        return final, {
            "proposal_count": proposal_count,
            "accepted_transitions": accepted,
            "logs": logs,
            "stopped_reason": stopped,
        }

    def _content_preview(self, text: str) -> str:
        """Return diagnostic content only after an explicit privacy opt-in."""
        if not self.config.capture_content_previews:
            return ""
        return text[:100].replace("\n", " ").replace("\r", " ")

    def _transition_ok(self, proposal: Proposal, current_core: str) -> tuple[bool, str]:
        if proposal.kind == "span":
            if proposal.original_span is None or proposal.replacement is None:
                return False, "no_transition"
            if not is_span_transition(proposal.original_span, proposal.replacement):
                return False, "no_transition"
            return True, "ok"
        # document
        if not is_document_transition(
            current_core,
            proposal.text,
            min_ratio=self.config.min_document_edit_ratio,
        ):
            return False, "no_transition"
        return True, "ok"

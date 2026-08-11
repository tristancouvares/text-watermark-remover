"""CLI — honest about rewrite vs verified removal."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .client import ProviderKeyError, ProviderRequestError, load_dotenv_if_present
from .config import Intensity, PipelineMode, RemoverConfig
from .detectors import MockZScoreDetector, VerificationStatus
from .pipeline import WatermarkRemover

app = typer.Typer(
    name="watermark-remove",
    help=(
        "Rewrite text with an optional research attack inspired by "
        "Zhang et al. arXiv:2311.04378.\n\n"
        "Without a detector, this tool ONLY rewrites text — it does not "
        "verify that any watermark was removed. verification_status will be "
        "'unverified'. verified_removed requires before=watermarked AND after=clear.\n\n"
        "PRIVACY: live mode sends document and prompt content to api.x.ai. "
        "Use --dry-run for local mocks with no API calls."
    ),
    add_completion=False,
    no_args_is_help=True,
)
console = Console(stderr=True)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"text-watermark-remover {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """Rewrite / research pipeline (verification requires a detector)."""
    load_dotenv_if_present()


@app.command("rewrite")
@app.command("remove", hidden=True)
def rewrite_cmd(
    input_path: Optional[Path] = typer.Option(
        None, "--input", "-i", exists=True, dir_okay=False, readable=True,
        help="Input text file. Omit to read stdin.",
    ),
    output_path: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Write rewritten text here. Default: stdout.",
    ),
    text: Optional[str] = typer.Option(
        None,
        "--text",
        "-t",
        help=(
            "Inline text (alternative to --input / stdin). May be visible in "
            "shell history and process listings; prefer stdin or --input for sensitive text."
        ),
    ),
    mode: PipelineMode = typer.Option(
        PipelineMode.HEURISTIC,
        "--mode",
        help="heuristic (default rewriter) | paper (span walk + prompt Q).",
        case_sensitive=False,
    ),
    intensity: Intensity = typer.Option(
        Intensity.MEDIUM,
        "--intensity",
        "-I",
        help="Heuristic rewrite aggression (ignored by paper span kernel).",
        case_sensitive=False,
    ),
    target_accepted: int = typer.Option(
        8,
        "--target-accepted",
        "-n",
        min=1,
        max=500,
        help="Stop after this many accepted transitions.",
    ),
    max_proposals: int = typer.Option(
        64,
        "--max-proposals",
        min=1,
        max=5000,
        help="Hard cap on proposal attempts.",
    ),
    allowed_degradation: float = typer.Option(
        0.0,
        "--allowed-degradation",
        min=0.0,
        max=1.0,
        help="Paper gate: accept if Q(x,y') >= baseline - this value.",
    ),
    model: str = typer.Option("grok-4.5", "--model", "-m", help="xAI model id."),
    prompt: Optional[str] = typer.Option(
        None,
        "--prompt",
        "-p",
        help=(
            "Original generation prompt x. Required for --mode paper. May be visible "
            "in shell history and process listings; prefer --prompt-file when sensitive."
        ),
    ),
    prompt_file: Optional[Path] = typer.Option(
        None, "--prompt-file", exists=True, dir_okay=False, readable=True,
        help="Read prompt x from a file; preferred for sensitive prompts.",
    ),
    chunk_size: int = typer.Option(1800, "--chunk-size", min=20),
    use_mock_detector: bool = typer.Option(
        False,
        "--mock-detector",
        help="Attach the toy MockZScoreDetector (for plumbing demos only — not a real scheme).",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Overwrite an existing --output file.",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Local mocks; no API calls."),
    quiet: bool = typer.Option(False, "--quiet"),
    show_stats: bool = typer.Option(True, "--stats/--no-stats"),
    debug_sensitive_errors: bool = typer.Option(
        False,
        "--debug-sensitive-errors",
        help=(
            "Print full chained exceptions. WARNING: provider responses or document "
            "content may be exposed to the terminal or logs."
        ),
    ),
) -> None:
    """Rewrite text. Verification status is unverified unless a detector is attached."""
    source = _read_input(input_path=input_path, text=text)
    if not source.strip():
        console.print("[red]Empty input.[/red]")
        raise typer.Exit(code=1)

    if prompt is not None and prompt_file is not None:
        console.print("[red]Pass only one of --prompt or --prompt-file.[/red]")
        raise typer.Exit(code=1)
    if prompt_file is not None:
        prompt = prompt_file.read_text(encoding="utf-8")

    require_fidelity = mode == PipelineMode.HEURISTIC

    try:
        config = RemoverConfig(
            mode=mode,
            model=model,
            intensity=intensity,
            target_accepted_steps=target_accepted,
            max_proposals=max_proposals,
            allowed_degradation=allowed_degradation,
            chunk_size=chunk_size,
            dry_run=dry_run,
            context_prompt=prompt,
            require_fidelity=require_fidelity,
            retain_sensitive_error_details=debug_sensitive_errors,
        )
    except ValueError as exc:
        console.print(f"[red]Config error: {exc}[/red]")
        raise typer.Exit(code=2) from exc

    detector = MockZScoreDetector() if use_mock_detector else None

    try:
        remover = WatermarkRemover(config, detector=detector)
    except Exception as exc:
        _print_failure(
            exc,
            prefix="Initialization failed",
            debug_sensitive_errors=debug_sensitive_errors,
        )
        raise typer.Exit(code=2) from exc

    def on_progress(msg: str) -> None:
        if not quiet:
            console.print(f"[dim]{msg}[/dim]")

    if not quiet:
        console.print(
            Panel.fit(
                f"[bold]text-watermark-remover[/bold] v{__version__}\n"
                f"mode={mode.value} model={model}\n"
                f"target_accepted={target_accepted} max_proposals={max_proposals}\n"
                f"detector={'mock_zscore' if detector else 'none (unverified)'}\n"
                f"dry_run={dry_run}",
                title="Pipeline",
                border_style="cyan",
            )
        )
        if detector is None:
            console.print(
                "[yellow]No detector attached — output is rewritten text only; "
                "verification_status=unverified.[/yellow]"
            )
        if not dry_run:
            console.print(
                "[yellow]Privacy: live mode sends document text, prompts, context, and "
                "candidates to api.x.ai, potentially multiple times.[/yellow]"
            )

    try:
        result = remover.remove(source, prompt=prompt, on_progress=on_progress)
    except Exception as exc:
        _print_failure(
            exc,
            prefix="Processing failed",
            debug_sensitive_errors=debug_sensitive_errors,
        )
        raise typer.Exit(code=3) from exc

    if output_path:
        if input_path is not None and output_path.resolve() == input_path.resolve():
            console.print("[red]Refusing to overwrite input file in place.[/red]")
            raise typer.Exit(code=4)
        if output_path.exists() and not force:
            console.print(
                f"[red]Output exists: {output_path}. Pass --force to overwrite.[/red]"
            )
            raise typer.Exit(code=4)
        _atomic_write(output_path, result.rewritten)
        if not quiet:
            console.print(f"[green]Wrote[/green] {output_path}")
    else:
        sys.stdout.write(result.rewritten)
        if not result.rewritten.endswith("\n"):
            sys.stdout.write("\n")

    if show_stats and not quiet:
        _print_stats(result)

    if result.verification_status == VerificationStatus.VERIFIED_FAILED:
        raise typer.Exit(code=5)
    if result.verification_status == VerificationStatus.DETECTOR_POSITIVE_AFTER_CLEAR:
        # Rewriting produced a detector-positive result from an initially clear input
        raise typer.Exit(code=6)


@app.command("info")
def info_cmd() -> None:
    """Honest theory / product notes."""
    console.print(
        Panel(
            "[bold]What this tool is[/bold]\n"
            "A quality-gated LLM rewriter with an optional research mode inspired by\n"
            "Zhang et al., Watermarks in the Sand (arXiv:2311.04378).\n\n"
            "[bold]What it is not (without a detector)[/bold]\n"
            "• Not a verified watermark remover\n"
            "• Not a proof that the paper's mixing assumptions hold\n"
            "• changed=True only means the string differs\n\n"
            "[bold]Verification[/bold]\n"
            "verified_removed only when before was watermarked AND after is clear.\n"
            "not_watermarked_initial when the input was already clear.\n\n"
            "[bold]Modes[/bold]\n"
            "• heuristic — whole-core rewrites, global budget, optional fidelity gate\n"
            "• paper — fixed local span infills (char-offset splice); requires prompt x;\n"
            "  global-state walk; accept when Q(x,y') >= Q(x,y) - degradation\n\n"
            "[bold]Privacy[/bold]\n"
            "Live mode sends document and prompt content to api.x.ai.\n"
            "--dry-run uses local mocks and makes no API calls.",
            title=f"text-watermark-remover {__version__}",
            border_style="blue",
        )
    )


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _read_input(*, input_path: Path | None, text: str | None) -> str:
    if text is not None and input_path is not None:
        console.print("[red]Pass only one of --text or --input.[/red]")
        raise typer.Exit(code=1)
    if text is not None:
        return text
    if input_path is not None:
        return input_path.read_text(encoding="utf-8")
    if not sys.stdin.isatty():
        return sys.stdin.read()
    console.print("[yellow]No input. Pass --text, --input, or pipe stdin.[/yellow]")
    raise typer.Exit(code=1)


def _print_failure(
    exc: Exception,
    *,
    prefix: str,
    debug_sensitive_errors: bool,
) -> None:
    """Print safe errors by default; full chained errors require an explicit opt-in."""
    if debug_sensitive_errors:
        console.print(
            "[yellow]Sensitive debug output enabled; exception details may contain "
            "provider or document content.[/yellow]"
        )
        console.print_exception(show_locals=False)
        return

    if isinstance(exc, (ProviderKeyError, ProviderRequestError, ValueError)):
        detail = str(exc)
    else:
        detail = type(exc).__name__
    console.print(
        f"[red]{prefix}: {detail}. Full details suppressed; "
        "use --debug-sensitive-errors only in a private terminal.[/red]"
    )


def _print_stats(result) -> None:
    table = Table(title="Run stats", show_header=True, header_style="bold")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Mode", result.mode)
    table.add_row("Model", result.model)
    table.add_row("Proposals", str(result.proposal_count))
    table.add_row("Accepted transitions", str(result.accepted_transitions))
    table.add_row("Chunks", str(result.chunk_count))
    table.add_row("Changed", str(result.changed))
    table.add_row("Verification", result.verification_status.value)
    table.add_row("Stop reason", result.stopped_reason or "—")
    if result.before_detection:
        table.add_row("Before detector", result.before_detection.summary())
    if result.after_detection:
        table.add_row("After detector", result.after_detection.summary())
    if result.baseline_quality:
        table.add_row(
            "Baseline Q",
            f"{result.baseline_quality.overall:.3f} (parse_ok={result.baseline_quality.parse_ok})",
        )
    if result.final_quality:
        table.add_row(
            "Final Q",
            f"{result.final_quality.overall:.3f} "
            f"(m={result.final_quality.meaning_score:.2f} "
            f"f={result.final_quality.fluency_score:.2f})",
        )
    table.add_row("Original chars", str(len(result.original)))
    table.add_row("Rewritten chars", str(len(result.rewritten)))
    table.add_row("Dry run", str(result.dry_run))
    console.print(table)

    if result.verification_status == VerificationStatus.UNVERIFIED:
        console.print(
            "[yellow]verification=unverified — do not report this run as watermark removal.[/yellow]"
        )
    elif result.verification_status == VerificationStatus.VERIFIED_REMOVED:
        console.print("[green]verification=verified_removed (was watermarked → clear).[/green]")
    elif result.verification_status == VerificationStatus.VERIFIED_FAILED:
        console.print("[red]verification=verified_failed (still watermarked).[/red]")
    elif result.verification_status == VerificationStatus.NOT_WATERMARKED_INITIAL:
        console.print(
            "[cyan]verification=not_watermarked_initial (input already clear).[/cyan]"
        )
    elif result.verification_status == VerificationStatus.DETECTOR_POSITIVE_AFTER_CLEAR:
        console.print(
            "[red]verification=detector_positive_after_clear "
            "(input was clear; output is detector-positive).[/red]"
        )


def run() -> None:
    app()


if __name__ == "__main__":
    app()

"""CLI smoke tests via Typer's CliRunner."""

from pathlib import Path

from typer.testing import CliRunner

from watermark_remover.cli import app

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "text-watermark-remover" in result.stdout


def test_info():
    result = runner.invoke(app, ["info"])
    assert result.exit_code == 0
    combined = (result.stdout + result.stderr).lower()
    assert "unverified" in combined or "detector" in combined


def test_rewrite_dry_run(tmp_path: Path):
    sample = Path(__file__).resolve().parents[1] / "examples" / "sample_watermarked.txt"
    out = tmp_path / "out.txt"
    result = runner.invoke(
        app,
        [
            "rewrite",
            "-i",
            str(sample),
            "-o",
            str(out),
            "--dry-run",
            "--target-accepted",
            "1",
            "--max-proposals",
            "4",
            "--no-stats",
            "--quiet",
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert out.exists()
    assert len(out.read_text()) > 0


def test_conflicting_text_and_input(tmp_path: Path):
    f = tmp_path / "t.txt"
    f.write_text("hello", encoding="utf-8")
    result = runner.invoke(app, ["rewrite", "-i", str(f), "-t", "other", "--dry-run"])
    assert result.exit_code != 0


def test_empty_input_file(tmp_path: Path):
    f = tmp_path / "empty.txt"
    f.write_text("   ", encoding="utf-8")
    result = runner.invoke(app, ["rewrite", "-i", str(f), "--dry-run", "--quiet"])
    assert result.exit_code == 1


def test_refuse_existing_output_without_force(tmp_path: Path):
    sample = Path(__file__).resolve().parents[1] / "examples" / "sample_watermarked.txt"
    out = tmp_path / "out.txt"
    out.write_text("existing", encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "rewrite",
            "-i",
            str(sample),
            "-o",
            str(out),
            "--dry-run",
            "--quiet",
            "--no-stats",
            "--target-accepted",
            "1",
            "--max-proposals",
            "2",
        ],
    )
    assert result.exit_code == 4
    assert out.read_text() == "existing"


def test_force_overwrites_output(tmp_path: Path):
    sample = Path(__file__).resolve().parents[1] / "examples" / "sample_watermarked.txt"
    out = tmp_path / "out.txt"
    out.write_text("existing", encoding="utf-8")
    result = runner.invoke(
        app,
        [
            "rewrite",
            "-i",
            str(sample),
            "-o",
            str(out),
            "--dry-run",
            "--force",
            "--quiet",
            "--no-stats",
            "--target-accepted",
            "1",
            "--max-proposals",
            "2",
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert out.read_text() != "existing"


def test_prompt_and_prompt_file_conflict(tmp_path: Path):
    pf = tmp_path / "p.txt"
    pf.write_text("prompt", encoding="utf-8")
    result = runner.invoke(
        app,
        ["rewrite", "-t", "hello world tokens enough", "-p", "x", "--prompt-file", str(pf), "--dry-run"],
    )
    assert result.exit_code != 0


def test_processing_error_is_redacted_by_default(monkeypatch):
    secret = "TOP SECRET document content"

    def fail(*args, **kwargs):
        raise RuntimeError(secret)

    monkeypatch.setattr("watermark_remover.cli.WatermarkRemover.remove", fail)
    result = runner.invoke(
        app,
        ["rewrite", "-t", "safe test input", "--dry-run", "--quiet"],
    )
    combined = result.stdout + result.stderr
    assert result.exit_code == 3
    assert secret not in combined
    assert "RuntimeError" in combined


def test_sensitive_debug_errors_are_explicit(monkeypatch):
    secret = "TOP SECRET document content"

    def fail(*args, **kwargs):
        raise RuntimeError(secret)

    monkeypatch.setattr("watermark_remover.cli.WatermarkRemover.remove", fail)
    result = runner.invoke(
        app,
        [
            "rewrite",
            "-t",
            "safe test input",
            "--dry-run",
            "--quiet",
            "--debug-sensitive-errors",
        ],
    )
    combined = result.stdout + result.stderr
    assert result.exit_code == 3
    assert "Sensitive debug output enabled" in combined
    assert secret in combined

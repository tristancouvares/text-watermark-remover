from pathlib import Path

from typer.testing import CliRunner

from watermark_remover.cli import app
from watermark_remover.unicode_inspect import inspect_unicode, sanitize_unicode


def test_inspection_is_read_only_and_classifies_contextual_characters():
    text = "A\u200bB 👩\u200d💻 ❤️ \u202eC"
    before = text.encode("utf-8")
    findings = inspect_unicode(text)
    assert text.encode("utf-8") == before
    categories = {item.category for item in findings}
    assert "invisible-carrier" in categories
    assert "joiner" in categories
    assert "variation-selector" in categories
    assert "bidirectional-control" in categories


def test_conservative_strip_preserves_zwj_variation_and_bidi():
    text = "A\u200bB 👩\u200d💻 ❤️ \u202eC"
    cleaned = sanitize_unicode(text, strip_suspicious=True)
    assert "\u200b" not in cleaned
    assert "\u200d" in cleaned
    assert "\ufe0f" in cleaned
    assert "\u202e" in cleaned


def test_contextual_removal_requires_separate_flag():
    text = "👩\u200d💻 ❤️ \u202eC"
    cleaned = sanitize_unicode(text, include_contextual=True)
    assert "\u200d" not in cleaned
    assert "\ufe0f" not in cleaned
    assert "\u202e" not in cleaned


def test_cli_inspection_does_not_write(tmp_path: Path):
    source = tmp_path / "source.txt"
    source.write_text("A\u200bB 👩\u200d💻", encoding="utf-8")
    result = CliRunner().invoke(app, ["inspect-unicode", "-i", str(source)])
    assert result.exit_code == 0
    assert source.read_text(encoding="utf-8") == "A\u200bB 👩\u200d💻"
    assert "U+200B" in result.stdout + result.stderr


def test_cli_conservative_normalization_writes_new_file(tmp_path: Path):
    source = tmp_path / "source.txt"
    output = tmp_path / "reviewed.txt"
    source.write_text("A\u200bB 👩\u200d💻", encoding="utf-8")
    result = CliRunner().invoke(
        app,
        [
            "inspect-unicode",
            "-i",
            str(source),
            "-o",
            str(output),
            "--strip-suspicious",
        ],
    )
    assert result.exit_code == 0, result.stdout + result.stderr
    assert output.read_text(encoding="utf-8") == "AB 👩\u200d💻"
    assert source.read_text(encoding="utf-8") == "A\u200bB 👩\u200d💻"

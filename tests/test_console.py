import ast
import io
import os
from pathlib import Path
import subprocess
import sys

import pytest
from rich.console import Console

from btc_cli.console import ensure_utf8_stdio, format_pipe_string

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_format_pipe_string():
    assert format_pipe_string("MACRO: BULLISH | MICRO: BEARISH | STATUS: CONFLICT") == "  • MACRO: BULLISH\n  • MICRO: BEARISH\n  • STATUS: CONFLICT"
    assert format_pipe_string("THREAT: SUPPORT | DISTANCE: 10% | ACTION: TESTING") == "  • THREAT: SUPPORT\n  • DISTANCE: 10%\n  • ACTION: TESTING"
    assert format_pipe_string("") == ""
    assert format_pipe_string(" SINGLE_VALUE ") == "  • SINGLE_VALUE"
    assert format_pipe_string("VAL 1 | VAL 2 | ") == "  • VAL 1\n  • VAL 2"


def test_ensure_utf8_stdio_reconfigures_cp1252_stream_for_rich_emojis():
    raw = io.BytesIO()
    buf = io.TextIOWrapper(raw, encoding="cp1252")
    c = Console(file=buf, color_system=None, force_terminal=False)

    ensure_utf8_stdio((buf,))

    assert buf.encoding.lower() == "utf-8"
    assert buf.errors == "replace"

    c.print("⚠️ ❌ ⛔ • —")
    buf.flush()
    decoded = raw.getvalue().decode("utf-8")
    assert "⚠️" in decoded
    assert "❌" in decoded
    assert "⛔" in decoded


def test_ensure_utf8_stdio_ignores_non_reconfigurable_and_erroring_streams():
    class BrokenStream:
        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        def reconfigure(self, **kwargs) -> None:
            raise self._exc

    ensure_utf8_stdio((None, io.StringIO(), BrokenStream(OSError("closed")), BrokenStream(ValueError("bad"))))


def test_ensure_utf8_stdio_subprocess_under_cp1252_pipe():
    env = dict(os.environ)
    env["PYTHONUTF8"] = "0"
    env["PYTHONIOENCODING"] = "cp1252"
    code = (
        "import typer; "
        "from btc_cli.console import console, ensure_utf8_stdio; "
        "ensure_utf8_stdio(); "
        "console.print('[yellow]⚠️ unavailable[/yellow]'); "
        "typer.secho('❌ Error', fg=typer.colors.RED)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    stdout = proc.stdout.decode("utf-8")
    assert "unavailable" in stdout
    assert "Error" in stdout


def test_app_calls_ensure_utf8_stdio_and_windows_wrappers_set_utf8():
    tree = ast.parse((REPO_ROOT / "app.py").read_text(encoding="utf-8"))
    top_level_calls = [
        node.value.func.id
        for node in tree.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
    ]
    assert "ensure_utf8_stdio" in top_level_calls

    for name in ("run_cycle.cmd", "run_experiment_resolve.cmd"):
        text = (REPO_ROOT / "deploy" / "windows" / name).read_text(encoding="utf-8")
        assert "PYTHONUTF8=1" in text
        assert "PYTHONIOENCODING=utf-8:replace" in text


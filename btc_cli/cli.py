"""Typer commands: argument parsing and terminal output only; the work happens in pipeline.py."""

import contextlib
import logging
from collections.abc import Iterator

import typer
from google import genai
from rich import box
from rich.panel import Panel

from btc_cli import heartbeat, pipeline, storage
from btc_cli.console import console

# Create the Typer app instance
app = typer.Typer(help="Bitcoin AI CLI Tool — Autonomous Futures Paper-Trading & Telemetry")

# Exit code when another run holds the lock: distinct from errors (1) and usage mistakes (2),
# so a scheduler can tell "skipped, try next time" from "failed".
EXIT_RUN_IN_PROGRESS = 3


@contextlib.contextmanager
def _one_run_at_a_time(command: str) -> Iterator[None]:
    """Run the block under the data folder's run lock, or exit 3 without doing anything."""
    try:
        with storage.run_lock(command):
            yield
    except storage.RunLockedError as e:
        console.print(
            f"[yellow]Another run is in progress ({e.holder}). Nothing was done.\n"
            f"The lock is released automatically when that run ends. Lock file: {storage.display_path(e.path)}[/yellow]"
        )
        raise typer.Exit(code=EXIT_RUN_IN_PROGRESS)


def _strategy_flags(def_flag: bool, greed_flag: bool) -> tuple[bool, bool]:
    """(run_def, run_greed) from --def/--greed; both flags at once is an error."""
    if def_flag and greed_flag:
        console.print("[red]ERROR: Cannot pass both flags. To run both, omit flags entirely.[/red]")
        raise typer.Exit(1)

    run_def = True if not greed_flag else False
    run_greed = True if not def_flag else False
    return run_def, run_greed


@app.command("run")
def run_command(
    symbol: str = typer.Argument("BTC/USDT:USDT"),
    def_flag: bool = typer.Option(False, "--def", help="Run ONLY the Defensive Strategy"),
    greed_flag: bool = typer.Option(False, "--greed", help="Run ONLY the Greedy Strategy"),
):
    """Execute one full autonomous trading cycle (resolve open trades -> 3 subagents -> Orchestrator -> Operator)."""
    run_def, run_greed = _strategy_flags(def_flag, greed_flag)
    with _one_run_at_a_time("run"):
        heartbeat.ping("start", f"run {symbol}")
        try:
            failed = pipeline.run_cycle(symbol, run_def=run_def, run_greed=run_greed)
        except typer.Exit as exc:
            summary = heartbeat.format_cycle_summary(storage.read_last_run()) or f"exit {exc.exit_code}"
            heartbeat.ping("fail" if exc.exit_code != 0 else "success", summary)
            raise
        except Exception as exc:
            heartbeat.ping("fail", f"Unhandled {type(exc).__name__}")
            raise

        summary = heartbeat.format_cycle_summary(storage.read_last_run())
        if failed:
            heartbeat.ping("fail", summary)
            raise typer.Exit(code=1)
        heartbeat.ping("success", summary)


@app.command("scout-models")
def scout_models_command():
    """Check now which Gemini models answer, rank them into tiers and save the roster (normally automatic, once a day)."""
    from btc_cli import model_scout

    with _one_run_at_a_time("scout-models"):
        roster = model_scout.run_scout()
    if roster is None:
        console.print("[red]Model scout could not build a roster (see error.log); the previous roster stays in use.[/red]")
        raise typer.Exit(code=1)
    model_scout.render_roster(roster)


@app.command("status")
def status_command(symbol: str | None = typer.Argument(None, help="Optional symbol filter (e.g. BTC/USDT:USDT)")):
    """Read-only dashboard: time since last check, open positions, alerts, and Day/Month/Year/Historic P&L."""
    pipeline.run_status_dashboard(symbol)


@app.command("history")
def history_command(
    symbol: str | None = typer.Argument(None, help="Optional symbol filter (e.g. BTC/USDT:USDT)"),
    def_flag: bool = typer.Option(False, "--def", help="Show ONLY the Defensive Strategy"),
    greed_flag: bool = typer.Option(False, "--greed", help="Show ONLY the Greedy Strategy"),
    limit: int = typer.Option(20, "--limit", "-n", min=1, help="Maximum closed trades to display"),
):
    """Read-only table of recent closed paper trades."""
    run_def, run_greed = _strategy_flags(def_flag, greed_flag)
    pipeline.run_history(symbol, run_def=run_def, run_greed=run_greed, limit=limit)


@app.command("last")
def last_command(
    def_flag: bool = typer.Option(False, "--def", help="Show ONLY the Defensive Strategy"),
    greed_flag: bool = typer.Option(False, "--greed", help="Show ONLY the Greedy Strategy"),
):
    """Read-only view of the latest Orchestrator and Subagent reports."""
    run_def, run_greed = _strategy_flags(def_flag, greed_flag)
    pipeline.run_last(run_def=run_def, run_greed=run_greed)


@app.command("check-setup")
def check_setup_command():
    """Check that configured Gemini models across all tiers are served and quota numbers are recent (no generation)."""
    if not pipeline.run_check_setup():
        raise typer.Exit(code=1)


@app.command("mock")
def mock_command(filename: str = typer.Argument(..., help="The mock payload file name (e.g. mock_long.json)")):
    """Feed a mock JSON payload directly to the Python Operator to verify order math (offline)."""
    try:
        pipeline.run_mock(filename)
    except (RuntimeError, ValueError) as e:
        logging.error(f"Mock command failed: {e}", exc_info=True)
        console.print(Panel(f"[red]ERROR: {e}[/red]", title="[red]System Failure[/red]", border_style="red", box=box.ROUNDED, expand=False))
        raise typer.Exit(code=1)
    except genai.errors.APIError as e:
        logging.error(f"Gemini API Error in mock command: {e}", exc_info=True)
        console.print(Panel("[red]ERROR: AI processing failed. Check error.log for details.[/red]", title="[red]System Failure[/red]", border_style="red", box=box.ROUNDED, expand=False))
        raise typer.Exit(code=1)
    except Exception as e:
        logging.error(f"Unexpected error in mock command: {e}", exc_info=True)
        console.print(Panel("[red]ERROR: An unexpected failure occurred. Check error.log.[/red]", title="[red]System Failure[/red]", border_style="red", box=box.ROUNDED, expand=False))
        raise typer.Exit(code=1)

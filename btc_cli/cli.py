"""Typer commands: argument parsing and terminal output only; the work happens in pipeline.py."""

import contextlib
from datetime import datetime, timezone
import logging
import pathlib
from collections.abc import Iterator

import typer
from google import genai
from rich import box
from rich.panel import Panel
from rich.table import Table

from btc_cli import config, experiment, experiment_report, heartbeat, pipeline, storage
from btc_cli.console import console

# Create the Typer app instance
app = typer.Typer(help="Bitcoin AI CLI Tool — Autonomous Futures Paper-Trading & Telemetry")
experiment_app = typer.Typer(help="Paired-arm paper-trading study (status, resolve, report).")
app.add_typer(experiment_app, name="experiment")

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


@experiment_app.command("status")
def experiment_status_command(
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Experiment ID (defaults to [experiment] experiment_id)."),
):
    """Read-only summary of recorded cycles, shadow decisions, resolved trades, arm M usage, and M-vs-P agreement."""
    exp_id = experiment_id or config.EXPERIMENT_ID
    exp_dir = experiment.experiment_dir(exp_id)
    decisions = experiment.read_jsonl(exp_dir / "decisions.jsonl")
    resolved = experiment.read_jsonl(exp_dir / "resolved.jsonl")
    stats = experiment_report.compute_experiment_stats(decisions, resolved)
    arm_m_state = experiment.load_arm_m_state(exp_dir, datetime.now(timezone.utc))

    console.print(
        f"\n[bold cyan]Experiment {exp_id}[/bold cyan] "
        f"(enabled={config.EXPERIMENT_ENABLED}, cycles={stats['total_cycles']}, "
        f"decisions={stats['total_decisions']}, resolved={stats['total_resolved']})"
    )
    if arm_m_state.get("counts"):
        usage_str = ", ".join(f"{k}={v}/{config.EXPERIMENT_ARM_M_DAILY_BUDGET_PER_MODEL}" for k, v in sorted(arm_m_state["counts"].items()))
        console.print(f"[dim]Arm M usage ({arm_m_state['date_pt']} PT): {usage_str} (cycles_run={arm_m_state['cycles_run']})[/dim]")
    else:
        console.print(f"[dim]Arm M usage ({arm_m_state['date_pt']} PT): 0 cycles run today[/dim]")

    table = Table(title="Paired Arms Summary", box=box.ROUNDED)
    table.add_column("Arm")
    table.add_column("Strategy")
    table.add_column("Cycles", justify="right")
    table.add_column("Dir", justify="right")
    table.add_column("Resolved", justify="right")
    table.add_column("Mean Net R", justify="right")
    for row in stats["arms"]:
        mean_r_str = f"{row['mean_r']:+.3f}R" if row["mean_r"] is not None else "-"
        table.add_row(
            row["arm"], row["strategy"], str(row["cycles"]),
            str(row["directional"]), str(row["resolved"]), mean_r_str,
        )
    if stats["arms"]:
        console.print(table)
    for comp in stats["comparisons"]:
        if comp["question"] == "Q3":
            agree = f"{comp['agreement_pct']:.1f}%" if comp["agreement_pct"] is not None else "-"
            console.print(f"[dim]{comp['label']}: agreement={agree} ({comp['shared_cycles']} cycles)[/dim]")


@experiment_app.command("resolve")
def experiment_resolve_command(
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Experiment ID to resolve."),
    symbol: str | None = typer.Option(None, "--symbol", help="Optional symbol filter."),
):
    """Resolve pending shadow trades against 1m candles + ticks (idempotent)."""
    exp_id = experiment_id or config.EXPERIMENT_ID
    with _one_run_at_a_time("experiment-resolve"):
        summary = experiment.resolve_shadow_trades(experiment_id=exp_id, symbol=symbol)
    console.print(
        f"[green]Resolved shadow trades ({exp_id}):[/green] "
        f"checked={summary['checked']}, newly_resolved={summary['newly_resolved']}, "
        f"still_open={summary['still_open']}, already_resolved={summary['already_resolved']}"
    )


@experiment_app.command("report")
def experiment_report_command(
    experiment_id: str | None = typer.Option(None, "--experiment-id", help="Experiment ID to summarize."),
    output: pathlib.Path | None = typer.Option(None, "--output", "-o", help="Output HTML file path."),
):
    """Generate a self-contained HTML checkpoint report for the paired-arm study."""
    exp_id = experiment_id or config.EXPERIMENT_ID
    exp_dir = experiment.experiment_dir(exp_id)
    decisions = experiment.read_jsonl(exp_dir / "decisions.jsonl")
    resolved = experiment.read_jsonl(exp_dir / "resolved.jsonl")
    stats = experiment_report.compute_experiment_stats(decisions, resolved)
    html_text = experiment_report.render_experiment_html(stats, exp_id)
    out_path = pathlib.Path(output) if output is not None else (exp_dir / "report.html")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_text, encoding="utf-8")
    console.print(f"[green]Experiment HTML report written:[/green] {storage.display_path(out_path)}")
    console.print(f"[dim]Cycles={stats['total_cycles']}, Decisions={stats['total_decisions']}, Resolved={stats['total_resolved']}[/dim]")

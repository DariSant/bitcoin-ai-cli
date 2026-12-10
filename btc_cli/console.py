"""The shared Rich console and the panels every command prints.

Lives outside cli.py so the pipeline and agents can print without importing the CLI.
"""

from collections.abc import Iterable
from datetime import datetime, timezone
import sys
from typing import Any

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()


def ensure_utf8_stdio(streams: Iterable[Any] | None = None) -> None:
    """Reconfigure stdout/stderr to UTF-8 with replacement to prevent cp1252 crashes on Windows."""
    targets = (sys.stdout, sys.stderr) if streams is None else streams
    for stream in targets:
        if stream is None:
            continue
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def get_bias_color(bias: str) -> str:
    """Panel colour for an agent bias."""
    if bias in ("STRONGLY_BULLISH", "BULLISH"):
        return "green"
    elif bias in ("STRONGLY_BEARISH", "BEARISH"):
        return "red"
    return "yellow"


def format_pipe_string(text: str) -> str:
    """
    Splits dense, pipe-separated string outputs into a clean, multi-line format
    with bullet points for terminal UI readability.
    """
    if not text:
        return ""
    # Split by pipe and clean up whitespace
    segments = [seg.strip() for seg in text.split('|') if seg.strip()]
    # Rejoin with newlines and bullet points
    return "\n".join(f"  • {seg}" for seg in segments)


def render_execution_ticket(ticket: dict, strategy: str) -> None:
    """
    Centralized function to render an execution ticket cleanly.
    """
    verdict = ticket.get("verdict", "")
    panel_color = "green" if verdict == "GO LONG" else "red" if verdict == "GO SHORT" else "yellow"

    timestamp = ticket.get("entry_timestamp", datetime.now().timestamp())
    opened_str = datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')

    operator_summary_lines = [
        f"[bold {panel_color}]Verdict:[/] {verdict}\n",
        f"[bold {panel_color}]Opened:[/] {opened_str}"
    ]

    close_timestamp = ticket.get("exit_timestamp") or ticket.get("close_timestamp")
    if close_timestamp:
        # close_timestamp is stored in seconds (candle ms / 1000 in the resolution check).
        # If it happens to be > 1e11 (unlikely to be valid seconds unless far future, likely ms), handle it gracefully
        if close_timestamp > 1e11:
            close_timestamp /= 1000.0
        closed_str = datetime.fromtimestamp(close_timestamp, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
        operator_summary_lines.append(f"[bold {panel_color}]Closed:[/] {closed_str}")

    operator_summary_lines.extend([
        f"[bold {panel_color}]Order Type:[/] {ticket.get('order_type', '')}",
        f"[bold {panel_color}]Entry Price:[/] ${ticket.get('entry_price', 0):,.2f}",
        f"[bold {panel_color}]Stop Loss:[/] ${ticket.get('stop_loss', 0):,.2f}",
        f"[bold {panel_color}]Take Profit:[/] ${ticket.get('take_profit', 0):,.2f}",
        f"[bold {panel_color}]Risk/Reward Ratio:[/] {ticket.get('risk_reward_ratio', 0):.2f}",
        f"[bold {panel_color}]Position Size USD:[/] ${ticket.get('position_size_usd', 0):,.2f}",
    ])
    if ticket.get("risk_usd") is not None:
        operator_summary_lines.append(f"[bold {panel_color}]Risk USD:[/] ${float(ticket['risk_usd']):,.2f}")
    if ticket.get("leverage_used") is not None:
        operator_summary_lines.append(f"[bold {panel_color}]Leverage:[/] {float(ticket['leverage_used']):.2f}x")

    operator_summary = "\n".join(operator_summary_lines)

    # The panel draws its own rounded border, so the title only needs plain text.
    # (Adding our own corner characters here made two borders overlap.)
    panel_title = f"[ {strategy.upper()} Operator: Execution Ticket ]"
    console.print(Panel(operator_summary, title=panel_title, border_style=panel_color, box=box.ROUNDED, expand=False))


def render_technical_report(tech_report: dict) -> None:
    """Print the Agent 1 (technical) panel."""
    tech_bias = tech_report.get('bias', 'NEUTRAL')
    tech_color = get_bias_color(tech_bias)

    tech_summary = (
        f"[bold]General Analysis:[/bold]\n{tech_report.get('general_analysis', '')}\n\n"
        f"Bias: [{tech_color} bold]{tech_bias}[/{tech_color} bold]\n\n"
        f"[bold]Trend State:[/bold]\n{format_pipe_string(tech_report.get('trend_state', ''))}\n\n"
        f"[bold]Momentum Divergence:[/bold]\n{format_pipe_string(tech_report.get('momentum_divergence', ''))}\n\n"
        f"[bold]Key Level Interaction:[/bold]\n{format_pipe_string(tech_report.get('key_level_interaction', ''))}"
    )

    console.print(Panel(tech_summary, title="[Technical Analysis Agent]", border_style=tech_color, box=box.ROUNDED, expand=False))


def render_volume_report(vol_report: dict) -> None:
    """Print the Agent 2 (volume and liquidity) panel."""
    vol_bias = vol_report.get('bias', 'NEUTRAL')
    vol_color = get_bias_color(vol_bias)

    vol_summary = (
        f"[bold]General Analysis:[/bold]\n{vol_report.get('general_analysis', '')}\n\n"
        f"Bias: [{vol_color} bold]{vol_bias}[/{vol_color} bold]\n\n"
        f"[bold]Liquidity State:[/bold]\n{format_pipe_string(vol_report.get('liquidity_state', ''))}\n\n"
        f"[bold]Volume Momentum:[/bold]\n{format_pipe_string(vol_report.get('volume_momentum', ''))}\n\n"
        f"[bold]Magnet Target:[/bold]\n{format_pipe_string(vol_report.get('magnet_target', ''))}"
    )

    console.print(Panel(vol_summary, title="[Volume & Liquidity Agent]", border_style=vol_color, box=box.ROUNDED, expand=False))


def render_liquidation_report(liq_report: dict) -> None:
    """Print the Liquidation Heatmap Observer subagent panel (15m & 4h clusters)."""
    liq_bias = liq_report.get('bias', 'NEUTRAL')
    liq_color = get_bias_color(liq_bias)

    liq_summary = (
        f"[bold]General Analysis:[/bold]\n{liq_report.get('general_analysis', '')}\n\n"
        f"Bias: [{liq_color} bold]{liq_bias}[/{liq_color} bold]\n\n"
        f"[bold]15m Liquidation Nodes:[/bold]\n{format_pipe_string(liq_report.get('nearest_15m_nodes', ''))}\n\n"
        f"[bold]4h Liquidation Nodes:[/bold]\n{format_pipe_string(liq_report.get('nearest_4h_nodes', ''))}\n\n"
        f"[bold]Crowding & Squeeze:[/bold]\n{format_pipe_string(liq_report.get('crowding_and_squeeze', ''))}"
    )

    console.print(Panel(liq_summary, title="[Liquidation Heatmap Observer]", border_style=liq_color, box=box.ROUNDED, expand=False))


def render_orchestrator_report(report: dict, title: str, border_style: str) -> None:
    """Print an Orchestrator (defensive or greedy) panel."""
    verdict = report.get('final_verdict', 'SIT ON HANDS')
    summary = (
        f"[bold]Executive Summary:[/bold]\n{report.get('executive_summary', '')}\n\n"
        f"[bold]Confluence Matrix:[/bold]\n{format_pipe_string(report.get('confluence_matrix', ''))}\n\n"
        f"[bold]Risk Vector:[/bold]\n{format_pipe_string(report.get('risk_vector', ''))}\n\n"
        f"[bold]Final Verdict:[/bold] {verdict}"
    )

    console.print(Panel(summary, title=title, border_style=border_style, box=box.ROUNDED, expand=False))


def render_manager_report(report: dict, title: str, border_style: str) -> None:
    """Legacy alias for `render_orchestrator_report`."""
    render_orchestrator_report(report, title, border_style)


def render_invalid_ticket(
    verdict: str,
    current_price,
    threat_level,
    magnet_target,
    stop_loss: float,
    take_profit: float,
    reason: str | None = None,
) -> None:
    """Print the operator's diagnostic panel for a ticket rejected by validation."""
    reason_line = f"Reason: {reason}\n" if reason else ""
    diagnostic_text = (
        f"[bold red]⛔ INVALID TICKET LOGIC DETECTED[/bold red]\n\n"
        f"{reason_line}"
        f"Verdict: {verdict}\n"
        f"Current Price: {current_price}\n"
        f"Threat Level (from Agent 1): {threat_level} (Type: {type(threat_level)})\n"
        f"Magnet Target (from Agent 2): {magnet_target} (Type: {type(magnet_target)})\n"
        f"Calculated Stop Loss: {stop_loss}\n"
        f"Calculated Take Profit: {take_profit}"
    )
    console.print(Panel(diagnostic_text, border_style="red", box=box.ROUNDED, expand=False))


def _fmt_pnl(pnl_usd: float) -> str:
    color = "green" if pnl_usd > 0 else "red" if pnl_usd < 0 else "white"
    sign = "+" if pnl_usd > 0 else "-" if pnl_usd < 0 else ""
    return f"[{color}]{sign}${abs(pnl_usd):,.2f}[/{color}]"


def _fmt_r(r_val: float) -> str:
    color = "green" if r_val > 0 else "red" if r_val < 0 else "white"
    return f"[{color}]{r_val:+.2f}R[/{color}]"


def render_status_dashboard(summary: dict, damaged_warnings: list[str] | tuple[str, ...] = ()) -> None:
    """Render the read-only health, active position, and Day/Month/Year/Historic P&L dashboard."""
    last_ts = summary.get("last_check_utc")
    elapsed = summary.get("last_check_elapsed", "never")
    last_line = f"{elapsed} ({last_ts})" if last_ts else "never"
    last_status = summary.get("last_status", "NONE")
    status_color = "green" if last_status == "OK" else "yellow" if last_status in ("SKIPPED_OPEN_POSITIONS", "GATE_SKIPPED", "NONE") else "red"

    quota = summary.get("quota") or {}
    window = quota.get("window", "-")
    local_time = quota.get("local_time", "-")
    slots = quota.get("slot_assignments") or {}
    orch_model = slots.get("orchestrator_defensive") or "-"
    sub_model = slots.get("subagent_technical") or "-"

    health_lines = [
        f"[bold]Last Market Check:[/bold] {last_line}",
        f"[bold]Last Cycle Status:[/bold] [{status_color}]{last_status}[/{status_color}]"
        + (f" ({summary['last_symbol']})" if summary.get("last_symbol") else ""),
        f"[bold]Quota Window ({quota.get('peak_timezone', 'Europe/Paris')}):[/bold] {window} @ {local_time}",
        f"[bold]Active Slot Models:[/bold] Orchestrator={orch_model} | Subagents={sub_model}",
    ]
    if summary.get("last_error"):
        health_lines.append(f"[bold red]Last Error:[/bold red] {summary['last_error']}")

    console.print(Panel("\n".join(health_lines), title="Bitcoin AI CLI Status", border_style="cyan", box=box.ROUNDED, expand=False))

    alerts = list(summary.get("model_alerts") or [])
    if alerts or damaged_warnings:
        alert_lines = [
            f"• Model alert: {a.get('model')} ({a.get('tier')}) — {a.get('reason')}"
            for a in alerts
        ]
        alert_lines.extend(f"• {w}" for w in damaged_warnings)
        console.print(Panel("\n".join(alert_lines), title="Alerts & Warnings", border_style="yellow", box=box.ROUNDED, expand=False))

    open_trades = summary.get("open_trades") or []
    if open_trades:
        open_table = Table(title="Active Open Positions", box=box.ROUNDED)
        open_table.add_column("Strategy", style="cyan")
        open_table.add_column("Symbol")
        open_table.add_column("Verdict")
        open_table.add_column("Entry", justify="right")
        open_table.add_column("SL", justify="right")
        open_table.add_column("TP", justify="right")
        open_table.add_column("R:R", justify="right")
        open_table.add_column("Size USD", justify="right")
        open_table.add_column("Age", justify="right")
        for t in open_trades:
            open_table.add_row(
                t["strategy"].upper(),
                t["symbol"],
                t["verdict"],
                f"${t['entry_price']:,.2f}",
                f"${t['stop_loss']:,.2f}",
                f"${t['take_profit']:,.2f}",
                f"{t['risk_reward_ratio']:.2f}",
                f"${t['position_size_usd']:,.2f}",
                t["age"],
            )
        console.print(open_table)
    else:
        console.print("[dim]Active Open Positions: none[/dim]")

    pnl_table = Table(title="Realized P&L Summary (UTC)", box=box.ROUNDED)
    pnl_table.add_column("Strategy", style="cyan")
    pnl_table.add_column("Period")
    pnl_table.add_column("Trades", justify="right")
    pnl_table.add_column("Win Rate", justify="right")
    pnl_table.add_column("Net P&L", justify="right")
    pnl_table.add_column("Net R", justify="right")

    pnl_data = summary.get("pnl") or {}
    period_labels = (("today", "Today"), ("month", "This Month"), ("year", "This Year"), ("historic", "Historic (All)"))
    for strat_key, strat_label in (("defensive", "DEFENSIVE"), ("greedy", "GREEDY"), ("combined", "COMBINED")):
        strat_buckets = pnl_data.get(strat_key) or {}
        for p_key, p_label in period_labels:
            b = strat_buckets.get(p_key) or {"trades": 0, "win_rate_pct": None, "pnl_usd": 0.0, "r_total": 0.0}
            wr = f"{b['win_rate_pct']:.1f}%" if b.get("win_rate_pct") is not None else "-"
            pnl_table.add_row(
                strat_label if p_key == "today" else "",
                p_label,
                str(b["trades"]),
                wr,
                _fmt_pnl(b["pnl_usd"]),
                _fmt_r(b["r_total"]),
            )
    console.print(pnl_table)


def render_history_table(trades: list[dict], limit: int) -> None:
    """Render recent closed trades newest first."""
    if not trades:
        console.print("[dim]No closed trades recorded yet.[/dim]")
        return

    table = Table(title=f"Closed Trade History (latest {min(len(trades), limit)})", box=box.ROUNDED)
    table.add_column("Closed UTC")
    table.add_column("Strategy", style="cyan")
    table.add_column("Symbol")
    table.add_column("Verdict")
    table.add_column("Result")
    table.add_column("Net P&L", justify="right")
    table.add_column("R", justify="right")
    table.add_column("Ver")

    for t in trades[:limit]:
        closed_str = t.get("resolved_at_utc") or "-"
        if closed_str == "-" and t.get("close_timestamp"):
            ts = float(t["close_timestamp"])
            if ts > 1e11:
                ts /= 1000.0
            closed_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        res = t.get("result", "-")
        res_fmt = f"[green]{res}[/green]" if res == "WIN" else f"[red]{res}[/red]" if res == "LOSS" else res
        pnl_val = float(t["pnl_net"] if t.get("pnl_net") is not None else t.get("pnl_usd", 0.0))
        r_val = t.get("r_multiple")
        r_str = _fmt_r(float(r_val)) if r_val is not None else "-"
        table.add_row(
            str(closed_str),
            str(t.get("strategy", "-")).upper(),
            str(t.get("symbol", "-")),
            str(t.get("verdict", "-")),
            res_fmt,
            _fmt_pnl(pnl_val),
            r_str,
            str(t.get("strategy_version", "-")),
        )
    console.print(table)

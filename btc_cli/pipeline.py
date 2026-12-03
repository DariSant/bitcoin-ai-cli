"""The command flows: status, analyze, operate, mock, and the open-trade check they share.

Moved from app.py without behaviour changes; known bugs are listed in TODO.md and
pinned by tests/characterization/.
"""

import enum
import json
import logging
import os
import pathlib
from collections.abc import Callable
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import httpx

import typer
from google import genai
from rich import box
from rich.panel import Panel
from rich.table import Table

from btc_cli import agents, config, data, ledger, liquidation, storage, trade_operator
from btc_cli.console import (
    console,
    render_execution_ticket,
    render_invalid_ticket,
    render_liquidation_report,
    render_manager_report,
    render_orchestrator_report,
    render_technical_report,
    render_volume_report,
)
from btc_cli.indicators import calculate_indicators
from btc_cli.quota_router import QuotaCoordinator, window_for_hour


class Position(enum.Enum):
    """What the pre-flight check found for one strategy."""

    FREE = "free"  # no open trade: the strategy may trade
    OPEN = "open"  # an open trade blocks new ones until it is resolved
    DAMAGED = "damaged"  # a damaged ledger or history blocks new ones; the command exits 1
    UNCHECKED = "unchecked"  # market data to check the open trade was unavailable; it stays open, the command exits 1

    @property
    def failed(self) -> bool:
        """True when the strategy is blocked by a problem the command must report with exit 1."""
        return self in (Position.DAMAGED, Position.UNCHECKED)


def _block_on_damaged_record(strategy: str, kind: str, error: storage.DamagedRecordError) -> Position:
    """Log and show a damaged recorded file, then block the strategy (AGENTS.md §2.3: keep the bytes, never overwrite)."""
    logging.error(f"Damaged {kind} for {strategy}, left untouched: {error}", exc_info=error)
    console.print(
        f"[bold red]❌ The {kind} file for {strategy.upper()} can't be read and was left untouched: {storage.display_path(error.path)}\n"
        f"New trades for {strategy.upper()} are blocked until it is repaired. Details in error.log.[/bold red]"
    )
    return Position.DAMAGED


def check_open_positions(
    symbol: str,
    strategy: str,
    candle_fetcher: Callable[[], list[list]] | None = None,
) -> Position:
    """
    Pre-flight check for open positions. Reads BASE_DIR/{strategy}/{symbol}_paper_ledger.json.
    If OPEN, fetches recent 15m candles to see if TP/SL was hit.
    If hit, logs to history and returns FREE (proceed). If not hit, returns OPEN (skip).
    If no open position, returns FREE. A damaged ledger or history returns DAMAGED (skip).
    """
    # Ensure strategy directory exists
    storage.ensure_strategy_dir(strategy)

    ledger_path = storage.ledger_path(strategy, symbol)
    history_path = storage.history_path(strategy, symbol)

    try:
        trade = storage.read_ledger(ledger_path)
    except storage.DamagedRecordError as e:
        return _block_on_damaged_record(strategy, "ledger", e)
    if trade is None:
        return Position.FREE

    if trade.get("status") != "OPEN":
        return Position.FREE

    if not trade.get("entry_timestamp"):
        return Position.FREE

    try:
        ohlcv = candle_fetcher() if candle_fetcher is not None else data.fetch_resolution_candles(symbol)
    except data.MarketDataError as e:
        # Never guess: the trade stays open and is checked again next run (AGENTS.md §2.6).
        logging.error(f"Could not fetch candles to check the open {strategy} trade", exc_info=True)
        console.print(
            f"[bold red]❌ Could not fetch market data to check the open {strategy.upper()} trade ({type(e.__cause__).__name__}). "
            f"It stays open and is checked again next run. Details in error.log.[/bold red]"
        )
        return Position.UNCHECKED

    exit_ = ledger.find_exit(trade, ohlcv)

    if exit_ is not None:
        pnl_usd = ledger.calculate_pnl(trade, exit_.result)
        # The trade keeps the strategy_version it was opened with; this records the rules that resolved it.
        closed_trade = {
            **ledger.close_trade(trade, exit_, pnl_usd),
            "resolved_at_utc": storage.utc_iso(datetime.now(timezone.utc)),
            "resolved_by_strategy_version": config.STRATEGY_VERSION,
        }
        try:
            storage.move_to_history(ledger_path, history_path, closed_trade)
        except storage.DamagedRecordError as e:
            # Nothing was written: the trade stays OPEN and is resolved again once history is repaired.
            return _block_on_damaged_record(strategy, "trade history", e)

        console.print(Panel(
            f"[bold]Trade Closed ({strategy.upper()}):[/bold] {exit_.result}\n[bold]PnL:[/bold] ${pnl_usd:,.2f}",
            title="[Position Update]", border_style="cyan", box=box.ROUNDED, expand=False
        ))
        # Allow pipeline to proceed
        return Position.FREE

    render_execution_ticket(trade, strategy)
    console.print(f"[yellow]Status: Active position detected for {strategy.upper()}. Execution halted until TP/SL resolution.[/yellow]")
    return Position.OPEN


def _print_timeframe_metrics(title: str, d: dict) -> None:
    typer.secho(title, fg=typer.colors.BLUE, bold=True)
    typer.echo(f"Current Price : ${d['price']:,.2f}")
    typer.echo(f"Volume / VMA (20) : {d['volume']} / {d['vma_20']}")
    typer.echo(f"Volume Profile POC: ${d['poc_price']}")
    typer.echo(f"EMAs (34,89,144) : {d['ema_34']}, {d['ema_89']}, {d['ema_144']}")
    typer.echo(f"RSI (13,47)      : {d['rsi_13']}, {d['rsi_47']}")
    typer.echo(f"RSI Delta        : {d['rsi_delta']}")
    typer.echo(f"Volatility (ATR 14): ${d['atr_14']}")
    typer.echo(f"Value Area (VAL - VAH): ${d['val']} - ${d['vah']} ({d['va_status']})")
    typer.echo(f"Mean Reversion: {d['dist_144_percent']}% from EMA | {d['dist_poc_percent']}% from POC")


def run_status(symbol: str = 'BTC/USDT') -> None:
    """
    Fetch MTF (4h, 15m) data for a given symbol and print the raw metrics.
    No AI analysis is executed.
    """
    try:
        exchange = data.create_exchange()

        # Fetch and analyze data for both timeframes
        df_4h = data.fetch_ohlcv_data(exchange, symbol, '4h')
        data_4h = calculate_indicators(df_4h, '4h')
        df_15m = data.fetch_ohlcv_data(exchange, symbol, '15m')
        data_15m = calculate_indicators(df_15m, '15m')

    except (RuntimeError, ValueError, Exception) as e:
        logging.error("Failed to calculate metrics", exc_info=True)
        typer.secho(f"\n❌ Error: Could not calculate metrics. Check error.log for details.\n", fg=typer.colors.RED, bold=True)
        raise typer.Exit(code=1)

    # Print the raw metrics cleanly to the console (header hardcodes BTC/USDT, see TODO.md cleanup item)
    typer.secho("\n📊 Multi-Timeframe Analysis (Binance: BTC/USDT)", fg=typer.colors.CYAN, bold=True)
    typer.secho("=" * 60, fg=typer.colors.CYAN)
    _print_timeframe_metrics("📈 4H Macro Trend Metrics", data_4h)
    typer.secho("-" * 60, fg=typer.colors.CYAN)
    _print_timeframe_metrics("📉 15m Micro Trend Metrics", data_15m)
    typer.secho("=" * 60 + "\n", fg=typer.colors.CYAN)

    # Status is saved under the "system" strategy
    filepath = storage.log_execution("status", "system", symbol, data_4h, data_15m)
    now_utc_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    console.print(f"[dim]💾 [{now_utc_str}] Footprint saved to: {storage.display_path(filepath)}[/dim]")


def _reject_ticket(final_verdict: str, current_price, threat_level, magnet_target, order: trade_operator.OrderCalc) -> None:
    """Show and record a ticket whose stop or target contradicts its direction."""
    render_invalid_ticket(final_verdict, current_price, threat_level, magnet_target, order.stop_loss, order.take_profit)

    timestamp_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    log_entry = (
        f"[{timestamp_str}] ERROR: INVALID TICKET LOGIC | "
        f"Verdict: {final_verdict} | "
        f"Price: {current_price} | "
        f"Threat: {threat_level} | "
        f"Magnet: {magnet_target} | "
        f"SL: {order.stop_loss} | "
        f"TP: {order.take_profit}\n"
    )
    storage.append_operator_error(log_entry)


def run_operate(symbol: str = 'BTC/USDT', run_def: bool = True, run_greed: bool = True) -> bool:
    """
    Execute trading operations based on recent analysis.
    Returns True if a damaged ledger or history, or unavailable market data, blocked a strategy (the CLI then exits 1).
    """
    positions = {s: check_open_positions(symbol, s) for s, wanted in (("defensive", run_def), ("greedy", run_greed)) if wanted}
    strategies_to_run = [s for s, position in positions.items() if position is Position.FREE]
    damaged = any(position.failed for position in positions.values())

    # Known P2 issue: operate never calls Gemini but still requires the key and a client.
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        typer.secho("Error: GEMINI_API_KEY environment variable is missing. Please set it in your .env file.", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    client = agents.make_client(api_key)

    for strategy in strategies_to_run:
        most_recent_file = storage.latest_analysis(strategy, symbol, datetime.now(timezone.utc), config.ANALYSIS_MAX_AGE_SECONDS)
        if most_recent_file is None:
            console.print(f"[yellow]No recent analysis found for {strategy.upper()} strategy.[/yellow]")
            continue

        try:
            analysis = storage.read_analysis(most_recent_file)

            timestamp_str = analysis.get("metadata", {}).get("timestamp")
            if not timestamp_str:
                raise ValueError("No timestamp found in metadata.")

            file_time = datetime.fromisoformat(timestamp_str)
            now_dt = datetime.now(timezone.utc) if file_time.tzinfo else datetime.now()

            diff = now_dt - file_time
            if diff.total_seconds() > config.ANALYSIS_MAX_AGE_SECONDS:
                console.print(f"[yellow]No recent analysis has been run in the last {config.ANALYSIS_MAX_AGE_SECONDS // 60} minutes for {strategy.upper()}.[/yellow]")
                continue

            synthesis = analysis.get("agent_3_synthesis", {})
            final_verdict = synthesis.get("final_verdict", "SIT ON HANDS")

            if final_verdict == "SIT ON HANDS":
                console.print(f"\n[yellow]{strategy.capitalize()} Verdict: SIT ON HANDS. Bypassing execution.[/yellow]")
                continue

            console.print(f"\n[green]Proceeding to Agent 4 Execution for {strategy.upper()} Strategy...[/green]")

            # --- Python Short-Circuit Routing & Operator Payload Construction ---
            raw_15m = analysis.get("raw_market_data", {}).get("15m", {})

            current_price = raw_15m.get("price")
            atr_14 = raw_15m.get("atr_14")
            poc_price = raw_15m.get("poc_price")
            calculated_support = raw_15m.get("calculated_support")
            calculated_resistance = raw_15m.get("calculated_resistance")

            if final_verdict == "GO LONG":
                agent_1_threat_level = calculated_support
            else: # "GO SHORT"
                agent_1_threat_level = calculated_resistance

            raw_magnet_string = analysis.get("agent_2_volume", {}).get("magnet_target", "")

            agent_2_magnet_target = trade_operator.parse_magnet_target(raw_magnet_string)
            if agent_2_magnet_target is None:
                agent_2_magnet_target = poc_price
                console.print(f"[yellow]Warning: Could not parse Agent 2 Magnet '{raw_magnet_string}'. Falling back to POC.[/yellow]")

            operator_payload = {
                "verdict": final_verdict,
                "account_balance_usdt": config.ACCOUNT_BALANCE_USDT,
                "risk_per_trade_percent": config.RISK_PER_TRADE_PERCENT,
                "current_price": current_price,
                "atr_14": atr_14,
                "agent_1_threat_level": agent_1_threat_level,
                "agent_2_magnet_target": agent_2_magnet_target
            }

            # --- The Python Operator ---
            entry_price = current_price
            order = trade_operator.compute_order(final_verdict, current_price, atr_14, agent_1_threat_level, agent_2_magnet_target)
            if order is None:
                continue
            if not order.valid:
                _reject_ticket(final_verdict, current_price, agent_1_threat_level, agent_2_magnet_target, order)
                continue

            operator_report = trade_operator.build_operator_report(entry_price, order)

            # Render Operator Panel using centralized ticket
            ticket_data = {
                "verdict": final_verdict,
                "order_type": operator_report.get("order_type"),
                "entry_price": operator_report.get("entry_price"),
                "stop_loss": operator_report.get("stop_loss"),
                "take_profit": operator_report.get("take_profit"),
                "risk_reward_ratio": operator_report.get("risk_reward_ratio"),
                "position_size_usd": operator_report.get("position_size_usd"),
                "entry_timestamp": datetime.now().timestamp()
            }
            render_execution_ticket(ticket_data, strategy)

            # --- Save Execution Footprint ---
            now_utc = datetime.now(timezone.utc)
            now = storage.local_now(now_utc)
            source = storage.analysis_link(most_recent_file, analysis)
            filepath = storage.write_execution_footprint(now, now_utc, strategy, symbol, operator_payload, operator_report, source)

            now_utc_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
            console.print(f"[dim]💾 [{now_utc_str}] Execution Footprint saved to: {storage.display_path(filepath)}[/dim]")

            # --- Save Active Ledger (paper_ledger.json) ---
            ledger_path = storage.ledger_path(strategy, symbol)

            ledger_entry = {
                "symbol": symbol,
                "status": "OPEN",
                "entry_timestamp": now.timestamp(),
                "verdict": operator_payload["verdict"],
                "order_type": operator_report.get("order_type"),
                "entry_price": operator_report.get("entry_price"),
                "stop_loss": operator_report.get("stop_loss"),
                "take_profit": operator_report.get("take_profit"),
                "risk_reward_ratio": operator_report.get("risk_reward_ratio"),
                "position_size_usd": operator_report.get("position_size_usd"),
                **storage.record_header(),
                "strategy": strategy,
                "trade_id": storage.record_id(now_utc, strategy, symbol),
                "entry_time_utc": storage.utc_iso(now_utc),
                **source,
            }

            storage.write_ledger(ledger_path, ledger_entry)

            now_utc_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
            console.print(f"[dim]💾 [{now_utc_str}] Active Ledger updated: {storage.display_path(ledger_path)}[/dim]")

        except typer.Exit:
            raise
        except Exception as e:
            logging.error(f"Failed to read or parse analysis file {most_recent_file} for {strategy}", exc_info=True)
            typer.secho(f"\n❌ Error: Could not read analysis file for {strategy}. Check error.log.\n", fg=typer.colors.RED, bold=True)
            continue

    return damaged


def run_mock(filename: str) -> None:
    """
    Feed a mock JSON payload directly to Agent 4 and display the Execution Ticket.
    """
    # Read and validate the payload
    filepath = pathlib.Path(config.MOCK_DIR) / filename
    if not filepath.exists() or not filepath.is_file():
        raise ValueError(f"File not found: {pathlib.Path(config.MOCK_DIR.name) / filename}")

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            operator_payload = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in payload file: {e}")

    # Basic schema validation
    required_keys = ["verdict", "account_balance_usdt", "risk_per_trade_percent", "current_price", "atr_14", "agent_1_threat_level", "agent_2_magnet_target"]
    for key in required_keys:
        if key not in operator_payload:
            raise ValueError(f"Missing required key in payload: {key}")

    verdict = operator_payload.get("verdict", "")
    if verdict not in ("GO LONG", "GO SHORT"):
        raise ValueError(f"Invalid verdict '{verdict}'. Must be 'GO LONG' or 'GO SHORT'.")

    current_price = operator_payload["current_price"]
    # The same function operate uses, so mock checks the real math (including the 1-ATR stop floor).
    order = trade_operator.compute_order(
        verdict,
        current_price,
        operator_payload["atr_14"],
        operator_payload["agent_1_threat_level"],
        operator_payload["agent_2_magnet_target"],
    )

    if not order.valid:
        console.print(Panel("[bold red]⛔ INVALID TICKET: Mathematical risk logic or Magnet target contradicts the trade direction. Execution halted.[/bold red]", border_style="red", box=box.ROUNDED, expand=False))
        return

    operator_report = trade_operator.build_operator_report(current_price, order)

    # Render Operator Panel using centralized ticket
    ticket_data = {
        "verdict": verdict,
        "order_type": operator_report.get("order_type"),
        "entry_price": operator_report.get("entry_price"),
        "stop_loss": operator_report.get("stop_loss"),
        "take_profit": operator_report.get("take_profit"),
        "risk_reward_ratio": operator_report.get("risk_reward_ratio"),
        "position_size_usd": operator_report.get("position_size_usd"),
        "entry_timestamp": datetime.now().timestamp()
    }
    render_execution_ticket(ticket_data, "MOCK")


def _checked_reply(text: str, schema: type, agent: str, label: str) -> dict | None:
    """The validated reply, or None after logging the raw text and telling the user (TODO.md "AI responses are not validated")."""
    try:
        return agents.parse_reply(text, schema, agent)
    except agents.InvalidReplyError as e:
        logging.error(f"Invalid reply from {e.agent} ({e.reason}). Raw text: {e.raw}")
        console.print(f"[bold red]❌ {label} gave an invalid reply ({e.reason}). Details in error.log.[/bold red]")
        return None


def _route_to_beta_if_fallback(active_model: str | None) -> None:
    """Known P0 bug: one fallback answer moves the rest of this process to output_beta (config.BETA_DIR)."""
    if active_model == config.FALLBACK_MODEL:
        config.BASE_DIR = config.BETA_DIR


def _run_manager(client: genai.Client, router: agents.ModelRouter, symbol: str, strategy: str, prompt: str, tech_report: dict, vol_report: dict, data_4h: dict, data_15m: dict, models_used: dict[str, str]) -> bool:
    """Agent 3 for one strategy: ask, show the synthesis and save the analysis footprint.

    `models_used` holds the models that answered Agents 1 and 2; this strategy's Agent 3 is added to a copy.
    Returns False if neither model answered or the reply was invalid: only this strategy is skipped,
    the other still runs, and the command then exits 1.
    """
    label = strategy.capitalize()
    with console.status(f"[bold cyan]Agent 3 ({label} Manager) Thinking... (Model: {config.PRIMARY_MODEL})[/bold cyan]", spinner="dots"):
        manager_text, active_model = agents.query_llm_with_fallback(client, prompt, agents.Agent3ManagerSchema, f"agent_3_{strategy}", symbol, router)

    if manager_text is None:
        # Skip only this strategy; the other one may still run.
        console.print("[bold red][CRITICAL] Both models unreachable. Skipping cycle.[/bold red]")
        return False

    _route_to_beta_if_fallback(active_model)

    report = _checked_reply(manager_text, agents.Agent3ManagerSchema, f"agent_3_{strategy}", f"Agent 3 ({label} Manager)")
    if report is None:
        console.print(f"[yellow]Skipping the {label} strategy this cycle.[/yellow]")
        return False

    title, border = ("[Defensive Strategy Synthesis]", "magenta") if strategy == "defensive" else ("[Greedy Strategy Synthesis]", "yellow")
    render_manager_report(report, title, border)

    models_used = {**models_used, f"agent_3_{strategy}": active_model}
    filepath = storage.log_execution("analyze", strategy, symbol, data_4h, data_15m, tech_report, vol_report, report, models_used=models_used)
    now_utc_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    console.print(f"[dim]💾 [{now_utc_str}] {label} Footprint saved to: {storage.display_path(filepath)}[/dim]")
    return True


def run_analyze(symbol: str = 'BTC/USDT', run_def: bool = True, run_greed: bool = True) -> bool:
    """
    Fetch MTF (4h, 15m) data for a given symbol and execute trading analysis via AI agents.
    Outputs the Lead Market Strategist thesis for active strategies.
    Returns True if the run failed in part (a damaged ledger or history blocked a strategy, or
    neither AI model answered); the CLI then exits 1 so a scheduler notices.
    """
    def_position = check_open_positions(symbol, "defensive") if run_def else None
    greed_position = check_open_positions(symbol, "greedy") if run_greed else None
    skip_def = def_position is not Position.FREE
    skip_greed = greed_position is not Position.FREE
    failed = any(position is not None and position.failed for position in (def_position, greed_position))

    # If every requested strategy already has an open trade, there is nothing to analyze.
    # Stop here so we don't waste AI calls on Agents 1 and 2 whose reports would be thrown away.
    if skip_def and skip_greed:
        if not failed:
            console.print("[yellow]All requested strategies have open positions. Skipping AI analysis to save API calls.[/yellow]")
        return failed

    # Ensure the Gemini API key is loaded securely
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        typer.secho("Error: GEMINI_API_KEY environment variable is missing. Please set it in your .env file.", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    try:
        exchange = data.create_exchange()

        # Fetch and analyze data for both timeframes (silently)
        df_4h = data.fetch_ohlcv_data(exchange, symbol, '4h')
        data_4h = calculate_indicators(df_4h, '4h')
        df_15m = data.fetch_ohlcv_data(exchange, symbol, '15m')
        data_15m = calculate_indicators(df_15m, '15m')

    except (RuntimeError, ValueError, Exception) as e:
        logging.error("Failed to calculate metrics", exc_info=True)
        typer.secho(f"\n❌ Error: Could not calculate metrics. Check error.log for details.\n", fg=typer.colors.RED, bold=True)
        raise typer.Exit(code=1)

    try:
        client = agents.make_client(api_key)
        # One router per run: once the primary model fails, later agents go straight to the fallback.
        router = agents.ModelRouter()

        tech_payload = agents.build_tech_payload(data_4h, data_15m)
        vol_payload = agents.build_vol_payload(data_4h, data_15m)

        # --- Agent 1: Technical Analyst ---
        with console.status(f"[bold cyan]Agent 1 (Technical Analyst) Thinking... (Model: {config.PRIMARY_MODEL})[/bold cyan]", spinner="dots"):
            agent1_text, active_model = agents.query_llm_with_fallback(client, agents.build_technical_prompt(tech_payload), agents.Agent1TechSchema, "agent_1_technical", symbol, router)

        if agent1_text is None:
            console.print("[bold red][CRITICAL] Both models unreachable. Skipping cycle.[/bold red]")
            return True

        _route_to_beta_if_fallback(active_model)
        models_used = {"agent_1_technical": active_model}

        tech_report = _checked_reply(agent1_text, agents.Agent1TechSchema, "agent_1_technical", "Agent 1 (Technical Analyst)")
        if tech_report is None:
            # Both strategies need Agent 1, so the whole cycle is skipped; auto still runs operate.
            console.print("[yellow]Skipping this cycle.[/yellow]")
            return True

        render_technical_report(tech_report)

        # --- Agent 2: Liquidity/Volume Analyst ---
        with console.status(f"[bold cyan]Agent 2 (Liquidity/Volume Analyst) Thinking... (Model: {config.PRIMARY_MODEL})[/bold cyan]", spinner="dots"):
            agent2_text, active_model = agents.query_llm_with_fallback(client, agents.build_volume_prompt(vol_payload), agents.Agent2VolumeSchema, "agent_2_volume", symbol, router)

        if agent2_text is None:
            console.print("[bold red][CRITICAL] Both models unreachable. Skipping cycle.[/bold red]")
            return True

        _route_to_beta_if_fallback(active_model)
        models_used["agent_2_volume"] = active_model

        vol_report = _checked_reply(agent2_text, agents.Agent2VolumeSchema, "agent_2_volume", "Agent 2 (Liquidity/Volume Analyst)")
        if vol_report is None:
            console.print("[yellow]Skipping this cycle.[/yellow]")
            return True

        render_volume_report(vol_report)

        # --- Agent 3: Lead Market Strategist, one call per strategy ---
        answered = True
        if not skip_def:
            answered &= _run_manager(client, router, symbol, "defensive", agents.build_defensive_prompt(tech_report, vol_report, data_15m), tech_report, vol_report, data_4h, data_15m, models_used)

        if not skip_greed:
            answered &= _run_manager(client, router, symbol, "greedy", agents.build_greedy_prompt(tech_report, vol_report, data_15m), tech_report, vol_report, data_4h, data_15m, models_used)
        if not answered:
            failed = True

    except typer.Exit:
        # Re-raise Typer's Exit exception so the CLI can exit gracefully
        raise
    except genai.errors.APIError as e:
        logging.error("Gemini API Error", exc_info=True)
        typer.secho("\n❌ Error: AI processing failed. Check error.log for details.\n", fg=typer.colors.RED, bold=True)
        raise typer.Exit(code=1)
    except Exception as e:
        logging.error("Unexpected error during AI analysis", exc_info=True)
        typer.secho("\n❌ Error: AI processing failed. Check error.log for details.\n", fg=typer.colors.RED, bold=True)
        raise typer.Exit(code=1)

    return failed


# --- check-setup ---

def limits_age_days(checked_on: date, today: date) -> int:
    """Days since the [gemini_quota] numbers were copied from AI Studio."""
    return (today - checked_on).days


def run_check_setup(today: date | None = None) -> bool:
    """Check configured Gemini models across all tiers, detect model drift, and check quota freshness.

    One model-listing call, no generation. Returns False on a problem that will break runs
    (missing key, listing failed, primary/fallback or tier_3_wide model gone); missing upper-tier
    models, unassigned text models, stale numbers and upgrade candidates are warnings.
    """
    today = today or datetime.now(timezone.utc).date()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        console.print("[bold red]GEMINI_API_KEY is not set (.env).[/bold red]")
        return False
    try:
        available = agents.list_generate_models(agents.make_client(api_key))
    except (genai.errors.APIError, httpx.TransportError) as e:
        logging.error("check-setup: listing Gemini models failed", exc_info=True)
        console.print(f"[bold red]Could not list Gemini models: {type(e).__name__}. Details in error.log.[/bold red]")
        return False

    configured = [
        ("primary", config.PRIMARY_MODEL, config.PRIMARY_DAILY_LIMIT),
        ("fallback", config.FALLBACK_MODEL, config.FALLBACK_DAILY_LIMIT),
    ]
    all_tier_models = [
        (tier, model, config.GEMINI_MODEL_LIMITS.get(model, 0))
        for tier in ("tier_0", "tier_1", "tier_2", "tier_3_wide")
        for model in config.GEMINI_TIERS.get(tier, ())
    ]
    exclude_set = {m for _, m, _ in configured} | {m for _, m, _ in all_tier_models}

    table = Table(title=r"Gemini models (config.toml \[gemini] & \[gemini_tiers])", box=box.ROUNDED)  # \[ : literal brackets
    table.add_column("Tier / Role")
    table.add_column("Model", no_wrap=True)  # a cut-off model name is useless
    table.add_column("Served")
    table.add_column("Daily limit (config)")
    table.add_column("Newer stable candidates", overflow="fold")
    problems: list[str] = []
    warnings: list[str] = []

    for role, model, limit in configured:
        served = model in available
        if not served:
            problems.append(f"The {role} model {model} is no longer served: choose a replacement (strategy change, AGENTS.md §2.4).")
        candidates = agents.upgrade_candidates(available, model, exclude=exclude_set)
        if candidates:
            warnings.append(f"Newer {role} candidates: {', '.join(candidates)}. Check their free-tier limit in AI Studio before proposing one.")
        table.add_row(role, model, "[green]yes[/green]" if served else "[bold red]NO[/bold red]", str(limit), ", ".join(candidates) or "-")

    for tier, model, limit in all_tier_models:
        served = model in available
        if not served:
            if tier == "tier_3_wide":
                problems.append(f"Wide-fallback {tier} model {model} is no longer served: replace it in config.toml [gemini_tiers].")
            else:
                warnings.append(f"{tier} model {model} is no longer served (traffic cascades to lower tiers); update config.toml [gemini_tiers].")
        table.add_row(tier, model, "[green]yes[/green]" if served else "[yellow]NO[/yellow]", str(limit), "-")

    console.print(table)

    # Alert when Google exposes new non-alias, non-preview Gemini text models not yet placed in any tier.
    unassigned = [
        m for m in sorted(set(available) - exclude_set)
        if not m.endswith("-latest") and "-preview" not in m
    ]
    if unassigned:
        warnings.append(
            f"Unassigned Gemini text models available: {', '.join(unassigned)}. "
            "Check AI Studio rate limits to assign a tier in config.toml [gemini_tiers]."
        )

    age = limits_age_days(config.LIMITS_CHECKED_ON, today)
    if age > config.LIMITS_RECHECK_DAYS:
        warnings.append(
            f"The quota numbers were checked {age} days ago ({config.LIMITS_CHECKED_ON}). "
            "Compare them with AI Studio > Rate limits, then update [gemini_quota] in config.toml."
        )
    else:
        console.print(f"Quota numbers checked {config.LIMITS_CHECKED_ON} ({max(age, 0)} days ago; re-check every {config.LIMITS_RECHECK_DAYS}).")

    for message in warnings:
        console.print(f"[yellow]Warning: {message}[/yellow]")
    for message in problems:
        logging.error(f"check-setup: {message}")
        console.print(f"[bold red]Problem: {message}[/bold red]")
    if not problems:
        console.print("[green]Setup OK.[/green]")
    return not problems


# --- Autonomous Cycle (v2: 3 Subagents -> Orchestrator -> Operator) ---


def _safe_liquidation_map(
    symbol: str,
    timeframe: str,
    current_price: float,
    df_closed: object,
    now_ms: int,
    http_client: httpx.Client | None,
) -> dict:
    """Compute 15m/4h liquidation map; degrade gracefully to empty OI/ratios on HTTP failure."""
    try:
        inputs = data.fetch_liquidation_inputs(
            symbol=symbol,
            timeframe=timeframe,
            client=http_client,
            now_ms=now_ms,
        )
        return liquidation.compute_liquidation_map(
            inputs["ohlcv"],
            inputs["oi"],
            inputs["top_ls"],
            inputs["taker"],
            current_price,
            funding_rate=inputs["funding_rate"],
        )
    except (data.MarketDataError, ValueError) as e:
        logging.warning(f"Liquidation inputs unavailable for {symbol} ({timeframe}); falling back to OHLCV-only map: {e}")
        return liquidation.compute_liquidation_map(df_closed, None, None, None, current_price)  # type: ignore[arg-type]


def _write_heartbeat(
    now_utc: datetime,
    symbol: str,
    exchange_id: str,
    status: str,
    quota_window: str,
    models_used: dict[str, str],
    strategies: dict[str, dict],
    alerts: list[dict],
    error: str | None = None,
) -> None:
    payload = {
        "timestamp_utc": storage.utc_iso(now_utc),
        "symbol": symbol,
        "exchange": exchange_id,
        "market_type": "future",
        "schema_version": config.V2_SCHEMA_VERSION,
        "strategy_version": config.STRATEGY_VERSION,
        "status": status,
        "quota_window": quota_window,
        "models_used": models_used,
        "strategies": strategies,
        "model_alerts": alerts,
    }
    if error is not None:
        payload["error"] = error
    storage.write_last_run(payload)


def run_cycle(
    symbol: str = "BTC/USDT:USDT",
    run_def: bool = True,
    run_greed: bool = True,
    exchange_id: str = "binanceusdm",
    now_utc: datetime | None = None,
    http_client: httpx.Client | None = None,
) -> bool:
    """Execute one autonomous trading cycle: resolve open trades -> 3 subagents -> Orchestrator -> Operator.

    Uses a single ledger per strategy (never mutates `config.BASE_DIR` to `output_beta`),
    routes Gemini calls via the 4-tier Daily Organizational Chart, and writes `last_run.json`.
    Returns True if any strategy errored or remained blocked/unchecked (CLI exits 1).
    """
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_ms = int(now.timestamp() * 1000)
    coordinator = QuotaCoordinator()
    paris_hour = now.astimezone(ZoneInfo(config.PEAK_TIMEZONE)).hour
    quota_window = window_for_hour(paris_hour)

    requested = [s for s, wanted in (("defensive", run_def), ("greedy", run_greed)) if wanted]
    positions = {
        s: check_open_positions(
            symbol,
            s,
            candle_fetcher=lambda: data.fetch_futures_ohlcv(
                symbol=symbol,
                timeframe="15m",
                limit=config.RESOLUTION_CANDLES,
                exchange_id=exchange_id,
                now_ms=now_ms,
            ).values.tolist(),
        )
        for s in requested
    }
    strategies_free = [s for s, pos in positions.items() if pos is Position.FREE]
    failed = any(pos.failed for pos in positions.values())

    strategies_summary: dict[str, dict] = {}
    for s, pos in positions.items():
        if pos is Position.OPEN:
            strategies_summary[s] = {"position": "OPEN", "action": "OPEN_POSITION"}
        elif pos.failed:
            strategies_summary[s] = {"position": pos.value.upper(), "action": "BLOCKED"}

    if not strategies_free:
        if not failed:
            console.print("[yellow]All requested strategies have open positions. Skipping AI cycle.[/yellow]")
        _write_heartbeat(
            now, symbol, exchange_id,
            "PARTIAL_ERROR" if failed else "SKIPPED_OPEN_POSITIONS",
            quota_window, {}, strategies_summary, coordinator.daily_plan_summary(now)["alerts"],
        )
        return failed

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        _write_heartbeat(
            now, symbol, exchange_id, "ERROR", quota_window, {}, strategies_summary,
            coordinator.daily_plan_summary(now)["alerts"], error="GEMINI_API_KEY missing",
        )
        typer.secho("Error: GEMINI_API_KEY environment variable is missing. Please set it in your .env file.", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    try:
        df_4h = data.fetch_futures_ohlcv(symbol=symbol, timeframe="4h", limit=config.ANALYSIS_CANDLES, exchange_id=exchange_id, now_ms=now_ms)
        data_4h = calculate_indicators(df_4h, "4h")
        df_15m = data.fetch_futures_ohlcv(symbol=symbol, timeframe="15m", limit=config.ANALYSIS_CANDLES, exchange_id=exchange_id, now_ms=now_ms)
        data_15m = calculate_indicators(df_15m, "15m")
        current_price = data.fetch_futures_ticker_price(symbol=symbol, exchange_id=exchange_id)
        liq_15m = _safe_liquidation_map(symbol, "15m", current_price, df_15m, now_ms, http_client)
        liq_4h = _safe_liquidation_map(symbol, "4h", current_price, df_4h, now_ms, http_client)
    except Exception as e:
        logging.error("Autonomous cycle failed while fetching futures metrics", exc_info=True)
        _write_heartbeat(
            now, symbol, exchange_id, "ERROR", quota_window, {}, strategies_summary,
            coordinator.daily_plan_summary(now)["alerts"], error=str(e),
        )
        typer.secho("\n❌ Error: Could not fetch futures market metrics. Check error.log for details.\n", fg=typer.colors.RED, bold=True)
        raise typer.Exit(code=1)

    models_used: dict[str, str] = {}
    try:
        client = agents.make_client(api_key)

        tech_payload = agents.build_tech_payload(data_4h, data_15m)
        vol_payload = agents.build_vol_payload(data_4h, data_15m)
        liq_payload = agents.build_liquidation_payload(liq_15m, liq_4h)

        # --- Subagent 1: Technical Analyst ---
        with console.status("[bold cyan]Subagent 1 (Technical Analyst) Thinking...[/bold cyan]", spinner="dots"):
            tech_text, tech_model = agents.query_llm_with_quota(
                client, agents.build_skill_technical_prompt(tech_payload), agents.TechnicalSchema,
                "subagent_technical", coordinator, ticker=symbol, now_utc=now,
            )
        if tech_text is None or tech_model is None:
            console.print("[bold red][CRITICAL] All Gemini tiers exhausted/unreachable for Technical Analyst.[/bold red]")
            _write_heartbeat(now, symbol, exchange_id, "ERROR", quota_window, models_used, strategies_summary, coordinator.daily_plan_summary(now)["alerts"], error="subagent_technical_unreachable")
            return True
        models_used["subagent_technical"] = tech_model
        tech_report = _checked_reply(tech_text, agents.TechnicalSchema, "subagent_technical", "Subagent 1 (Technical Analyst)")
        if tech_report is None:
            _write_heartbeat(now, symbol, exchange_id, "ERROR", quota_window, models_used, strategies_summary, coordinator.daily_plan_summary(now)["alerts"], error="subagent_technical_invalid")
            return True
        render_technical_report(tech_report)

        # --- Subagent 2: Volume & Liquidity Analyst ---
        with console.status("[bold cyan]Subagent 2 (Volume & Liquidity) Thinking...[/bold cyan]", spinner="dots"):
            vol_text, vol_model = agents.query_llm_with_quota(
                client, agents.build_skill_volume_prompt(vol_payload), agents.VolumeSchema,
                "subagent_volume", coordinator, ticker=symbol, now_utc=now,
            )
        if vol_text is None or vol_model is None:
            console.print("[bold red][CRITICAL] All Gemini tiers exhausted/unreachable for Volume Analyst.[/bold red]")
            _write_heartbeat(now, symbol, exchange_id, "ERROR", quota_window, models_used, strategies_summary, coordinator.daily_plan_summary(now)["alerts"], error="subagent_volume_unreachable")
            return True
        models_used["subagent_volume"] = vol_model
        vol_report = _checked_reply(vol_text, agents.VolumeSchema, "subagent_volume", "Subagent 2 (Volume & Liquidity)")
        if vol_report is None:
            _write_heartbeat(now, symbol, exchange_id, "ERROR", quota_window, models_used, strategies_summary, coordinator.daily_plan_summary(now)["alerts"], error="subagent_volume_invalid")
            return True
        render_volume_report(vol_report)

        # --- Subagent 3: Liquidation Heatmap Observer (15m & 4h) ---
        with console.status("[bold cyan]Subagent 3 (Liquidation Heatmap Observer) Thinking...[/bold cyan]", spinner="dots"):
            liq_text, liq_model = agents.query_llm_with_quota(
                client, agents.build_skill_liquidation_prompt(liq_payload), agents.LiquidationSchema,
                "subagent_liquidation", coordinator, ticker=symbol, now_utc=now,
            )
        if liq_text is None or liq_model is None:
            console.print("[bold red][CRITICAL] All Gemini tiers exhausted/unreachable for Liquidation Observer.[/bold red]")
            _write_heartbeat(now, symbol, exchange_id, "ERROR", quota_window, models_used, strategies_summary, coordinator.daily_plan_summary(now)["alerts"], error="subagent_liquidation_unreachable")
            return True
        models_used["subagent_liquidation"] = liq_model
        liq_report = _checked_reply(liq_text, agents.LiquidationSchema, "subagent_liquidation", "Subagent 3 (Liquidation Heatmap Observer)")
        if liq_report is None:
            _write_heartbeat(now, symbol, exchange_id, "ERROR", quota_window, models_used, strategies_summary, coordinator.daily_plan_summary(now)["alerts"], error="subagent_liquidation_invalid")
            return True
        render_liquidation_report(liq_report)

        # --- Orchestrator + Operator per free strategy ---
        for strategy in strategies_free:
            label = strategy.capitalize()
            orch_role = f"orchestrator_{strategy}"
            orch_prompt = agents.build_skill_orchestrator_prompt(strategy, tech_report, vol_report, liq_report, current_price)
            with console.status(f"[bold cyan]Orchestrator ({label}) Thinking...[/bold cyan]", spinner="dots"):
                orch_text, orch_model = agents.query_llm_with_quota(
                    client, orch_prompt, agents.OrchestratorSchema, orch_role, coordinator, ticker=symbol, now_utc=now,
                )
            if orch_text is None or orch_model is None:
                failed = True
                strategies_summary[strategy] = {"position": "FREE", "action": "SKIPPED_ERROR"}
                storage.append_decision_record({
                    "timestamp_utc": storage.utc_iso(now), "strategy": strategy, "symbol": symbol,
                    "action": "SKIPPED_ERROR", "verdict": None, "models_used": dict(models_used),
                })
                continue

            strat_models = {**models_used, orch_role: orch_model}
            models_used[orch_role] = orch_model
            orch_report = _checked_reply(orch_text, agents.OrchestratorSchema, orch_role, f"Orchestrator ({label})")
            if orch_report is None:
                failed = True
                strategies_summary[strategy] = {"position": "FREE", "action": "SKIPPED_ERROR"}
                storage.append_decision_record({
                    "timestamp_utc": storage.utc_iso(now), "strategy": strategy, "symbol": symbol,
                    "action": "SKIPPED_ERROR", "verdict": None, "models_used": strat_models,
                })
                continue

            title, border = (f"[{label} Orchestrator Synthesis]", "magenta" if strategy == "defensive" else "yellow")
            render_orchestrator_report(orch_report, title, border)

            analysis_path = storage.log_cycle_v2(
                now_utc=now, strategy=strategy, symbol=symbol, exchange_id=exchange_id, market_type="future",
                data_4h=data_4h, data_15m=data_15m, liq_15m=liq_15m, liq_4h=liq_4h,
                tech_report=tech_report, vol_report=vol_report, liq_report=liq_report,
                orchestrator_report=orch_report, models_used=strat_models, quota_window=quota_window,
            )

            verdict = orch_report.get("final_verdict", "SIT ON HANDS")
            if verdict == "SIT ON HANDS":
                console.print(f"\n[yellow]{label} Verdict: SIT ON HANDS. Bypassing execution.[/yellow]")
                strategies_summary[strategy] = {"position": "FREE", "action": "SIT_ON_HANDS", "verdict": verdict}
                storage.append_decision_record({
                    "timestamp_utc": storage.utc_iso(now), "strategy": strategy, "symbol": symbol,
                    "action": "SIT_ON_HANDS", "verdict": verdict, "models_used": strat_models,
                })
                continue

            threat_level = data_15m["calculated_support"] if verdict == "GO LONG" else data_15m["calculated_resistance"]
            raw_magnet = vol_report.get("magnet_target", "")
            magnet_target = trade_operator.parse_magnet_target(raw_magnet)
            if magnet_target is None:
                magnet_target = data_15m["poc_price"]
                console.print(f"[yellow]Warning: Could not parse Volume Magnet '{raw_magnet}'. Falling back to POC.[/yellow]")

            order = trade_operator.compute_order(verdict, current_price, data_15m["atr_14"], threat_level, magnet_target)
            if order is None or not order.valid:
                if order is not None:
                    _reject_ticket(verdict, current_price, threat_level, magnet_target, order)
                strategies_summary[strategy] = {"position": "FREE", "action": "REJECTED", "verdict": verdict}
                storage.append_decision_record({
                    "timestamp_utc": storage.utc_iso(now), "strategy": strategy, "symbol": symbol,
                    "action": "REJECTED", "verdict": verdict, "rejection_reason": "INVALID_DIRECTION_OR_TARGET",
                    "models_used": strat_models,
                })
                continue

            operator_payload = {
                "verdict": verdict,
                "account_balance_usdt": config.ACCOUNT_BALANCE_USDT,
                "risk_per_trade_percent": config.RISK_PER_TRADE_PERCENT,
                "current_price": current_price,
                "atr_14": data_15m["atr_14"],
                "agent_1_threat_level": threat_level,
                "agent_2_magnet_target": magnet_target,
            }
            operator_report = trade_operator.build_operator_report(current_price, order)
            now_local = storage.local_now(now)
            trade_id = storage.record_id(now, strategy, symbol)
            source = {
                "analysis_file": analysis_path.relative_to(config.BASE_DIR).as_posix() if analysis_path.is_relative_to(config.BASE_DIR) else analysis_path.as_posix(),
                "analysis_run_id": trade_id,
                "models_used": strat_models,
            }

            ticket_data = {**operator_report, "verdict": verdict, "entry_timestamp": now_local.timestamp()}
            render_execution_ticket(ticket_data, strategy)
            storage.write_execution_footprint(now_local, now, strategy, symbol, operator_payload, operator_report, source)

            ledger_entry = {
                "symbol": symbol,
                "status": "OPEN",
                "entry_timestamp": now_local.timestamp(),
                "verdict": verdict,
                **operator_report,
                "schema_version": config.V2_SCHEMA_VERSION,
                "strategy_version": config.STRATEGY_VERSION,
                "exchange": exchange_id,
                "market_type": "future",
                "strategy": strategy,
                "trade_id": trade_id,
                "entry_time_utc": storage.utc_iso(now),
                **source,
            }
            storage.write_ledger(storage.ledger_path(strategy, symbol), ledger_entry)
            strategies_summary[strategy] = {
                "position": "OPEN", "action": "OPENED", "verdict": verdict, "trade_id": trade_id,
            }
            storage.append_decision_record({
                "timestamp_utc": storage.utc_iso(now), "strategy": strategy, "symbol": symbol,
                "action": "OPENED", "verdict": verdict, "trade_id": trade_id,
                "risk_reward_ratio": operator_report["risk_reward_ratio"], "models_used": strat_models,
            })

    except typer.Exit:
        raise
    except genai.errors.APIError as e:
        logging.error("Gemini API Error in run_cycle", exc_info=True)
        _write_heartbeat(now, symbol, exchange_id, "ERROR", quota_window, models_used, strategies_summary, coordinator.daily_plan_summary(now)["alerts"], error=str(e))
        typer.secho("\n❌ Error: AI processing failed. Check error.log for details.\n", fg=typer.colors.RED, bold=True)
        raise typer.Exit(code=1)
    except Exception as e:
        logging.error("Unexpected error in run_cycle", exc_info=True)
        _write_heartbeat(now, symbol, exchange_id, "ERROR", quota_window, models_used, strategies_summary, coordinator.daily_plan_summary(now)["alerts"], error=str(e))
        typer.secho("\n❌ Error: AI processing failed. Check error.log for details.\n", fg=typer.colors.RED, bold=True)
        raise typer.Exit(code=1)

    _write_heartbeat(
        now, symbol, exchange_id,
        "PARTIAL_ERROR" if failed else "OK",
        quota_window, models_used, strategies_summary,
        coordinator.daily_plan_summary(now)["alerts"],
    )
    return failed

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

from btc_cli import agents, config, data, experiment, ledger, liquidation, model_scout, report, storage, trade_operator
from btc_cli.console import (
    console,
    render_execution_ticket,
    render_history_table,
    render_invalid_ticket,
    render_liquidation_report,
    render_manager_report,
    render_orchestrator_report,
    render_status_dashboard,
    render_technical_report,
    render_volume_report,
)
from btc_cli.indicators import calculate_indicators, compute_rvol, evaluate_activity_gate, with_live_price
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
    *,
    exchange_id: str | None = None,
    now_ms: int | None = None,
    tick_fetcher: Callable[[int], list[dict] | None] | None = None,
    funding_fetcher: Callable[[], list[dict]] | None = None,
) -> Position:
    """
    Pre-flight check for open positions using 1m candles, ticks on ambiguous minutes, funding, and 24h TIME_EXIT.
    """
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

    active_exchange = exchange_id or config.EXCHANGE_ID
    effective_now_ms = int(datetime.now(timezone.utc).timestamp() * 1000) if now_ms is None else int(now_ms)
    entry_ms = ledger.trade_entry_ms(trade)
    entry_minute_ms = (entry_ms // 60_000) * 60_000

    try:
        candles_1m = (
            candle_fetcher()
            if candle_fetcher is not None
            else data.fetch_1m_candles_since(symbol, entry_minute_ms, now_ms=effective_now_ms, exchange_id=active_exchange)
        )
    except data.MarketDataError as e:
        logging.error(f"Could not fetch candles to check the open {strategy} trade", exc_info=True)
        console.print(
            f"[bold red]❌ Could not fetch market data to check the open {strategy.upper()} trade ({type(e.__cause__).__name__}). "
            f"It stays open and is checked again next run. Details in error.log.[/bold red]"
        )
        return Position.UNCHECKED

    ambiguous = ledger.ambiguous_minutes(trade, candles_1m)
    ticks_by_minute = {
        m_ts: (tick_fetcher(m_ts) if tick_fetcher is not None else data.fetch_minute_ticks(symbol, m_ts, exchange_id=active_exchange))
        for m_ts in ambiguous
    }
    funding_rates = (
        funding_fetcher()
        if funding_fetcher is not None
        else data.fetch_funding_payments(symbol, entry_ms, effective_now_ms, exchange_id=active_exchange)
    )

    res = ledger.resolve_trade(
        trade,
        candles_1m,
        ticks_by_minute=ticks_by_minute,
        funding_rates=funding_rates,
        now_ms=effective_now_ms,
    )

    if res is not None:
        closed_trade = {
            **ledger.build_closed_trade(trade, res),
            "resolved_at_utc": storage.utc_iso(datetime.now(timezone.utc)),
            "resolved_by_strategy_version": config.STRATEGY_VERSION,
        }
        try:
            storage.move_to_history(ledger_path, history_path, closed_trade)
        except storage.DamagedRecordError as e:
            return _block_on_damaged_record(strategy, "trade history", e)

        console.print(Panel(
            f"[bold]Trade Closed ({strategy.upper()}):[/bold] {res.result} ({res.resolution_method})\n"
            f"[bold]Net PnL:[/bold] ${res.pnl_net:,.2f} ({res.r_multiple:+.2f}R)",
            title="[Position Update]", border_style="cyan", box=box.ROUNDED, expand=False
        ))
        return Position.FREE

    render_execution_ticket(trade, strategy)
    console.print(f"[yellow]Status: Active position detected for {strategy.upper()}. Execution halted until TP/SL resolution.[/yellow]")
    return Position.OPEN


def _reject_ticket(
    final_verdict: str,
    current_price,
    threat_level,
    magnet_target,
    order: trade_operator.OrderCalc,
) -> None:
    """Show and record a rejected ticket."""
    reason = order.rejection_reason or "INVALID_DIRECTION"
    render_invalid_ticket(final_verdict, current_price, threat_level, magnet_target, order.stop_loss, order.take_profit, reason=reason)

    timestamp_str = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    log_entry = (
        f"[{timestamp_str}] ERROR: INVALID TICKET ({reason}) | "
        f"Verdict: {final_verdict} | "
        f"Price: {current_price} | "
        f"Threat: {threat_level} | "
        f"Magnet: {magnet_target} | "
        f"SL: {order.stop_loss} | "
        f"TP: {order.take_profit}\n"
    )
    storage.append_operator_error(log_entry)


# --- Read-Only Information Flows (0 network, 0 Gemini, 0 writes) ---


def run_status_dashboard(symbol: str | None = None, now_utc: datetime | None = None) -> None:
    """Display last check age, active positions, alerts, and Day/Month/Year/Historic P&L."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    last_run = storage.read_last_run()
    open_trades, open_warnings = storage.load_open_trades(symbol)
    histories, hist_warnings = storage.load_trade_histories(symbol)
    quota_summary = QuotaCoordinator().daily_plan_summary(now, read_only=True)
    summary = report.build_status_summary(last_run, open_trades, histories, quota_summary, now)
    render_status_dashboard(summary, [*open_warnings, *hist_warnings])


def run_history(symbol: str | None = None, run_def: bool = True, run_greed: bool = True, limit: int = 20) -> None:
    """Display recent closed trades newest first."""
    histories, warnings = storage.load_trade_histories(symbol)
    for w in warnings:
        console.print(f"[yellow]Warning: {w}[/yellow]")
    selected: list[dict] = []
    if run_def:
        for t in histories.get("defensive", []):
            selected.append({**t, "strategy": t.get("strategy", "defensive")})
    if run_greed:
        for t in histories.get("greedy", []):
            selected.append({**t, "strategy": t.get("strategy", "greedy")})
    epoch_min = datetime.min.replace(tzinfo=timezone.utc)
    selected.sort(key=lambda t: report.trade_close_utc(t) or epoch_min, reverse=True)
    render_history_table(selected, limit)


def run_last(run_def: bool = True, run_greed: bool = True) -> None:
    """Display the latest saved Orchestrator & Subagent reports for the selected strategies."""
    strategies = [s for s, wanted in (("defensive", run_def), ("greedy", run_greed)) if wanted]
    found_any = False
    for strategy in strategies:
        analysis = storage.read_latest_analysis(strategy)
        if analysis is None:
            console.print(f"[dim]No saved analysis found for {strategy.upper()}.[/dim]")
            continue
        found_any = True
        meta = analysis.get("metadata", {})
        ts_utc = meta.get("timestamp_utc") or meta.get("timestamp") or "-"
        models = meta.get("models_used") or {}
        models_str = ", ".join(f"{k}={v}" for k, v in models.items()) if isinstance(models, dict) and models else "-"
        console.print(
            f"\n[bold cyan]{strategy.upper()} Latest Analysis[/bold cyan] "
            f"({meta.get('symbol', '-')} @ {ts_utc}, schema v{storage.schema_version_of(analysis)}, "
            f"strategy {storage.strategy_version_of(analysis)}, window={meta.get('quota_window', '-')})\n"
            f"[dim]Models: {models_str}[/dim]"
        )
        tech = storage.extract_subagent_report(analysis, "technical")
        vol = storage.extract_subagent_report(analysis, "volume_liquidity")
        liq = storage.extract_subagent_report(analysis, "liquidation_heatmap")
        orch = storage.extract_synthesis(analysis)
        if tech:
            render_technical_report(tech)
        if vol:
            render_volume_report(vol)
        if liq:
            render_liquidation_report(liq)
        if orch:
            border = "magenta" if strategy == "defensive" else "yellow"
            render_orchestrator_report(orch, f"[{strategy.capitalize()} Orchestrator Synthesis]", border)
    if not found_any:
        console.print("[yellow]Run `uv run app.py run` to generate the first analysis.[/yellow]")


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
    order = trade_operator.compute_order(
        verdict,
        current_price,
        operator_payload["atr_14"],
        operator_payload["agent_1_threat_level"],
        operator_payload["agent_2_magnet_target"],
        atr_4h=operator_payload.get("atr_4h"),
        equity_usd=operator_payload["account_balance_usdt"],
        risk_pct=operator_payload["risk_per_trade_percent"],
    )

    if order is None or not order.valid:
        reason = order.rejection_reason if order else "UNKNOWN_VERDICT"
        console.print(Panel(f"[bold red]⛔ INVALID TICKET ({reason}): Risk math, costs, or target rejected the trade.[/bold red]", border_style="red", box=box.ROUNDED, expand=False))
        return

    operator_report = trade_operator.build_operator_report(current_price, order)

    # Render Operator Panel using centralized ticket
    ticket_data = {
        "verdict": verdict,
        **operator_report,
        "entry_timestamp": datetime.now().timestamp(),
    }
    render_execution_ticket(ticket_data, "MOCK")


def _checked_reply(text: str, schema: type, agent: str, label: str) -> dict | None:
    """The validated reply, or None after logging the raw text and telling the user."""
    try:
        return agents.parse_reply(text, schema, agent)
    except agents.InvalidReplyError as e:
        logging.error(f"Invalid reply from {e.agent} ({e.reason}). Raw text: {e.raw}")
        console.print(f"[bold red]❌ {label} gave an invalid reply ({e.reason}). Details in error.log.[/bold red]")
        return None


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
            r"Compare them with AI Studio > Rate limits, then update \[gemini_quota] in config.toml."
        )
    else:
        console.print(f"Quota numbers checked {config.LIMITS_CHECKED_ON} ({max(age, 0)} days ago; re-check every {config.LIMITS_RECHECK_DAYS}).")

    gate_age = limits_age_days(config.ACTIVITY_GATE_CHECKED_ON, today)
    if gate_age > config.ACTIVITY_GATE_RECHECK_DAYS:
        warnings.append(
            f"The Activity Gate thresholds were checked {gate_age} days ago ({config.ACTIVITY_GATE_CHECKED_ON}). "
            r"Review \[activity_gate] in config.toml."
        )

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
        "schema_version": config.SCHEMA_VERSION,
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
    exchange_id: str | None = None,
    now_utc: datetime | None = None,
    http_client: httpx.Client | None = None,
) -> bool:
    """Execute one autonomous trading cycle: resolve open trades -> Activity Gate -> 3 subagents -> Orchestrator -> Operator.

    Uses a single ledger per strategy (never mutates `config.BASE_DIR` to `output_beta`),
    routes Gemini calls via the 4-tier Daily Organizational Chart, and writes `last_run.json`.
    Returns True if any strategy errored or remained blocked/unchecked (CLI exits 1).
    """
    active_exchange = exchange_id or config.EXCHANGE_ID
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    now_ms = int(now.timestamp() * 1000)
    # Once per quota day, shortly after Google's reset: find the best models that answer today.
    model_scout.ensure_today(now)
    coordinator = QuotaCoordinator()
    paris_hour = now.astimezone(ZoneInfo(config.PEAK_TIMEZONE)).hour
    quota_window = window_for_hour(paris_hour)

    requested = [s for s, wanted in (("defensive", run_def), ("greedy", run_greed)) if wanted]
    positions = {
        s: check_open_positions(
            symbol,
            s,
            exchange_id=active_exchange,
            now_ms=now_ms,
        )
        for s in requested
    }
    strategies_free = [s for s, pos in positions.items() if pos is Position.FREE]
    failed = any(pos.failed for pos in positions.values())
    exp_active = bool(config.EXPERIMENT_ENABLED)

    strategies_summary: dict[str, dict] = {}
    for s, pos in positions.items():
        if pos is Position.OPEN:
            strategies_summary[s] = {"position": "OPEN", "action": "OPEN_POSITION"}
        elif pos.failed:
            strategies_summary[s] = {"position": pos.value.upper(), "action": "BLOCKED"}

    if not strategies_free and not exp_active:
        if not failed:
            console.print("[yellow]All requested strategies have open positions. Skipping AI cycle.[/yellow]")
        _write_heartbeat(
            now, symbol, active_exchange,
            "PARTIAL_ERROR" if failed else "SKIPPED_OPEN_POSITIONS",
            quota_window, {}, strategies_summary, coordinator.daily_plan_summary(now)["alerts"],
        )
        return failed

    try:
        df_4h = data.fetch_futures_ohlcv(symbol=symbol, timeframe="4h", limit=config.ANALYSIS_CANDLES, exchange_id=active_exchange, now_ms=now_ms)
        data_4h = calculate_indicators(df_4h, "4h")
        df_15m = data.fetch_futures_ohlcv(symbol=symbol, timeframe="15m", limit=config.ANALYSIS_CANDLES, exchange_id=active_exchange, now_ms=now_ms)
        data_15m = calculate_indicators(df_15m, "15m")
        rvol = compute_rvol(df_15m)
        gate = evaluate_activity_gate(data_4h, data_15m, rvol)
        if not gate.passed:
            rvol_str = f"{gate.rvol:.2f}x" if gate.rvol is not None else "n/a"
            console.print(
                f"[yellow]Market Activity Gate skipped cycle ({', '.join(gate.reasons)}): "
                f"RVOL={rvol_str}, 15m ATR={gate.atr15_pct:.2f}%, 4h ATR={gate.atr4h_pct:.2f}%.[/yellow]"
            )
            for s in strategies_free:
                strategies_summary[s] = {"position": "FREE", "action": "GATE_SKIPPED", "reasons": list(gate.reasons)}
                storage.append_decision_record({
                    "timestamp_utc": storage.utc_iso(now),
                    "strategy": s,
                    "symbol": symbol,
                    "action": "GATE_SKIPPED",
                    "verdict": None,
                    "gate_reasons": list(gate.reasons),
                    "rvol": gate.rvol,
                    "atr15_pct": round(gate.atr15_pct, 4),
                    "atr4h_pct": round(gate.atr4h_pct, 4),
                    "models_used": {},
                })
            _write_heartbeat(
                now, symbol, active_exchange,
                "PARTIAL_ERROR" if failed else "GATE_SKIPPED",
                quota_window, {}, strategies_summary, coordinator.daily_plan_summary(now)["alerts"],
            )
            return failed

        current_price = data.fetch_futures_ticker_price(symbol=symbol, exchange_id=active_exchange)
        liq_15m = _safe_liquidation_map(symbol, "15m", current_price, df_15m, now_ms, http_client)
        liq_4h = _safe_liquidation_map(symbol, "4h", current_price, df_4h, now_ms, http_client)
        # Indicators stay on closed candles; price-dependent fields use the live price (strategy 0.4).
        data_4h = with_live_price(data_4h, current_price)
        data_15m = with_live_price(data_15m, current_price)
        targets = trade_operator.candidate_targets(data_4h, data_15m, current_price, liq_15m=liq_15m, liq_4h=liq_4h)
    except Exception as e:
        logging.error("Autonomous cycle failed while fetching futures metrics", exc_info=True)
        _write_heartbeat(
            now, symbol, active_exchange, "ERROR", quota_window, {}, strategies_summary,
            coordinator.daily_plan_summary(now)["alerts"], error=str(e),
        )
        typer.secho("\n❌ Error: Could not fetch futures market metrics. Check error.log for details.\n", fg=typer.colors.RED, bold=True)
        raise typer.Exit(code=1)

    # Target gate (strategy 0.4): if no target on either side clears net R:R, no verdict could become
    # a trade, so the cycle stops here without any Gemini call.
    sides = trade_operator.tradeable_sides(targets)
    if not any(sides.values()):
        best_rr = {
            side: max((c["estimated_net_rr"] for c in targets[side] if c.get("within_reach") and c.get("estimated_net_rr") is not None), default=None)
            for side in ("long", "short")
        }
        console.print(
            f"[yellow]No target clears the minimum net R:R ({config.MIN_RR_NET}) on either side "
            f"(best long {best_rr['long']}, best short {best_rr['short']}). Skipping AI cycle.[/yellow]"
        )
        for s in strategies_free:
            strategies_summary[s] = {"position": "FREE", "action": "NO_FEASIBLE_TARGET"}
            storage.append_decision_record({
                "timestamp_utc": storage.utc_iso(now), "strategy": s, "symbol": symbol,
                "action": "NO_FEASIBLE_TARGET", "verdict": None, "best_net_rr": best_rr, "models_used": {},
            })
        _write_heartbeat(
            now, symbol, active_exchange,
            "PARTIAL_ERROR" if failed else "NO_FEASIBLE_TARGET",
            quota_window, {}, strategies_summary, coordinator.daily_plan_summary(now)["alerts"],
        )
        return failed

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        _write_heartbeat(
            now, symbol, active_exchange, "ERROR", quota_window, {}, strategies_summary,
            coordinator.daily_plan_summary(now)["alerts"], error="GEMINI_API_KEY missing",
        )
        typer.secho("Error: GEMINI_API_KEY environment variable is missing. Please set it in your .env file.", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    models_used: dict[str, str] = {}
    control_models = (
        (config.EXPERIMENT_CONTROL_MODEL, config.EXPERIMENT_CONTROL_FALLBACK_MODEL)
        if exp_active
        else None
    )

    def _call_llm(client_obj, prompt_text: str, schema_cls: type, role_name: str) -> tuple[str | None, str | None]:
        if control_models is not None:
            return agents.query_llm_pinned(
                client_obj, prompt_text, schema_cls, role_name, control_models,
                coordinator, ticker=symbol, now_utc=now,
            )
        return agents.query_llm_with_quota(
            client_obj, prompt_text, schema_cls, role_name, coordinator, ticker=symbol, now_utc=now,
        )

    try:
        client = agents.make_client(api_key)

        tech_payload = agents.build_tech_payload(data_4h, data_15m)
        vol_payload = agents.build_vol_payload(data_4h, data_15m, candidate_targets=targets)
        liq_payload = agents.build_liquidation_payload(liq_15m, liq_4h)

        # --- Subagent 1: Technical Analyst ---
        with console.status("[bold cyan]Subagent 1 (Technical Analyst) Thinking...[/bold cyan]", spinner="dots"):
            tech_text, tech_model = _call_llm(
                client, agents.build_skill_technical_prompt(tech_payload), agents.TechnicalSchema, "subagent_technical",
            )
        if tech_text is None or tech_model is None:
            console.print("[bold red][CRITICAL] All Gemini tiers exhausted/unreachable for Technical Analyst.[/bold red]")
            _write_heartbeat(now, symbol, active_exchange, "ERROR", quota_window, models_used, strategies_summary, coordinator.daily_plan_summary(now)["alerts"], error="subagent_technical_unreachable")
            return True
        models_used["subagent_technical"] = tech_model
        tech_report = _checked_reply(tech_text, agents.TechnicalSchema, "subagent_technical", "Subagent 1 (Technical Analyst)")
        if tech_report is None:
            _write_heartbeat(now, symbol, active_exchange, "ERROR", quota_window, models_used, strategies_summary, coordinator.daily_plan_summary(now)["alerts"], error="subagent_technical_invalid")
            return True
        render_technical_report(tech_report)

        # --- Subagent 2: Volume & Liquidity Analyst ---
        with console.status("[bold cyan]Subagent 2 (Volume & Liquidity) Thinking...[/bold cyan]", spinner="dots"):
            vol_text, vol_model = _call_llm(
                client, agents.build_skill_volume_prompt(vol_payload), agents.VolumeSchema, "subagent_volume",
            )
        if vol_text is None or vol_model is None:
            console.print("[bold red][CRITICAL] All Gemini tiers exhausted/unreachable for Volume Analyst.[/bold red]")
            _write_heartbeat(now, symbol, active_exchange, "ERROR", quota_window, models_used, strategies_summary, coordinator.daily_plan_summary(now)["alerts"], error="subagent_volume_unreachable")
            return True
        models_used["subagent_volume"] = vol_model
        vol_report = _checked_reply(vol_text, agents.VolumeSchema, "subagent_volume", "Subagent 2 (Volume & Liquidity)")
        if vol_report is None:
            _write_heartbeat(now, symbol, active_exchange, "ERROR", quota_window, models_used, strategies_summary, coordinator.daily_plan_summary(now)["alerts"], error="subagent_volume_invalid")
            return True
        render_volume_report(vol_report)

        # --- Subagent 3: Liquidation Heatmap Observer (15m & 4h) ---
        with console.status("[bold cyan]Subagent 3 (Liquidation Heatmap Observer) Thinking...[/bold cyan]", spinner="dots"):
            liq_text, liq_model = _call_llm(
                client, agents.build_skill_liquidation_prompt(liq_payload), agents.LiquidationSchema, "subagent_liquidation",
            )
        if liq_text is None or liq_model is None:
            console.print("[bold red][CRITICAL] All Gemini tiers exhausted/unreachable for Liquidation Observer.[/bold red]")
            _write_heartbeat(now, symbol, active_exchange, "ERROR", quota_window, models_used, strategies_summary, coordinator.daily_plan_summary(now)["alerts"], error="subagent_liquidation_unreachable")
            return True
        models_used["subagent_liquidation"] = liq_model
        liq_report = _checked_reply(liq_text, agents.LiquidationSchema, "subagent_liquidation", "Subagent 3 (Liquidation Heatmap Observer)")
        if liq_report is None:
            _write_heartbeat(now, symbol, active_exchange, "ERROR", quota_window, models_used, strategies_summary, coordinator.daily_plan_summary(now)["alerts"], error="subagent_liquidation_invalid")
            return True
        render_liquidation_report(liq_report)

        # --- Orchestrator + Operator per strategy (arm P runs both strategies when experiment is active) ---
        orch_strategies = ("defensive", "greedy") if exp_active else tuple(strategies_free)
        arm_p_results: dict[str, tuple[dict | None, str | None]] = {}

        for strategy in orch_strategies:
            is_free = strategy in strategies_free
            label = strategy.capitalize()
            orch_role = f"orchestrator_{strategy}"
            orch_prompt = agents.build_skill_orchestrator_prompt(
                strategy, tech_report, vol_report, liq_report, current_price, candidate_targets=targets,
            )
            with console.status(f"[bold cyan]Orchestrator ({label}) Thinking...[/bold cyan]", spinner="dots"):
                orch_text, orch_model = _call_llm(client, orch_prompt, agents.OrchestratorSchema, orch_role)
            if orch_text is None or orch_model is None:
                arm_p_results[strategy] = (None, orch_model)
                if is_free:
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
                arm_p_results[strategy] = (None, orch_model)
                if is_free:
                    failed = True
                    strategies_summary[strategy] = {"position": "FREE", "action": "SKIPPED_ERROR"}
                    storage.append_decision_record({
                        "timestamp_utc": storage.utc_iso(now), "strategy": strategy, "symbol": symbol,
                        "action": "SKIPPED_ERROR", "verdict": None, "models_used": strat_models,
                    })
                continue

            arm_p_results[strategy] = (orch_report, orch_model)
            if not is_free:
                continue

            title, border = (f"[{label} Orchestrator Synthesis]", "magenta" if strategy == "defensive" else "yellow")
            render_orchestrator_report(orch_report, title, border)

            analysis_path = storage.log_cycle_v2(
                now_utc=now, strategy=strategy, symbol=symbol, exchange_id=active_exchange, market_type=config.MARKET_TYPE,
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

            try:
                history = storage.read_history(storage.history_path(strategy, symbol))
            except storage.DamagedRecordError as e:
                _block_on_damaged_record(strategy, "trade history", e)
                failed = True
                strategies_summary[strategy] = {"position": "FREE", "action": "BLOCKED"}
                continue
            equity_usd = trade_operator.current_equity(history)

            threat_level = data_15m["calculated_support"] if verdict == "GO LONG" else data_15m["calculated_resistance"]
            # Strategy 0.4: the target is the closest Python-checked candidate on the chosen side,
            # not the Volume analyst's free-text magnet (kept in the records for reference only).
            chosen = trade_operator.select_target(targets, verdict)
            if chosen is None:
                rejection_reason = "NO_VALID_TARGET_FOR_SIDE"
                console.print(f"[yellow]{label} chose {verdict}, but no target on that side clears net R:R. Rejected.[/yellow]")
                strategies_summary[strategy] = {
                    "position": "FREE", "action": "REJECTED", "verdict": verdict, "rejection_reason": rejection_reason,
                }
                storage.append_decision_record({
                    "timestamp_utc": storage.utc_iso(now), "strategy": strategy, "symbol": symbol,
                    "action": "REJECTED", "verdict": verdict, "rejection_reason": rejection_reason,
                    "models_used": strat_models,
                })
                continue
            magnet_target = float(chosen["price"])

            order = trade_operator.compute_order(
                verdict,
                current_price,
                data_15m["atr_14"],
                threat_level,
                magnet_target,
                atr_4h=data_4h["atr_14"],
                equity_usd=equity_usd,
            )
            if order is None or not order.valid:
                rejection_reason = order.rejection_reason if order and order.rejection_reason else "INVALID_DIRECTION_OR_TARGET"
                if order is not None:
                    _reject_ticket(verdict, current_price, threat_level, magnet_target, order)
                strategies_summary[strategy] = {
                    "position": "FREE", "action": "REJECTED", "verdict": verdict, "rejection_reason": rejection_reason,
                }
                storage.append_decision_record({
                    "timestamp_utc": storage.utc_iso(now), "strategy": strategy, "symbol": symbol,
                    "action": "REJECTED", "verdict": verdict, "rejection_reason": rejection_reason,
                    "models_used": strat_models,
                })
                continue

            operator_payload = {
                "verdict": verdict,
                "account_balance_usdt": equity_usd,
                "risk_per_trade_percent": config.RISK_PER_TRADE_PERCENT,
                "current_price": current_price,
                "atr_14": data_15m["atr_14"],
                "atr_4h": data_4h["atr_14"],
                "agent_1_threat_level": threat_level,
                "target_price": magnet_target,
                "target_label": chosen["label"],
                "volume_magnet_text": vol_report.get("magnet_target"),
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
                "schema_version": config.SCHEMA_VERSION,
                "strategy_version": config.STRATEGY_VERSION,
                "exchange": active_exchange,
                "market_type": config.MARKET_TYPE,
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

        if exp_active:
            experiment.run_experiment_arms(
                client=client,
                coordinator=coordinator,
                now_utc=now,
                symbol=symbol,
                exchange_id=active_exchange,
                current_price=current_price,
                data_4h=data_4h,
                data_15m=data_15m,
                liq_15m=liq_15m,
                liq_4h=liq_4h,
                targets=targets,
                tech_report=tech_report,
                vol_report=vol_report,
                liq_report=liq_report,
                arm_p_results=arm_p_results,
                models_used=models_used,
            )

    except typer.Exit:
        raise
    except genai.errors.APIError as e:
        logging.error("Gemini API Error in run_cycle", exc_info=True)
        _write_heartbeat(now, symbol, active_exchange, "ERROR", quota_window, models_used, strategies_summary, coordinator.daily_plan_summary(now)["alerts"], error=str(e))
        typer.secho("\n❌ Error: AI processing failed. Check error.log for details.\n", fg=typer.colors.RED, bold=True)
        raise typer.Exit(code=1)
    except Exception as e:
        logging.error("Unexpected error in run_cycle", exc_info=True)
        _write_heartbeat(now, symbol, active_exchange, "ERROR", quota_window, models_used, strategies_summary, coordinator.daily_plan_summary(now)["alerts"], error=str(e))
        typer.secho("\n❌ Error: AI processing failed. Check error.log for details.\n", fg=typer.colors.RED, bold=True)
        raise typer.Exit(code=1)

    _write_heartbeat(
        now, symbol, active_exchange,
        "PARTIAL_ERROR" if failed else "OK",
        quota_window, models_used, strategies_summary,
        coordinator.daily_plan_summary(now)["alerts"],
    )
    return failed

"""Pure P&L aggregation and status summary helpers. Pure: no network, disk, or printing."""

from datetime import datetime, timezone
from typing import Any

from btc_cli import config


def _parse_iso_utc(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _parse_epoch_utc(value: Any) -> datetime | None:
    if value is None:
        return None
    try:
        ts = float(value)
    except (TypeError, ValueError):
        return None
    if ts > 1e11:
        ts /= 1000.0
    try:
        return datetime.fromtimestamp(ts, tz=timezone.utc)
    except (OSError, OverflowError, ValueError):
        return None


def trade_close_utc(trade: dict[str, Any]) -> datetime | None:
    """Best UTC timestamp for a closed (or open) trade, preferring resolved/close times."""
    return (
        _parse_iso_utc(trade.get("resolved_at_utc"))
        or _parse_epoch_utc(trade.get("close_timestamp"))
        or _parse_iso_utc(trade.get("entry_time_utc"))
        or _parse_epoch_utc(trade.get("entry_timestamp"))
    )


def trade_open_utc(trade: dict[str, Any]) -> datetime | None:
    """UTC opening timestamp for an active or closed trade."""
    return _parse_iso_utc(trade.get("entry_time_utc")) or _parse_epoch_utc(trade.get("entry_timestamp"))


def trade_pnl_usd(trade: dict[str, Any]) -> float:
    """Net realized PnL in USD (`pnl_net` if present, else `pnl_usd`)."""
    val = trade.get("pnl_net")
    if val is None:
        val = trade.get("pnl_usd", 0.0)
    try:
        return float(val)
    except (TypeError, ValueError):
        return 0.0


def trade_r_multiple(trade: dict[str, Any]) -> float:
    """Realized R-multiple (`r_multiple` if stored, else `pnl / risk_usd`)."""
    if trade.get("r_multiple") is not None:
        try:
            return float(trade["r_multiple"])
        except (TypeError, ValueError):
            pass
    risk = float(trade.get("risk_usd") or config.RISK_USD or 100.0)
    if risk <= 0:
        return 0.0
    return trade_pnl_usd(trade) / risk


def _bucket_stats(trades: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(trades)
    wins = sum(1 for t in trades if t.get("result") == "WIN")
    losses = sum(1 for t in trades if t.get("result") == "LOSS")
    decided = wins + losses
    win_rate = round((wins / decided) * 100.0, 1) if decided > 0 else None
    pnl_usd = round(sum(trade_pnl_usd(t) for t in trades), 2)
    r_total = round(sum(trade_r_multiple(t) for t in trades), 2)
    return {
        "trades": count,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": win_rate,
        "pnl_usd": pnl_usd,
        "r_total": r_total,
    }


def summarize_trades(trades: list[dict[str, Any]], now_utc: datetime) -> dict[str, dict[str, Any]]:
    """Group closed trades into UTC Today, Month, Year, and Historic buckets."""
    now = now_utc.astimezone(timezone.utc)
    today_date = now.date()
    today_trades: list[dict[str, Any]] = []
    month_trades: list[dict[str, Any]] = []
    year_trades: list[dict[str, Any]] = []

    for trade in trades:
        closed_dt = trade_close_utc(trade)
        if closed_dt is None:
            continue
        if closed_dt.year == now.year:
            year_trades.append(trade)
            if closed_dt.month == now.month:
                month_trades.append(trade)
                if closed_dt.date() == today_date:
                    today_trades.append(trade)

    return {
        "today": _bucket_stats(today_trades),
        "month": _bucket_stats(month_trades),
        "year": _bucket_stats(year_trades),
        "historic": _bucket_stats(trades),
    }


def format_elapsed(iso_utc: str | None, now_utc: datetime) -> str:
    """Human-readable elapsed time since `iso_utc`, or 'never' if missing."""
    dt = _parse_iso_utc(iso_utc)
    if dt is None:
        return "never"
    seconds = max(0, int((now_utc.astimezone(timezone.utc) - dt).total_seconds()))
    if seconds < 60:
        return "<1m ago"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes}m ago"
    hours, rem_min = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h {rem_min}m ago"
    days, rem_hours = divmod(hours, 24)
    return f"{days}d {rem_hours}h ago"


def build_status_summary(
    last_run: dict[str, Any] | None,
    open_trades: dict[str, list[dict[str, Any]]],
    histories: dict[str, list[dict[str, Any]]],
    quota_summary: dict[str, Any] | None,
    now_utc: datetime,
) -> dict[str, Any]:
    """Assemble the read-only status dashboard data structure."""
    now = now_utc.astimezone(timezone.utc)
    last_ts = last_run.get("timestamp_utc") if isinstance(last_run, dict) else None

    active_rows: list[dict[str, Any]] = []
    for strategy in ("defensive", "greedy"):
        for trade in open_trades.get(strategy, []):
            opened_dt = trade_open_utc(trade)
            age = format_elapsed(opened_dt.isoformat() if opened_dt else None, now)
            active_rows.append({
                "strategy": strategy,
                "symbol": trade.get("symbol", ""),
                "verdict": trade.get("verdict", ""),
                "entry_price": float(trade.get("entry_price") or 0.0),
                "stop_loss": float(trade.get("stop_loss") or 0.0),
                "take_profit": float(trade.get("take_profit") or 0.0),
                "risk_reward_ratio": float(trade.get("risk_reward_ratio") or 0.0),
                "position_size_usd": float(trade.get("position_size_usd") or 0.0),
                "age": age,
            })

    def_hist = histories.get("defensive", [])
    greed_hist = histories.get("greedy", [])
    combined_hist = [*def_hist, *greed_hist]

    return {
        "now_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "last_check_utc": last_ts,
        "last_check_elapsed": format_elapsed(last_ts, now),
        "last_status": last_run.get("status") if isinstance(last_run, dict) else "NONE",
        "last_symbol": last_run.get("symbol") if isinstance(last_run, dict) else None,
        "last_error": last_run.get("error") if isinstance(last_run, dict) else None,
        "model_alerts": list(last_run.get("model_alerts", [])) if isinstance(last_run, dict) else [],
        "quota": quota_summary,
        "open_trades": active_rows,
        "pnl": {
            "defensive": summarize_trades(def_hist, now),
            "greedy": summarize_trades(greed_hist, now),
            "combined": summarize_trades(combined_hist, now),
        },
    }

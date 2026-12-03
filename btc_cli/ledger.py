"""WIN/LOSS/TIME_EXIT resolution, fees/slippage/funding PnL, and MAE/MFE.

Pure: takes a trade and candles/ticks/funding, returns the resolution. No network, disk, or printing.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from btc_cli import config


@dataclass(frozen=True)
class Exit:
    """Legacy 15m candle exit (retained for compatibility)."""

    result: str  # "WIN" or "LOSS"
    close_timestamp: float  # candle open time, in seconds


@dataclass(frozen=True)
class Resolution:
    """Precise 1m + tick trade resolution with costs, funding, and excursion metrics."""

    result: str  # "WIN" | "LOSS" | "TIME_EXIT" | "UNRESOLVED" | "UNRESOLVED_DATA_GAP"
    close_timestamp: float  # seconds UTC
    exit_price: float
    resolution_method: str  # "1m_candle" | "tick" | "time_exit" | "unresolved" | "data_gap"
    crossing_trade_ts_ms: int | None
    crossing_trade_price: float | None
    mae_pct: float
    mfe_pct: float
    pnl_gross: float
    fees: float
    slippage: float
    funding: float
    pnl_net: float
    r_multiple: float


def _levels(trade: dict) -> tuple[float, float, float, float]:
    """Entry, stop, target and size as floats; raises ValueError on damaged values."""
    return (
        float(trade.get("entry_price", 0)),
        float(trade.get("stop_loss", 0)),
        float(trade.get("take_profit", 0)),
        float(trade.get("position_size_usd", 0)),
    )


def trade_entry_ms(trade: dict) -> int:
    """Trade opening timestamp in integer UTC milliseconds."""
    utc_str = trade.get("entry_time_utc")
    if isinstance(utc_str, str) and utc_str.strip():
        try:
            dt = datetime.fromisoformat(utc_str.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return int(round(dt.timestamp() * 1000))
        except ValueError:
            pass
    ts = float(trade.get("entry_timestamp") or 0.0)
    if ts > 1e11:
        return int(round(ts))
    return int(round(ts * 1000.0))


def find_exit(trade: dict, ohlcv: list[list]) -> Exit | None:
    """Legacy scanner: return the first candle strictly after entry that hits SL or TP."""
    entry_timestamp = trade.get("entry_timestamp")
    verdict = trade.get("verdict", "")
    _, stop_loss, take_profit, _ = _levels(trade)

    for candle in ohlcv:
        ts = candle[0] / 1000.0
        if ts <= entry_timestamp:
            continue

        high = float(candle[2])
        low = float(candle[3])

        if verdict == "GO LONG":
            if low <= stop_loss:
                return Exit("LOSS", ts)
            elif high >= take_profit:
                return Exit("WIN", ts)
        elif verdict == "GO SHORT":
            if high >= stop_loss:
                return Exit("LOSS", ts)
            elif low <= take_profit:
                return Exit("WIN", ts)

    return None


def calculate_pnl(trade: dict, result: str) -> float:
    """Legacy gross PnL in USD without fees/slippage/funding."""
    verdict = trade.get("verdict", "")
    entry_price, stop_loss, take_profit, pos_size_usd = _levels(trade)

    if result == "WIN":
        if verdict == "GO LONG":
            return pos_size_usd * ((take_profit - entry_price) / entry_price)
        return pos_size_usd * ((entry_price - take_profit) / entry_price)
    if verdict == "GO LONG":
        return pos_size_usd * ((stop_loss - entry_price) / entry_price)
    return pos_size_usd * ((entry_price - stop_loss) / entry_price)


def close_trade(trade: dict, exit_: Exit, pnl_usd: float) -> dict:
    """Legacy history record formatter."""
    return {
        **trade,
        "status": "CLOSED",
        "result": exit_.result,
        "pnl_usd": round(pnl_usd, 2),
        "close_timestamp": exit_.close_timestamp,
    }


def _candle_hits(verdict: str, high: float, low: float, stop_loss: float, take_profit: float) -> tuple[bool, bool]:
    if verdict == "GO LONG":
        return low <= stop_loss, high >= take_profit
    if verdict == "GO SHORT":
        return high >= stop_loss, low <= take_profit
    return False, False


def _excursion_from_price(verdict: str, entry_price: float, price: float) -> tuple[float, float]:
    """Return (adverse_pct, favorable_pct) both >= 0 for a given price."""
    if entry_price <= 0:
        return 0.0, 0.0
    if verdict == "GO LONG":
        adv = max(0.0, (entry_price - price) / entry_price * 100.0)
        fav = max(0.0, (price - entry_price) / entry_price * 100.0)
    else:
        adv = max(0.0, (price - entry_price) / entry_price * 100.0)
        fav = max(0.0, (entry_price - price) / entry_price * 100.0)
    return adv, fav


def _dedupe_sort_1m(candles_1m: list[list], min_ts_ms: int) -> list[list]:
    by_ts: dict[int, list] = {}
    for row in candles_1m:
        ts_ms = int(row[0])
        if ts_ms >= min_ts_ms:
            by_ts[ts_ms] = row
    return [by_ts[ts] for ts in sorted(by_ts)]


def ambiguous_minutes(
    trade: dict,
    candles_1m: list[list],
    max_hold_hours: int | None = None,
) -> list[int]:
    """Return sorted 1m open timestamps (ms) that need tick data to resolve unambiguously."""
    verdict = trade.get("verdict", "")
    _, stop_loss, take_profit, _ = _levels(trade)
    entry_ms = trade_entry_ms(trade)
    entry_minute_ms = (entry_ms // 60_000) * 60_000
    hold_hours = config.MAX_HOLD_HOURS if max_hold_hours is None else int(max_hold_hours)
    deadline_ms = entry_ms + hold_hours * 3_600_000

    bars = _dedupe_sort_1m(candles_1m, entry_minute_ms)
    if not bars or int(bars[0][0]) > entry_minute_ms:
        return []

    needed: list[int] = []
    prev_ts: int | None = None
    for row in bars:
        ts_ms = int(row[0])
        if prev_ts is not None and ts_ms - prev_ts != 60_000:
            break
        if ts_ms >= deadline_ms:
            break
        hit_sl, hit_tp = _candle_hits(verdict, float(row[2]), float(row[3]), stop_loss, take_profit)
        if ts_ms == entry_minute_ms:
            if hit_sl or hit_tp:
                needed.append(ts_ms)
        else:
            if hit_sl and hit_tp:
                needed.append(ts_ms)
            elif hit_sl or hit_tp:
                break
        prev_ts = ts_ms
    return needed


def compute_pnl_breakdown(
    trade: dict,
    exit_price: float,
    close_ms: int,
    *,
    funding_rates: list[dict[str, Any]] | None = None,
    fee_rate: float | None = None,
    slippage_bps: float | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Return (pnl_gross, fees, slippage, funding, pnl_net, r_multiple)."""
    verdict = trade.get("verdict", "")
    entry_price, stop_loss, _, pos_size_usd = _levels(trade)
    entry_ms = trade_entry_ms(trade)

    if entry_price > 0:
        if verdict == "GO LONG":
            pnl_gross = pos_size_usd * ((exit_price - entry_price) / entry_price)
        elif verdict == "GO SHORT":
            pnl_gross = pos_size_usd * ((entry_price - exit_price) / entry_price)
        else:
            pnl_gross = 0.0
    else:
        pnl_gross = 0.0

    fee = config.FEE_RATE if fee_rate is None else float(fee_rate)
    slip = config.SLIPPAGE_BPS if slippage_bps is None else float(slippage_bps)
    fees = pos_size_usd * 2.0 * fee
    slippage = pos_size_usd * 2.0 * (slip / 10_000.0)

    funding = 0.0
    sign = -1.0 if verdict == "GO LONG" else 1.0
    for event in funding_rates or ():
        ts_ms = int(event.get("timestamp") or 0)
        if entry_ms < ts_ms <= close_ms:
            rate = float(event.get("fundingRate") or 0.0)
            funding += sign * pos_size_usd * rate

    pnl_net = pnl_gross - fees - slippage + funding

    raw_risk = trade.get("risk_usd")
    if raw_risk is not None and float(raw_risk) > 0:
        risk_usd = float(raw_risk)
    elif entry_price > 0 and abs(entry_price - stop_loss) > 0:
        risk_usd = pos_size_usd * abs(entry_price - stop_loss) / entry_price
    else:
        risk_usd = float(config.RISK_USD)

    r_multiple = (pnl_net / risk_usd) if risk_usd > 0 else 0.0
    return (
        round(pnl_gross, 4),
        round(fees, 4),
        round(slippage, 4),
        round(funding, 4),
        round(pnl_net, 4),
        round(r_multiple, 4),
    )


def _zero_resolution(
    result: str,
    close_ms: int,
    entry_price: float,
    method: str,
    mae_pct: float,
    mfe_pct: float,
) -> Resolution:
    return Resolution(
        result=result,
        close_timestamp=close_ms / 1000.0,
        exit_price=entry_price,
        resolution_method=method,
        crossing_trade_ts_ms=None,
        crossing_trade_price=None,
        mae_pct=round(mae_pct, 4),
        mfe_pct=round(mfe_pct, 4),
        pnl_gross=0.0,
        fees=0.0,
        slippage=0.0,
        funding=0.0,
        pnl_net=0.0,
        r_multiple=0.0,
    )


def _final_resolution(
    trade: dict,
    result: str,
    close_ms: int,
    exit_price: float,
    method: str,
    mae_pct: float,
    mfe_pct: float,
    *,
    crossing_ts_ms: int | None = None,
    crossing_price: float | None = None,
    funding_rates: list[dict[str, Any]] | None = None,
    fee_rate: float | None = None,
    slippage_bps: float | None = None,
) -> Resolution:
    pnl_gross, fees, slippage, funding, pnl_net, r_mult = compute_pnl_breakdown(
        trade,
        exit_price,
        close_ms,
        funding_rates=funding_rates,
        fee_rate=fee_rate,
        slippage_bps=slippage_bps,
    )
    return Resolution(
        result=result,
        close_timestamp=close_ms / 1000.0,
        exit_price=exit_price,
        resolution_method=method,
        crossing_trade_ts_ms=crossing_ts_ms,
        crossing_trade_price=crossing_price,
        mae_pct=round(mae_pct, 4),
        mfe_pct=round(mfe_pct, 4),
        pnl_gross=pnl_gross,
        fees=fees,
        slippage=slippage,
        funding=funding,
        pnl_net=pnl_net,
        r_multiple=r_mult,
    )


def _scan_ticks_for_crossing(
    ticks: list[dict[str, Any]],
    verdict: str,
    min_ts_ms: int,
    max_ts_exclusive_ms: int,
    entry_price: float,
    stop_loss: float,
    take_profit: float,
    mae_pct: float,
    mfe_pct: float,
) -> tuple[str | None, int | None, float | None, float, float]:
    filtered = [
        t for t in ticks
        if min_ts_ms <= int(t["timestamp"]) < max_ts_exclusive_ms
    ]
    filtered.sort(key=lambda t: (int(t["timestamp"]), str(t.get("id", ""))))
    for tick in filtered:
        t_ms = int(tick["timestamp"])
        price = float(tick["price"])
        adv, fav = _excursion_from_price(verdict, entry_price, price)
        mae_pct = max(mae_pct, adv)
        mfe_pct = max(mfe_pct, fav)
        if verdict == "GO LONG":
            if price <= stop_loss:
                return "LOSS", t_ms, price, mae_pct, mfe_pct
            if price >= take_profit:
                return "WIN", t_ms, price, mae_pct, mfe_pct
        elif verdict == "GO SHORT":
            if price >= stop_loss:
                return "LOSS", t_ms, price, mae_pct, mfe_pct
            if price <= take_profit:
                return "WIN", t_ms, price, mae_pct, mfe_pct
    return None, None, None, mae_pct, mfe_pct


def resolve_trade(
    trade: dict,
    candles_1m: list[list],
    *,
    ticks_by_minute: dict[int, list[dict[str, Any]] | None] | None = None,
    funding_rates: list[dict[str, Any]] | None = None,
    now_ms: int | None = None,
    fee_rate: float | None = None,
    slippage_bps: float | None = None,
    max_hold_hours: int | None = None,
) -> Resolution | None:
    """Resolve an open trade across 1m candles + ticks with funding and 24h TIME_EXIT."""
    verdict = trade.get("verdict", "")
    entry_price, stop_loss, take_profit, _ = _levels(trade)
    entry_ms = trade_entry_ms(trade)
    entry_minute_ms = (entry_ms // 60_000) * 60_000
    hold_hours = config.MAX_HOLD_HOURS if max_hold_hours is None else int(max_hold_hours)
    deadline_ms = entry_ms + hold_hours * 3_600_000
    stale_cutoff_ms = 24 * 3_600_000

    bars = _dedupe_sort_1m(candles_1m, entry_minute_ms)
    if not bars:
        if now_ms is not None and now_ms - entry_minute_ms >= stale_cutoff_ms:
            return _zero_resolution("UNRESOLVED_DATA_GAP", now_ms, entry_price, "data_gap", 0.0, 0.0)
        return None

    effective_now_ms = int(now_ms) if now_ms is not None else int(bars[-1][0]) + 60_000
    if int(bars[0][0]) > entry_minute_ms:
        return _zero_resolution("UNRESOLVED_DATA_GAP", effective_now_ms, entry_price, "data_gap", 0.0, 0.0)

    mae_pct = 0.0
    mfe_pct = 0.0
    prev_ts_ms: int | None = None
    prev_close = entry_price

    for row in bars:
        ts_ms = int(row[0])
        if prev_ts_ms is not None and ts_ms - prev_ts_ms != 60_000:
            return _zero_resolution("UNRESOLVED_DATA_GAP", ts_ms, entry_price, "data_gap", mae_pct, mfe_pct)

        if ts_ms >= deadline_ms:
            return _final_resolution(
                trade,
                "TIME_EXIT",
                deadline_ms,
                prev_close,
                "time_exit",
                mae_pct,
                mfe_pct,
                funding_rates=funding_rates,
                fee_rate=fee_rate,
                slippage_bps=slippage_bps,
            )

        high = float(row[2])
        low = float(row[3])
        close = float(row[4])
        hit_sl, hit_tp = _candle_hits(verdict, high, low, stop_loss, take_profit)

        if ts_ms == entry_minute_ms:
            if hit_sl or hit_tp:
                minute_ticks = ticks_by_minute.get(ts_ms) if ticks_by_minute is not None else None
                if minute_ticks is not None:
                    res, c_ts, c_px, mae_pct, mfe_pct = _scan_ticks_for_crossing(
                        minute_ticks,
                        verdict,
                        entry_ms,
                        ts_ms + 60_000,
                        entry_price,
                        stop_loss,
                        take_profit,
                        mae_pct,
                        mfe_pct,
                    )
                    if res is not None:
                        exit_px = stop_loss if res == "LOSS" else take_profit
                        return _final_resolution(
                            trade,
                            res,
                            c_ts or ts_ms,
                            exit_px,
                            "tick",
                            mae_pct,
                            mfe_pct,
                            crossing_ts_ms=c_ts,
                            crossing_price=c_px,
                            funding_rates=funding_rates,
                            fee_rate=fee_rate,
                            slippage_bps=slippage_bps,
                        )
                else:
                    if effective_now_ms - ts_ms >= stale_cutoff_ms:
                        return _zero_resolution("UNRESOLVED", effective_now_ms, entry_price, "unresolved", mae_pct, mfe_pct)
                    return None
        else:
            adv_hi, fav_hi = _excursion_from_price(verdict, entry_price, high)
            adv_lo, fav_lo = _excursion_from_price(verdict, entry_price, low)
            mae_pct = max(mae_pct, adv_hi, adv_lo)
            mfe_pct = max(mfe_pct, fav_hi, fav_lo)

            if hit_sl and hit_tp:
                minute_ticks = ticks_by_minute.get(ts_ms) if ticks_by_minute else None
                if minute_ticks:
                    res, c_ts, c_px, mae_pct, mfe_pct = _scan_ticks_for_crossing(
                        minute_ticks,
                        verdict,
                        ts_ms,
                        ts_ms + 60_000,
                        entry_price,
                        stop_loss,
                        take_profit,
                        mae_pct,
                        mfe_pct,
                    )
                    if res is not None:
                        exit_px = stop_loss if res == "LOSS" else take_profit
                        return _final_resolution(
                            trade,
                            res,
                            c_ts or ts_ms,
                            exit_px,
                            "tick",
                            mae_pct,
                            mfe_pct,
                            crossing_ts_ms=c_ts,
                            crossing_price=c_px,
                            funding_rates=funding_rates,
                            fee_rate=fee_rate,
                            slippage_bps=slippage_bps,
                        )
                if effective_now_ms - ts_ms >= stale_cutoff_ms:
                    return _zero_resolution("UNRESOLVED", effective_now_ms, entry_price, "unresolved", mae_pct, mfe_pct)
                return None

            if hit_sl:
                return _final_resolution(
                    trade,
                    "LOSS",
                    ts_ms,
                    stop_loss,
                    "1m_candle",
                    mae_pct,
                    mfe_pct,
                    funding_rates=funding_rates,
                    fee_rate=fee_rate,
                    slippage_bps=slippage_bps,
                )

            if hit_tp:
                return _final_resolution(
                    trade,
                    "WIN",
                    ts_ms,
                    take_profit,
                    "1m_candle",
                    mae_pct,
                    mfe_pct,
                    funding_rates=funding_rates,
                    fee_rate=fee_rate,
                    slippage_bps=slippage_bps,
                )

        prev_ts_ms = ts_ms
        prev_close = close

    if now_ms is not None and now_ms >= deadline_ms:
        last_close_ms = int(bars[-1][0]) + 60_000
        if last_close_ms >= deadline_ms - 60_000:
            return _final_resolution(
                trade,
                "TIME_EXIT",
                deadline_ms,
                float(bars[-1][4]),
                "time_exit",
                mae_pct,
                mfe_pct,
                funding_rates=funding_rates,
                fee_rate=fee_rate,
                slippage_bps=slippage_bps,
            )
        return _zero_resolution("UNRESOLVED_DATA_GAP", now_ms, entry_price, "data_gap", mae_pct, mfe_pct)

    return None


def build_closed_trade(trade: dict, res: Resolution) -> dict:
    """Build the history record from an open trade and its v2 Resolution."""
    closed = {
        **trade,
        "status": "CLOSED",
        "result": res.result,
        "pnl_usd": round(res.pnl_net, 2),
        "pnl_gross": res.pnl_gross,
        "fees": res.fees,
        "slippage": res.slippage,
        "funding": res.funding,
        "pnl_net": res.pnl_net,
        "r_multiple": res.r_multiple,
        "exit_price": res.exit_price,
        "close_timestamp": res.close_timestamp,
        "resolution_method": res.resolution_method,
        "mae_pct": res.mae_pct,
        "mfe_pct": res.mfe_pct,
    }
    if res.crossing_trade_ts_ms is not None:
        closed["crossing_trade_ts_ms"] = res.crossing_trade_ts_ms
    if res.crossing_trade_price is not None:
        closed["crossing_trade_price"] = res.crossing_trade_price
    return closed

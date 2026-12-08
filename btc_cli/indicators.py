"""Technical indicators, ATR-binned Volume Profile, seasonal RVOL, and Activity Gate.

Pure: no network, no disk, no printing.
"""

from dataclasses import dataclass
from datetime import timedelta
import statistics

import pandas as pd
import pandas_ta as ta

from btc_cli import config


@dataclass(frozen=True)
class GateResult:
    """Outcome of the pre-AI market Activity Gate check."""

    passed: bool
    reasons: tuple[str, ...]
    rvol: float | None
    atr15_pct: float
    atr4h_pct: float


def compute_volume_profile(
    df: pd.DataFrame,
    atr_14: float,
    value_area_share: float | None = None,
    bin_atr_mult: float | None = None,
) -> tuple[float, float, float]:
    """Compute (poc_price, val, vah) using ATR-scaled bins, range distribution, and contiguous VA expansion."""
    if df.empty:
        raise ValueError("Cannot compute volume profile on empty DataFrame.")

    low_min = float(df["low"].min())
    high_max = float(df["high"].max())
    if high_max <= low_min:
        return low_min, low_min, high_max

    mult = config.VP_ATR_BIN_MULT if bin_atr_mult is None else float(bin_atr_mult)
    share = config.VALUE_AREA_SHARE if value_area_share is None else float(value_area_share)

    raw_step = float(atr_14) * mult if atr_14 and atr_14 > 0 else 0.0
    if raw_step > 0:
        n_bins = int(round((high_max - low_min) / raw_step))
        n_bins = max(10, min(400, n_bins))
    else:
        n_bins = max(10, int(config.VOLUME_PROFILE_BINS))

    span = high_max - low_min
    width = span / n_bins
    edges = [low_min + i * width for i in range(n_bins + 1)]
    edges[-1] = high_max
    bin_vols = [0.0] * n_bins

    lows = df["low"].astype(float).tolist()
    highs = df["high"].astype(float).tolist()
    vols = df["volume"].astype(float).tolist()

    for lo_p, hi_p, vol in zip(lows, highs, vols):
        if vol <= 0:
            continue
        if hi_p <= lo_p:
            idx = min(n_bins - 1, max(0, int((lo_p - low_min) / width)))
            bin_vols[idx] += vol
            continue

        start_idx = min(n_bins - 1, max(0, int((lo_p - low_min) / width)))
        end_idx = min(n_bins - 1, max(0, int((hi_p - low_min) / width)))
        candle_span = hi_p - lo_p
        for idx in range(start_idx, end_idx + 1):
            overlap = min(hi_p, edges[idx + 1]) - max(lo_p, edges[idx])
            if overlap > 0:
                bin_vols[idx] += vol * (overlap / candle_span)

    total_volume = sum(bin_vols)
    if total_volume <= 0:
        mid = 0.5 * (low_min + high_max)
        return mid, low_min, high_max

    poc_idx = max(range(n_bins), key=lambda i: bin_vols[i])
    poc_price = 0.5 * (edges[poc_idx] + edges[poc_idx + 1])

    # Grow Value Area contiguously outward from POC until accumulated volume >= target share.
    target_volume = total_volume * share
    lo_idx = poc_idx
    hi_idx = poc_idx
    acc = bin_vols[poc_idx]

    while acc < target_volume and (lo_idx > 0 or hi_idx < n_bins - 1):
        left_vol = bin_vols[lo_idx - 1] if lo_idx > 0 else -1.0
        right_vol = bin_vols[hi_idx + 1] if hi_idx < n_bins - 1 else -1.0
        if left_vol >= right_vol and lo_idx > 0:
            lo_idx -= 1
            acc += left_vol
        elif hi_idx < n_bins - 1:
            hi_idx += 1
            acc += right_vol
        else:
            break

    val = float(edges[lo_idx])
    vah = float(edges[hi_idx + 1])
    return poc_price, val, vah


def calculate_indicators(df: pd.DataFrame, timeframe: str) -> dict:
    """Calculate technical indicators, ATR-binned Volume Profile, and return raw float values."""
    work = df.copy()
    work['EMA_34'] = ta.ema(work['close'], length=34)
    work['EMA_89'] = ta.ema(work['close'], length=89)
    work['EMA_144'] = ta.ema(work['close'], length=144)

    work['RSI_13'] = ta.rsi(work['close'], length=13)
    work['RSI_47'] = ta.rsi(work['close'], length=47)
    work['RSI_Delta'] = work['RSI_13'] - work['RSI_47']

    work['VMA_20'] = ta.sma(work['volume'], length=20)
    work['ATR_14'] = ta.atr(work['high'], work['low'], work['close'], length=14)

    work['swing_high'] = work['high'].rolling(config.SWING_LOOKBACK).max()
    work['swing_low'] = work['low'].rolling(config.SWING_LOOKBACK).min()

    last_row = work.iloc[-1]
    if (
        pd.isna(last_row['EMA_144'])
        or pd.isna(last_row['RSI_13'])
        or pd.isna(last_row['RSI_47'])
        or pd.isna(last_row['VMA_20'])
        or pd.isna(last_row['ATR_14'])
        or pd.isna(last_row['swing_high'])
        or pd.isna(last_row['swing_low'])
    ):
        raise ValueError(
            f"Insufficient candle data fetched to calculate required technical and volume metrics for {timeframe} timeframe."
        )

    current_price = float(last_row['close'])
    ema_144 = float(last_row['EMA_144'])
    atr_14 = float(last_row['ATR_14'])

    # The profile only looks at the recent window that matters for a <= 24h trade (strategy 0.4).
    lookback = config.VP_LOOKBACK.get(timeframe)
    profile_df = work.tail(lookback) if lookback else work
    poc_price, val, vah = compute_volume_profile(profile_df, atr_14)

    result = {
        'price': current_price,
        'calculated_resistance': float(last_row['swing_high']),
        'calculated_support': float(last_row['swing_low']),
        'volume': float(last_row['volume']),
        'vma_20': float(last_row['VMA_20']),
        'poc_price': float(poc_price),
        'ema_34': float(last_row['EMA_34']),
        'ema_89': float(last_row['EMA_89']),
        'ema_144': ema_144,
        'rsi_13': float(last_row['RSI_13']),
        'rsi_47': float(last_row['RSI_47']),
        'rsi_delta': float(last_row['RSI_Delta']),
        'atr_14': atr_14,
        'vah': float(vah),
        'val': float(val),
    }
    result.update(_price_relations(current_price, ema_144, float(poc_price), float(val), float(vah)))
    return result


def _price_relations(price: float, ema_144: float, poc: float, val: float, vah: float) -> dict:
    """The fields that depend on where price is now: distance to EMA 144 and POC, and Value Area status."""
    if price > vah:
        status = "BREAKING_ABOVE_VAH"
    elif price < val:
        status = "BREAKING_BELOW_VAL"
    else:
        status = "INSIDE_VALUE"
    return {
        'dist_144_percent': float((price - ema_144) / ema_144 * 100.0),
        'dist_poc_percent': float((price - poc) / poc * 100.0) if poc else 0.0,
        'va_status': status,
    }


def with_live_price(data: dict, live_price: float) -> dict:
    """A copy of `data` whose price-dependent fields use the live price instead of the last closed candle.

    Indicators (EMA, RSI, ATR, swing levels, Volume Profile) stay on closed candles; only `price`,
    `dist_144_percent`, `dist_poc_percent` and `va_status` move. The closed close is kept as
    `closed_candle_price`. Without this, a 4h reading can be up to 4 hours old (strategy 0.4).
    """
    if not live_price or live_price <= 0:
        return dict(data)
    out = dict(data)
    out['closed_candle_price'] = data['price']
    out['price'] = float(live_price)
    out.update(_price_relations(float(live_price), data['ema_144'], data['poc_price'], data['val'], data['vah']))
    return out


def compute_rvol(df_15m: pd.DataFrame, lookback_days: int | None = None) -> float | None:
    """Seasonal 1h RVOL: last 4 closed 15m bars vs median same UTC clock-hour over previous N days.

    Returns None when fewer than 3 complete historical same-hour samples exist.
    """
    if df_15m.empty or len(df_15m) < 8 or "timestamp" not in df_15m.columns or "volume" not in df_15m.columns:
        return None

    days = config.ACTIVITY_GATE_RVOL_LOOKBACK_DAYS if lookback_days is None else int(lookback_days)
    recent = df_15m.iloc[-4:]
    current_vol = float(recent["volume"].astype(float).sum())
    if current_vol < 0:
        return None

    ts_utc = pd.to_datetime(df_15m["timestamp"].astype("int64"), unit="ms", utc=True)
    target_ts = ts_utc.iloc[-4]
    target_hour = int(target_ts.hour)
    min_ts = target_ts - timedelta(days=days)

    hist = df_15m.iloc[:-4]
    hist_ts = ts_utc.iloc[:-4]
    mask = (hist_ts.dt.hour == target_hour) & (hist_ts >= min_ts)
    if not bool(mask.any()):
        return None

    selected = hist.loc[mask, ["volume"]].copy()
    selected["utc_date"] = hist_ts.loc[mask].dt.date
    grouped = selected.groupby("utc_date")["volume"].agg(["sum", "count"])
    complete_vols = [float(row["sum"]) for _, row in grouped.iterrows() if int(row["count"]) == 4]

    if len(complete_vols) < 3:
        return None

    median_vol = statistics.median(complete_vols)
    if median_vol <= 0:
        return None
    return float(current_vol / median_vol)


def evaluate_activity_gate(data_4h: dict, data_15m: dict, rvol: float | None = None) -> GateResult:
    """Check whether market volume and volatility meet minimum thresholds before invoking Gemini."""
    price_15m = float(data_15m["price"])
    price_4h = float(data_4h["price"])
    atr15_pct = (float(data_15m["atr_14"]) / price_15m) * 100.0 if price_15m > 0 else 0.0
    atr4h_pct = (float(data_4h["atr_14"]) / price_4h) * 100.0 if price_4h > 0 else 0.0

    if not config.ACTIVITY_GATE_ENABLED:
        return GateResult(passed=True, reasons=(), rvol=rvol, atr15_pct=atr15_pct, atr4h_pct=atr4h_pct)

    reasons: list[str] = []
    if rvol is not None and rvol < config.ACTIVITY_GATE_RVOL_MIN:
        reasons.append("LOW_VOLUME")
    if atr15_pct < config.ACTIVITY_GATE_ATR15_MIN_PCT:
        reasons.append("LOW_VOLATILITY_15M")
    if atr4h_pct < config.ACTIVITY_GATE_ATR4H_MIN_PCT:
        reasons.append("LOW_VOLATILITY_4H")

    return GateResult(
        passed=not reasons,
        reasons=tuple(reasons),
        rvol=rvol,
        atr15_pct=atr15_pct,
        atr4h_pct=atr4h_pct,
    )

"""Unit tests for btc_cli.indicators (ATR Volume Profile, raw precision, RVOL, Activity Gate)."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from btc_cli import config
from btc_cli.indicators import calculate_indicators, compute_rvol, compute_volume_profile, evaluate_activity_gate, with_live_price


def _make_ohlcv_df(count: int = 200, base_price: float = 0.12, step: float = 0.0005, base_vol: float = 1000.0) -> pd.DataFrame:
    start = datetime(2026, 10, 1, 0, 0, tzinfo=timezone.utc)
    rows = []
    price = base_price
    for i in range(count):
        ts_ms = int((start + timedelta(minutes=15 * i)).timestamp() * 1000)
        o = price
        c = price + (step if i % 2 == 0 else -step * 0.4)
        h = max(o, c) + step * 0.8
        l = min(o, c) - step * 0.8
        vol = base_vol * (1.0 + (i % 5) * 0.2)
        rows.append([ts_ms, o, h, l, c, vol])
        price = c
    return pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])


def test_atr_volume_profile_distributes_range_volume_and_grows_contiguously():
    # Two price zones with big low-to-high range at $100-$102 vs thin spike at $120
    rows = [
        [1, 100.0, 102.0, 100.0, 101.0, 1000.0],
        [2, 101.0, 103.0, 100.5, 102.0, 1200.0],
        [3, 102.0, 104.0, 101.0, 103.0, 900.0],
        [4, 118.0, 120.0, 117.0, 119.0, 100.0],
    ]
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    poc, val, vah = compute_volume_profile(df, atr_14=2.0, value_area_share=0.70, bin_atr_mult=0.25)

    assert 100.0 <= val <= poc <= vah <= 120.0
    # Majority of volume sits between 100 and 104 -> VA stays anchored near bottom cluster
    assert vah < 110.0


def test_low_priced_asset_retains_full_precision_without_two_decimal_rounding():
    df = _make_ohlcv_df(count=200, base_price=0.123456, step=0.0005)
    metrics = calculate_indicators(df, "15m")

    assert metrics["atr_14"] > 0.0
    assert metrics["atr_14"] < 0.01  # previously rounded to 0.00!
    assert metrics["poc_price"] != round(metrics["poc_price"], 2)
    assert metrics["vah"] > metrics["val"]


def test_compute_rvol_compares_to_same_utc_hour_median_and_requires_history():
    # Insufficient history (< 3 same-hour samples) returns None
    short_df = _make_ohlcv_df(count=96)
    assert compute_rvol(short_df) is None

    # Build 10 full days of 15m candles; target hour (last 4 bars) has 2.0x normal hour volume
    start = datetime(2026, 9, 20, 12, 0, tzinfo=timezone.utc)
    rows = []
    total_bars = 10 * 96 + 4  # ends at day 10 12:45Z so last 4 bars = 12:00..12:45 UTC
    for i in range(total_bars):
        ts = start + timedelta(minutes=15 * i)
        vol = 200.0 if i >= total_bars - 4 else 100.0
        rows.append([int(ts.timestamp() * 1000), 100.0, 101.0, 99.0, 100.5, vol])
    df_10d = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])

    rvol = compute_rvol(df_10d, lookback_days=20)
    assert rvol == pytest.approx(2.0)


def test_evaluate_activity_gate_checks_rvol_and_volatility_thresholds(monkeypatch):
    monkeypatch.setattr(config, "ACTIVITY_GATE_ENABLED", True)
    d4h = {"price": 70000.0, "atr_14": 700.0}   # 1.0% >= 0.60%
    d15 = {"price": 70000.0, "atr_14": 140.0}   # 0.20% >= 0.15%

    ok = evaluate_activity_gate(d4h, d15, rvol=0.8)
    assert ok.passed is True and ok.reasons == ()

    # Missing RVOL (None) does not block on LOW_VOLUME
    ok_no_rvol = evaluate_activity_gate(d4h, d15, rvol=None)
    assert ok_no_rvol.passed is True

    # Trigger all 3 reasons simultaneously
    bad = evaluate_activity_gate(
        {"price": 70000.0, "atr_14": 300.0},   # 0.43% < 0.60%
        {"price": 70000.0, "atr_14": 70.0},    # 0.10% < 0.15%
        rvol=0.3,
    )
    assert bad.passed is False
    assert bad.reasons == ("LOW_VOLUME", "LOW_VOLATILITY_15M", "LOW_VOLATILITY_4H")

    # Disabled gate passes everything
    monkeypatch.setattr(config, "ACTIVITY_GATE_ENABLED", False)
    assert evaluate_activity_gate({"price": 70000.0, "atr_14": 10.0}, {"price": 70000.0, "atr_14": 1.0}, rvol=0.1).passed is True


def test_with_live_price_moves_only_the_price_dependent_fields():
    closed = {
        "price": 50589.7, "ema_144": 62961.5, "poc_price": 54000.0, "val": 50621.45, "vah": 56000.0,
        "rsi_13": 28.3, "atr_14": 1917.2, "va_status": "BREAKING_BELOW_VAL",
        "dist_144_percent": -19.65, "dist_poc_percent": -6.3,
    }
    live = with_live_price(closed, 51640.2)

    assert live["price"] == 51640.2
    assert live["closed_candle_price"] == 50589.7
    assert live["va_status"] == "INSIDE_VALUE"  # the closed 4h candle said BREAKING_BELOW_VAL
    assert live["dist_144_percent"] == pytest.approx((51640.2 - 62961.5) / 62961.5 * 100)
    assert live["rsi_13"] == 28.3 and live["atr_14"] == 1917.2  # indicators stay on closed candles
    assert closed["price"] == 50589.7  # input not mutated


def test_volume_profile_only_uses_the_configured_recent_window(monkeypatch):
    # 400 old candles trading near 0.30, then 200 recent ones near 0.12: with a 200-candle window the
    # POC must sit in the recent range, not the old one.
    old = _make_ohlcv_df(count=400, base_price=0.30, step=0.0001, base_vol=5000.0)
    recent = _make_ohlcv_df(count=200, base_price=0.12, step=0.0001)
    recent["timestamp"] = recent["timestamp"] + int(old["timestamp"].iloc[-1]) + 900_000
    df = pd.concat([old, recent], ignore_index=True)

    monkeypatch.setitem(config.VP_LOOKBACK, "15m", 200)
    windowed = calculate_indicators(df, "15m")
    monkeypatch.setitem(config.VP_LOOKBACK, "15m", 10_000)
    full = calculate_indicators(df, "15m")

    assert windowed["poc_price"] < 0.2
    assert full["poc_price"] > 0.2

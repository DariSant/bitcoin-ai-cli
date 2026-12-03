"""Unit tests for the pure liquidation cluster engine (btc_cli.liquidation)."""

import pandas as pd
import pytest

from btc_cli.liquidation import compute_liquidation_map


def _make_ohlcv(rows: list[tuple[int, float, float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])


def _make_oi(rows: list[tuple[int, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"timestamp": ts, "sumOpenInterestValue": oi, "sumOpenInterest": oi / 50_000.0} for ts, oi in rows]
    )


def _make_ratio(rows: list[tuple[int, float]], col: str) -> pd.DataFrame:
    return pd.DataFrame([{"timestamp": ts, col: val} for ts, val in rows])


def test_projects_and_ranks_closest_clusters_above_and_below():
    # Single positive OI expansion at bar 1 around entry ~50,000, bar 2 stays flat inside [49,950, 50,050]
    ohlcv = _make_ohlcv([
        (1000, 50000.0, 50050.0, 49950.0, 50000.0, 100.0),
        (2000, 50000.0, 50050.0, 49950.0, 50000.0, 120.0),
        (3000, 50000.0, 50040.0, 49960.0, 50000.0, 90.0),
    ])
    oi = _make_oi([(1000, 1_000_000_000.0), (2000, 1_050_000_000.0), (3000, 1_050_000_000.0)])
    top_ls = _make_ratio([(1000, 1.5), (2000, 1.5), (3000, 1.5)], "longShortRatio")
    taker = _make_ratio([(1000, 1.2), (2000, 1.2), (3000, 1.2)], "buySellRatio")

    result = compute_liquidation_map(ohlcv, oi, top_ls, taker, current_price=50_000.0, funding_rate=0.0001)

    above = result["closest_short_liquidations_above"]
    below = result["closest_long_liquidations_below"]
    assert len(above) == 3
    assert len(below) == 3
    assert all(c["price"] > 50_000.0 and c["distance_pct"] > 0 for c in above)
    assert all(c["price"] < 50_000.0 and c["distance_pct"] < 0 for c in below)
    # Sorted closest to current_price first
    assert [abs(c["distance_pct"]) for c in above] == sorted(abs(c["distance_pct"]) for c in above)
    assert [abs(c["distance_pct"]) for c in below] == sorted(abs(c["distance_pct"]) for c in below)
    # 100x tier (~0.6% away) should be closest on both sides when untouched
    assert above[0]["dominant_leverage"] == "100x"
    assert below[0]["dominant_leverage"] == "100x"


def test_forward_sweep_invalidates_breached_clusters_only():
    # Bar 1 creates OI expansion at 50,000.
    # Bar 2 wicks down to 48,500 (sweeping 100x ~49,700 and 50x ~49,250 long liqs),
    # while leaving 25x (~48,250) and 10x (~45,250) long liqs and all short liqs untouched.
    ohlcv = _make_ohlcv([
        (1000, 50000.0, 50050.0, 49950.0, 50000.0, 100.0),
        (2000, 50000.0, 50050.0, 49950.0, 50000.0, 150.0),
        (3000, 50000.0, 50050.0, 48500.0, 49980.0, 200.0),
    ])
    oi = _make_oi([(1000, 1_000_000_000.0), (2000, 1_100_000_000.0), (3000, 1_100_000_000.0)])
    top_ls = _make_ratio([(1000, 1.0), (2000, 1.0), (3000, 1.0)], "longShortRatio")
    taker = _make_ratio([(1000, 1.0), (2000, 1.0), (3000, 1.0)], "buySellRatio")

    result = compute_liquidation_map(ohlcv, oi, top_ls, taker, current_price=50_000.0)

    below = result["closest_long_liquidations_below"]
    assert below
    assert all(c["price"] < 48_500.0 for c in below)
    assert below[0]["dominant_leverage"] == "25x"
    # Short side was not swept above 50,050, so 100x short liq remains intact
    assert result["closest_short_liquidations_above"][0]["dominant_leverage"] == "100x"


def test_handles_empty_oi_and_ratios_gracefully():
    ohlcv = _make_ohlcv([
        (1000, 50000.0, 50100.0, 49900.0, 50000.0, 100.0),
        (2000, 50000.0, 50100.0, 49900.0, 50050.0, 100.0),
    ])
    empty = pd.DataFrame()

    result = compute_liquidation_map(ohlcv, empty, empty, empty, current_price=50_050.0)

    assert result["oi_bars_aligned"] == 0
    assert result["closest_short_liquidations_above"] == []
    assert result["closest_long_liquidations_below"] == []
    assert result["asymmetry_ratio"] is None
    assert result["open_interest_delta_pct"] == 0.0
    assert result["long_short_ratio"] == 1.0


def test_crowding_and_asymmetry_metrics_reflect_oi_and_ratios():
    ohlcv = _make_ohlcv([
        (1000, 50000.0, 50020.0, 49980.0, 50000.0, 100.0),
        (2000, 50000.0, 50020.0, 49980.0, 50000.0, 100.0),
    ])
    oi = _make_oi([(1000, 1_000_000_000.0), (2000, 1_100_000_000.0)])
    # Heavy long crowding (L/S = 3.0 -> 75% long, taker = 3.0 -> 75% long)
    top_ls = _make_ratio([(1000, 3.0), (2000, 3.0)], "longShortRatio")
    taker = _make_ratio([(1000, 3.0), (2000, 3.0)], "buySellRatio")

    result = compute_liquidation_map(ohlcv, oi, top_ls, taker, current_price=50_000.0, funding_rate=0.0003)

    assert result["open_interest_delta_pct"] == pytest.approx(10.0, abs=0.01)
    assert result["long_short_ratio"] == 3.0
    # More long liquidations below than short liquidations above -> asymmetry_ratio < 1.0
    assert result["asymmetry_ratio"] is not None
    assert result["asymmetry_ratio"] < 0.5

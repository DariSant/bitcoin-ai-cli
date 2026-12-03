"""Unit tests for btc_cli.ledger (legacy 15m helpers + v2 1m+tick resolution, costs, funding, 24h TIME_EXIT)."""

import pytest

from btc_cli.ledger import (
    Exit,
    ambiguous_minutes,
    build_closed_trade,
    calculate_pnl,
    close_trade,
    find_exit,
    resolve_trade,
)

ENTRY = 1_000_020.0  # 1,000,020s (20s into minute 1,000,020 - wait: 1000020 % 60 = 0!)
ENTRY_MS = 1_700_000_015_000  # 15 seconds into a 1m candle
ENTRY_MIN_MS = (ENTRY_MS // 60_000) * 60_000  # exact 1m open = 1,700_000_040_000? Let's verify:
# 1700000015000 // 60000 * 60000 = 1699999980000, so offset is +35s inside that minute.

LONG = {
    "status": "OPEN",
    "entry_timestamp": ENTRY,
    "verdict": "GO LONG",
    "entry_price": 100.0,
    "stop_loss": 90.0,
    "take_profit": 120.0,
    "position_size_usd": 1000.0,
}
SHORT = {**LONG, "verdict": "GO SHORT", "stop_loss": 110.0, "take_profit": 80.0}

LONG_V2 = {
    "status": "OPEN",
    "entry_timestamp": ENTRY_MS / 1000.0,
    "verdict": "GO LONG",
    "entry_price": 100.0,
    "stop_loss": 90.0,
    "take_profit": 120.0,
    "position_size_usd": 1000.0,
    "risk_usd": 100.0,
}
SHORT_V2 = {**LONG_V2, "verdict": "GO SHORT", "stop_loss": 110.0, "take_profit": 80.0}


def candle(offset_s: float, high: float, low: float) -> list[float]:
    return [(ENTRY + offset_s) * 1000, 100.0, high, low, 100.0, 1.0]


def bar_1m(minute_idx: int, high: float, low: float, close: float = 100.0, open_: float = 100.0) -> list[float]:
    return [ENTRY_MIN_MS + minute_idx * 60_000, open_, high, low, close, 10.0]


# --- Legacy find_exit / calculate_pnl compatibility ---


def test_no_hit_returns_none():
    assert find_exit(LONG, [candle(60, 101, 99), candle(960, 119, 91)]) is None


def test_first_hit_wins_and_close_time_is_the_candle_open():
    candles = [candle(60, 101, 99), candle(960, 120, 99), candle(1860, 101, 80)]
    assert find_exit(LONG, candles) == Exit("WIN", ENTRY + 960)


def test_candles_at_or_before_entry_are_skipped():
    assert find_exit(LONG, [candle(-300, 130, 80), candle(0, 130, 80)]) is None


@pytest.mark.parametrize("trade", [LONG, SHORT], ids=["long", "short"])
def test_candle_touching_both_levels_is_a_loss(trade):
    assert find_exit(trade, [candle(60, 130, 70)]).result == "LOSS"


def test_short_win_and_loss():
    assert find_exit(SHORT, [candle(60, 101, 80)]).result == "WIN"
    assert find_exit(SHORT, [candle(60, 110, 99)]).result == "LOSS"


def test_damaged_level_raises_even_without_a_hit():
    with pytest.raises(ValueError):
        find_exit({**LONG, "position_size_usd": "n/a"}, [])


@pytest.mark.parametrize(
    ("trade", "result", "pnl"),
    [(LONG, "WIN", 200.0), (LONG, "LOSS", -100.0), (SHORT, "WIN", 200.0), (SHORT, "LOSS", -100.0)],
)
def test_pnl_is_the_move_to_the_level_times_size(trade, result, pnl):
    assert calculate_pnl(trade, result) == pytest.approx(pnl)


def test_close_trade_keeps_fields_in_order_and_rounds_pnl():
    closed = close_trade(LONG, Exit("WIN", ENTRY + 960), 199.999)
    assert list(closed) == [*LONG, "result", "pnl_usd", "close_timestamp"]
    assert closed["status"] == "CLOSED"
    assert closed["pnl_usd"] == 200.0
    assert LONG["status"] == "OPEN"


# --- v2 1m + Tick Resolution, Costs, Funding, MAE/MFE, and 24h TIME_EXIT ---


def test_entry_minute_resolved_strictly_by_ticks_after_entry_ms():
    # Entry minute hit 85 BEFORE entry_ms, then rose to 121 AFTER entry_ms
    bars = [bar_1m(0, 121.0, 85.0, close=120.5)]
    assert ambiguous_minutes(LONG_V2, bars) == [ENTRY_MIN_MS]

    ticks = {
        ENTRY_MIN_MS: [
            {"timestamp": ENTRY_MS - 5000, "price": 85.0, "id": "1"},  # before entry: ignored!
            {"timestamp": ENTRY_MS + 1000, "price": 105.0, "id": "2"},
            {"timestamp": ENTRY_MS + 4000, "price": 120.5, "id": "3"},  # hits TP after entry!
        ]
    }
    res = resolve_trade(
        LONG_V2,
        bars,
        ticks_by_minute=ticks,
        fee_rate=0.0005,
        slippage_bps=2.0,
    )
    assert res is not None
    assert res.result == "WIN"
    assert res.resolution_method == "tick"
    assert res.crossing_trade_ts_ms == ENTRY_MS + 4000
    assert res.crossing_trade_price == 120.5
    assert res.pnl_gross == pytest.approx(200.0)
    assert res.fees == pytest.approx(1.0)       # 1000 * 2 * 0.0005
    assert res.slippage == pytest.approx(0.4)   # 1000 * 2 * 2bps
    assert res.pnl_net == pytest.approx(198.6)
    assert res.r_multiple == pytest.approx(1.986)


def test_same_minute_both_hit_resolved_by_ticks_win_vs_loss():
    bars = [bar_1m(0, 102.0, 98.0), bar_1m(1, 125.0, 85.0)]
    min1 = ENTRY_MIN_MS + 60_000
    assert ambiguous_minutes(LONG_V2, bars) == [min1]

    # TP touched before SL inside minute 1 -> WIN
    win_ticks = {min1: [{"timestamp": min1 + 5000, "price": 121.0, "id": "a"}, {"timestamp": min1 + 9000, "price": 88.0, "id": "b"}]}
    res_win = resolve_trade(LONG_V2, bars, ticks_by_minute=win_ticks, fee_rate=0.0, slippage_bps=0.0)
    assert res_win is not None and res_win.result == "WIN" and res_win.resolution_method == "tick"

    # SL touched before TP inside minute 1 -> LOSS
    loss_ticks = {min1: [{"timestamp": min1 + 5000, "price": 89.0, "id": "a"}, {"timestamp": min1 + 9000, "price": 122.0, "id": "b"}]}
    res_loss = resolve_trade(LONG_V2, bars, ticks_by_minute=loss_ticks, fee_rate=0.0, slippage_bps=0.0)
    assert res_loss is not None and res_loss.result == "LOSS" and res_loss.resolution_method == "tick"


def test_ambiguous_minute_without_ticks_waits_then_marks_unresolved_after_24h():
    bars = [bar_1m(0, 102.0, 98.0), bar_1m(1, 125.0, 85.0)]
    # Before 24h -> never guesses, returns None
    assert resolve_trade(LONG_V2, bars, ticks_by_minute=None, now_ms=ENTRY_MIN_MS + 3_600_000) is None
    # After 24h -> UNRESOLVED with zero fabricated PnL
    res = resolve_trade(LONG_V2, bars, ticks_by_minute=None, now_ms=ENTRY_MIN_MS + 25 * 3_600_000)
    assert res is not None
    assert res.result == "UNRESOLVED"
    assert res.resolution_method == "unresolved"
    assert res.pnl_net == 0.0


def test_missing_1m_bar_returns_unresolved_data_gap():
    # Gap between minute 0 and minute 2 (minute 1 missing)
    bars = [bar_1m(0, 101.0, 99.0), bar_1m(2, 125.0, 99.0)]
    res = resolve_trade(LONG_V2, bars)
    assert res is not None
    assert res.result == "UNRESOLVED_DATA_GAP"
    assert res.resolution_method == "data_gap"
    assert res.pnl_net == 0.0


def test_24h_time_exit_with_funding_and_mae_mfe():
    # Generate 24h + 1 bars (0..1441) staying inside SL/TP; settles at 110.0 close
    bars = []
    for i in range(1442):
        hi = 115.0 if i == 100 else 105.0
        lo = 95.0 if i == 50 else 99.0
        cl = 110.0 if i == 1440 else 101.0
        bars.append(bar_1m(i, hi, lo, close=cl))

    funding = [
        {"timestamp": ENTRY_MS - 1000, "fundingRate": 0.01},      # before entry -> ignored
        {"timestamp": ENTRY_MS + 3_600_000, "fundingRate": 0.001},  # +0.1% -> LONG pays $1.00
    ]
    res = resolve_trade(
        SHORT_V2 if False else LONG_V2,
        bars,
        funding_rates=funding,
        fee_rate=0.0005,
        slippage_bps=2.0,
        max_hold_hours=24,
    )
    assert res is not None
    assert res.result == "TIME_EXIT"
    assert res.resolution_method == "time_exit"
    assert res.exit_price == pytest.approx(110.0)
    assert res.mae_pct == pytest.approx(5.0)
    assert res.mfe_pct == pytest.approx(15.0)
    assert res.pnl_gross == pytest.approx(100.0)
    assert res.funding == pytest.approx(-1.0)
    assert res.fees == pytest.approx(1.0)
    assert res.slippage == pytest.approx(0.4)
    assert res.pnl_net == pytest.approx(97.6)

    closed = build_closed_trade(LONG_V2, res)
    assert closed["status"] == "CLOSED"
    assert closed["result"] == "TIME_EXIT"
    assert closed["pnl_net"] == pytest.approx(97.6)
    assert closed["mae_pct"] == pytest.approx(5.0)

"""Generate compact committed resolution & Activity Gate scenarios under synthetic_data/scenarios/."""

from pathlib import Path

from synthetic_data.builders import generate_minute_ticks, write_dataset

SCENARIOS_DIR = Path(__file__).resolve().parent / "scenarios"
T0 = 1_767_225_600_000  # 2026-01-01T00:00:00Z exact UTC day/hour/minute open


def _calm_bar(idx: int, open_p: float = 67000.0, high_p: float = 67150.0, low_p: float = 66850.0, close_p: float = 67050.0, vol: float = 12.0) -> list[float]:
    return [T0 + idx * 60_000, open_p, high_p, low_p, close_p, vol]


def build_all_scenarios(root: Path = SCENARIOS_DIR) -> list[Path]:
    created: list[Path] = []

    # 1) Entry-minute pre-entry SL wick ignored; post-entry TP tick resolves WIN
    entry_bar = [T0, 67000.0, 68200.0, 65800.0, 67900.0, 40.0]
    ticks_1 = [
        {"timestamp": T0 + 5_000, "price": 65800.0, "qty": 10.0, "side": "sell", "id": "1"},
        {"timestamp": T0 + 15_000, "price": 67000.0, "qty": 10.0, "side": "buy", "id": "2"},
        {"timestamp": T0 + 35_000, "price": 67500.0, "qty": 10.0, "side": "buy", "id": "3"},
        {"timestamp": T0 + 50_000, "price": 68200.0, "qty": 10.0, "side": "buy", "id": "4"},
    ]
    created.append(write_dataset(
        root / "entry_minute_tick_win",
        [entry_bar, _calm_bar(1)],
        trades=ticks_1,
        funding=[],
        meta={"scenario": "entry_minute_tick_win", "seed": 1},
        expected={
            "kind": "resolution",
            "trade": {
                "symbol": "BTC/USDT:USDT",
                "status": "OPEN",
                "verdict": "GO LONG",
                "entry_timestamp": (T0 + 25_000) / 1000.0,
                "entry_price": 67000.0,
                "stop_loss": 66000.0,
                "take_profit": 68000.0,
                "position_size_usd": 6700.0,
                "risk_usd": 100.0,
            },
            "now_ms": T0 + 120_000,
            "result": "WIN",
            "resolution_method": "tick",
        },
    ))

    # 2) Same-minute SL & TP with TP touched first -> WIN
    both_bar = [T0 + 60_000, 67000.0, 68200.0, 65800.0, 67100.0, 30.0]
    ticks_2 = generate_minute_ticks(both_bar, seed=11, hit_high_first=True, n_ticks=10)
    created.append(write_dataset(
        root / "same_minute_both_tp_first",
        [_calm_bar(0, 67000.0, 67200.0, 66800.0, 67000.0), both_bar, _calm_bar(2)],
        trades=ticks_2,
        funding=[],
        meta={"scenario": "same_minute_both_tp_first", "seed": 11},
        expected={
            "kind": "resolution",
            "trade": {
                "symbol": "BTC/USDT:USDT",
                "status": "OPEN",
                "verdict": "GO LONG",
                "entry_timestamp": T0 / 1000.0,
                "entry_price": 67000.0,
                "stop_loss": 66000.0,
                "take_profit": 68000.0,
                "position_size_usd": 6700.0,
                "risk_usd": 100.0,
            },
            "now_ms": T0 + 180_000,
            "result": "WIN",
            "resolution_method": "tick",
        },
    ))

    # 3) Same-minute SL & TP with SL touched first -> LOSS
    ticks_3 = generate_minute_ticks(both_bar, seed=12, hit_high_first=False, n_ticks=10)
    created.append(write_dataset(
        root / "same_minute_both_sl_first",
        [_calm_bar(0, 67000.0, 67200.0, 66800.0, 67000.0), both_bar, _calm_bar(2)],
        trades=ticks_3,
        funding=[],
        meta={"scenario": "same_minute_both_sl_first", "seed": 12},
        expected={
            "kind": "resolution",
            "trade": {
                "symbol": "BTC/USDT:USDT",
                "status": "OPEN",
                "verdict": "GO LONG",
                "entry_timestamp": T0 / 1000.0,
                "entry_price": 67000.0,
                "stop_loss": 66000.0,
                "take_profit": 68000.0,
                "position_size_usd": 6700.0,
                "risk_usd": 100.0,
            },
            "now_ms": T0 + 180_000,
            "result": "LOSS",
            "resolution_method": "tick",
        },
    ))

    # 4) Missing 1m bar -> UNRESOLVED_DATA_GAP
    created.append(write_dataset(
        root / "missing_minute_data_gap",
        [_calm_bar(0, 67000.0, 67200.0, 66800.0, 67000.0), _calm_bar(2, 67000.0, 68500.0, 66900.0, 68300.0)],
        trades=[],
        funding=[],
        meta={"scenario": "missing_minute_data_gap", "seed": 13},
        expected={
            "kind": "resolution",
            "trade": {
                "symbol": "BTC/USDT:USDT",
                "status": "OPEN",
                "verdict": "GO LONG",
                "entry_timestamp": T0 / 1000.0,
                "entry_price": 67000.0,
                "stop_loss": 66000.0,
                "take_profit": 68000.0,
                "position_size_usd": 6700.0,
                "risk_usd": 100.0,
            },
            "now_ms": T0 + 180_000,
            "result": "UNRESOLVED_DATA_GAP",
            "resolution_method": "data_gap",
        },
    ))

    # 5) 24h TIME_EXIT with 3 funding events
    bars_24h = []
    for i in range(1442):
        cl = 67335.0 if i == 1439 else 67100.0
        bars_24h.append(_calm_bar(i, 67000.0, 67400.0, 66600.0, cl, 10.0))
    funding_24h = [
        {"timestamp": T0 + 8 * 3_600_000, "fundingRate": 0.0001},
        {"timestamp": T0 + 16 * 3_600_000, "fundingRate": 0.0001},
        {"timestamp": T0 + 24 * 3_600_000, "fundingRate": 0.0001},
    ]
    created.append(write_dataset(
        root / "hold_limit_24h_time_exit",
        bars_24h,
        trades=[],
        funding=funding_24h,
        meta={"scenario": "hold_limit_24h_time_exit", "seed": 14},
        expected={
            "kind": "resolution",
            "trade": {
                "symbol": "BTC/USDT:USDT",
                "status": "OPEN",
                "verdict": "GO LONG",
                "entry_timestamp": T0 / 1000.0,
                "entry_price": 67000.0,
                "stop_loss": 66000.0,
                "take_profit": 68000.0,
                "position_size_usd": 6700.0,
                "risk_usd": 100.0,
            },
            "now_ms": T0 + 1442 * 60_000,
            "result": "TIME_EXIT",
            "resolution_method": "time_exit",
            "pnl_net": 22.11,
        },
    ))

    # 6) Quiet low-volatility drought across 25 days -> Activity Gate blocks (tiny drift so RSI is defined)
    bars_drought = []
    for i in range(25 * 1440):
        step = (i // 240) % 4
        p = 67000.0 + step * 2.0 + (1.0 if i % 2 == 0 else -1.0)
        bars_drought.append([T0 + i * 60_000, p, p + 8.0, p - 8.0, p + 0.5, 1.0])
    created.append(write_dataset(
        root / "volume_drought_gate_skip",
        bars_drought,
        trades=[],
        funding=[],
        meta={"scenario": "volume_drought_gate_skip", "seed": 15},
        expected={
            "kind": "activity_gate",
            "passed": False,
            "reasons": ["LOW_VOLATILITY_15M", "LOW_VOLATILITY_4H"],
        },
    ))

    return created


if __name__ == "__main__":
    paths = build_all_scenarios()
    print(f"Created {len(paths)} scenarios under {SCENARIOS_DIR}")

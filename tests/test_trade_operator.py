"""Unit tests for btc_cli.trade_operator (net R:R, costs, 4H floor, equity sizing, 3x leverage cap)."""

import pytest

from btc_cli.trade_operator import (
    OrderCalc,
    best_valid_target,
    build_operator_report,
    candidate_targets,
    compute_order,
    current_equity,
    parse_magnet_target,
    select_target,
    tradeable_sides,
)
from btc_cli import liquidation


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("TARGET: 67450.00 | DISTANCE: 0.71%", 67450.0),
        ("TARGET:67450", 67450.0),
        ("TARGET: $67,450 | DISTANCE: 0.71%", None),
        ("67450", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_magnet_target(raw, expected):
    assert parse_magnet_target(raw) == expected


def test_long_uses_the_lower_of_structural_and_one_atr_stop_and_deducts_costs():
    # Structural stop 68500 - 500 = 68000 (< 1-ATR 69000); rt_cost = 0.0014; stop_pct = 2000/70000
    order = compute_order("GO LONG", 70000.0, 1000.0, 68500.0, 74000.0)

    assert order is not None and order.valid is True
    assert order.stop_loss == 68000.0
    assert order.take_profit == 74000.0
    assert order.gross_risk_reward_ratio == pytest.approx(2.0)
    assert order.cost_in_r == pytest.approx(0.049)
    assert order.risk_reward_ratio == pytest.approx(1.951)
    assert order.position_size_usd == pytest.approx(3500.0)
    assert order.leverage_used == pytest.approx(0.35)
    assert order.risk_usd == pytest.approx(100.0)


def test_long_4h_atr_floor_overrides_narrow_15m_atr():
    # 15m ATR = 200 -> 1x = 200; 4h ATR = 2000 -> 0.5x = 1000 -> stop floored at 69000
    order = compute_order("GO LONG", 70000.0, 200.0, 69900.0, 74000.0, atr_4h=2000.0)

    assert order is not None and order.valid is True
    assert order.stop_loss == 69000.0
    assert order.gross_risk_reward_ratio == pytest.approx(4.0)


def test_short_uses_the_higher_of_structural_and_one_atr_stop():
    order = compute_order("GO SHORT", 70000.0, 1000.0, 70200.0, 66000.0)

    assert order is not None and order.valid is True
    assert order.stop_loss == 71000.0
    assert order.take_profit == 66000.0
    assert order.gross_risk_reward_ratio == pytest.approx(4.0)
    assert order.position_size_usd == pytest.approx(7000.0)


@pytest.mark.parametrize(
    ("verdict", "magnet"),
    [("GO LONG", 69000.0), ("GO LONG", 70000.0), ("GO SHORT", 71000.0), ("GO SHORT", 70000.0)],
)
def test_target_on_the_wrong_side_is_invalid(verdict, magnet):
    order = compute_order(verdict, 70000.0, 1000.0, 70000.0, magnet)

    assert order is not None
    assert order.valid is False
    assert order.rejection_reason == "INVALID_DIRECTION"
    assert order.risk_reward_ratio is None


def test_rejects_unreachable_target_beyond_max_target_4h_atr():
    # atr_4h = 1000 -> max target distance = 3000; target 75000 is 5000 away
    order = compute_order("GO LONG", 70000.0, 1000.0, 68500.0, 75000.0, atr_4h=1000.0)
    assert order is not None
    assert order.valid is False
    assert order.rejection_reason == "TARGET_TOO_FAR"


def test_rejects_when_costs_exceed_max_cost_r():
    # Tight 250-dollar stop on 70000 = 0.357%; rt cost 0.14% -> 0.392R > 0.30R
    order = compute_order("GO LONG", 70000.0, 250.0, 69900.0, 72000.0)
    assert order is not None
    assert order.valid is False
    assert order.rejection_reason == "COSTS_TOO_HIGH"


def test_rejects_when_net_rr_falls_below_min_rr_net():
    # Stop = 1000 (0.098R cost); Target = 1550 -> gross 1.55 - 0.098 = 1.452 < 1.50
    order = compute_order("GO LONG", 70000.0, 1000.0, 69800.0, 71550.0)
    assert order is not None
    assert order.valid is False
    assert order.rejection_reason == "RR_TOO_LOW"


def test_equity_compounding_and_three_x_leverage_cap():
    eq = current_equity([{"pnl_net": 2500.0}, {"pnl_usd": -500.0}], starting_balance=10000.0)
    assert eq == pytest.approx(12000.0)

    # Tiny valid stop_pct = 0.2% would demand 5x leverage for 1% risk -> capped at 3x ($36,000)
    order = compute_order(
        "GO LONG",
        100_000.0,
        200.0,  # 0.2%
        99_950.0,
        100_800.0,
        equity_usd=eq,
        fee_rate=0.0001,
        slippage_bps=0.5,  # rt cost = 0.03% -> 0.15R <= 0.30R
    )
    assert order is not None and order.valid is True
    assert order.position_size_usd == pytest.approx(36000.0)
    assert order.leverage_used == pytest.approx(3.0)
    assert order.risk_usd == pytest.approx(72.0)  # reduced from $120 due to 3x cap


def test_unknown_verdict_gives_no_order():
    assert compute_order("SIT ON HANDS", 70000.0, 1000.0, 68500.0, 74000.0) is None


def test_candidate_targets_sorts_directions_and_flags_reach():
    d4h = {"calculated_resistance": 74000.0, "calculated_support": 67000.0, "poc_price": 71000.0, "vah": 72500.0, "val": 69000.0, "atr_14": 1000.0}
    d15 = {"calculated_resistance": 70600.0, "calculated_support": 69500.0, "poc_price": 70100.0, "vah": 70400.0, "val": 69800.0, "atr_14": 300.0}
    liq_15m = {"closest_short_liquidations_above": [{"price": 70800.0}], "closest_long_liquidations_below": [{"price": 69200.0}]}

    targets = candidate_targets(d4h, d15, 70000.0, liq_15m=liq_15m)
    assert [t["price"] for t in targets["long"]] == sorted(t["price"] for t in targets["long"])
    assert [t["price"] for t in targets["short"]] == sorted((t["price"] for t in targets["short"]), reverse=True)
    far_long = next(t for t in targets["long"] if t["label"] == "4h_swing_high")
    assert far_long["within_reach"] is False  # 4000 > 3 * 1000

    # Target at 70100 fails 1.5 net R:R against structural stop 69350 (stop_dist=650); 4h_vah (72500) clears cleanly
    poc_long = next(t for t in targets["long"] if t["label"] == "15m_poc")
    assert poc_long["clears_min_rr"] is False
    assert best_valid_target(d4h, d15, 70000.0, "GO LONG", liq_15m=liq_15m) == 72500.0


def test_operator_report_preserves_low_priced_decimals_and_cost_fields():
    order = OrderCalc(True, 0.1181234, 0.1298765, 2.514, 5000.129, 2.604, 0.0904, 100.0, 0.5, 10000.0, None)
    rep = build_operator_report(0.1234567, order)

    assert rep["entry_price"] == 0.123457
    assert rep["stop_loss"] == 0.118123
    assert rep["take_profit"] == 0.129877
    assert rep["risk_reward_ratio"] == 2.51
    assert rep["gross_risk_reward_ratio"] == 2.6
    assert rep["cost_in_r"] == 0.09
    assert rep["leverage_used"] == 0.5


D4H = {"calculated_resistance": 74000.0, "calculated_support": 67000.0, "poc_price": 71000.0, "vah": 72500.0, "val": 69000.0, "atr_14": 1000.0}
D15 = {"calculated_resistance": 70600.0, "calculated_support": 69500.0, "poc_price": 70100.0, "vah": 70400.0, "val": 69800.0, "atr_14": 300.0}


def test_liquidation_clusters_in_the_shape_liquidation_py_writes_become_candidates():
    # Regression (strategy <= 0.3): candidate_targets read "price_center", but liquidation.py writes "price",
    # so every liquidation level was silently dropped.
    import pandas as pd

    # Same shape as tests/test_liquidation.py: one positive OI expansion around 70,000, no later sweep.
    df = pd.DataFrame(
        [(1000, 70000.0, 70050.0, 69950.0, 70000.0, 100.0), (2000, 70000.0, 70050.0, 69950.0, 70000.0, 120.0),
         (3000, 70000.0, 70040.0, 69960.0, 70000.0, 90.0)],
        columns=["timestamp", "open", "high", "low", "close", "volume"],
    )
    oi = pd.DataFrame([{"timestamp": t, "sumOpenInterestValue": v} for t, v in ((1000, 1.0e9), (2000, 1.05e9), (3000, 1.05e9))])
    liq_map = liquidation.compute_liquidation_map(df, oi, None, None, 70000.0)
    clusters = liq_map["closest_short_liquidations_above"] + liq_map["closest_long_liquidations_below"]
    assert clusters, "fixture should produce at least one cluster"
    assert all("price" in c and "price_center" not in c for c in clusters)

    targets = candidate_targets(D4H, D15, 70000.0, liq_15m=liq_map)
    labels = {t["label"] for side in ("long", "short") for t in targets[side]}
    assert any(label.startswith("liq_15m_") for label in labels)


def test_select_target_takes_the_closest_valid_candidate_and_none_for_a_blocked_side():
    cands = {
        "long": [
            {"label": "near_fails", "price": 70100.0, "within_reach": True, "clears_min_rr": False},
            {"label": "first_valid", "price": 71500.0, "within_reach": True, "clears_min_rr": True},
            {"label": "second_valid", "price": 72500.0, "within_reach": True, "clears_min_rr": True},
        ],
        "short": [{"label": "out_of_reach", "price": 60000.0, "within_reach": False, "clears_min_rr": True}],
    }
    assert select_target(cands, "GO LONG")["label"] == "first_valid"
    assert select_target(cands, "GO SHORT") is None
    assert select_target(cands, "SIT ON HANDS") is None
    assert tradeable_sides(cands) == {"long": True, "short": False}

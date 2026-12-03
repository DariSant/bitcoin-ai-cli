"""Offline tests for synthetic_data generators, committed scenarios, mechanical backtest, and HTML report."""

import json
from pathlib import Path
import re

import pytest

from btc_cli import config, data, pipeline, storage
from btc_cli.indicators import calculate_indicators, compute_rvol, evaluate_activity_gate
from research.backtest_rules import run_mechanical_backtest
from research.eval_models import run_evaluation
from research.fetch_history_dataset import classify_historical_regimes
from research.render_report import render_html_report
from synthetic_data.builders import generate_minute_ticks, load_dataset, resample_ohlcv, write_dataset
from synthetic_data.generate import PARAMS_FILE, generate_block_bootstrap, generate_calibrated_regime
from synthetic_data.validate import compare_dataset_to_baseline

SCENARIOS_DIR = Path(__file__).resolve().parent.parent / "synthetic_data" / "scenarios"


def test_resample_ohlcv_matches_utc_15m_and_4h_boundaries():
    t0 = 1_767_225_600_000  # 2026-01-01T00:00:00Z
    bars_1m = [
        [t0 + i * 60_000, 100.0 + i, 105.0 + i, 95.0 + i, 101.0 + i, 2.0]
        for i in range(240)
    ]
    bars_15m = resample_ohlcv(bars_1m, "15m")
    bars_4h = resample_ohlcv(bars_1m, "4h")

    assert len(bars_15m) == 16
    assert bars_15m[0] == [t0, 100.0, 105.0 + 14, 95.0, 101.0 + 14, 30.0]
    assert len(bars_4h) == 1
    assert bars_4h[0] == [t0, 100.0, 105.0 + 239, 95.0, 101.0 + 239, 480.0]


@pytest.mark.parametrize("hit_high_first", [True, False])
def test_minute_ticks_preserve_exact_ohlcv_and_hit_order(hit_high_first):
    bar = [1_767_225_600_000, 67000.0, 68200.0, 65800.0, 67400.0, 42.5]
    ticks = generate_minute_ticks(bar, seed=7, hit_high_first=hit_high_first, n_ticks=12)

    assert len(ticks) == 12
    assert ticks[0]["price"] == 67000.0
    assert ticks[-1]["price"] == 67400.0
    assert max(t["price"] for t in ticks) == 68200.0
    assert min(t["price"] for t in ticks) == 65800.0
    assert sum(t["qty"] for t in ticks) == pytest.approx(42.5)
    assert all(ticks[i]["timestamp"] < ticks[i + 1]["timestamp"] for i in range(len(ticks) - 1))

    hi_idx = next(i for i, t in enumerate(ticks) if t["price"] == 68200.0)
    lo_idx = next(i for i, t in enumerate(ticks) if t["price"] == 65800.0)
    assert (hi_idx < lo_idx) is hit_high_first


def test_dataset_writer_is_byte_identical_for_same_seed_and_differs_for_new_seed(tmp_path):
    params = json.loads(PARAMS_FILE.read_text(encoding="utf-8"))
    ds_a1 = generate_calibrated_regime(params, seed=9, n_bars=300, inject_events=False)
    ds_a2 = generate_calibrated_regime(params, seed=9, n_bars=300, inject_events=False)
    ds_b = generate_calibrated_regime(params, seed=10, n_bars=300, inject_events=False)

    p1 = write_dataset(tmp_path / "a1", ds_a1["candles_1m"], funding=ds_a1["funding"], meta=ds_a1["meta"])
    p2 = write_dataset(tmp_path / "a2", ds_a2["candles_1m"], funding=ds_a2["funding"], meta=ds_a2["meta"])
    p3 = write_dataset(tmp_path / "b", ds_b["candles_1m"], funding=ds_b["funding"], meta=ds_b["meta"])

    for fname in ("candles_1m.csv.gz", "funding.csv", "meta.json"):
        assert (p1 / fname).read_bytes() == (p2 / fname).read_bytes()
    assert (p1 / "candles_1m.csv.gz").read_bytes() != (p3 / "candles_1m.csv.gz").read_bytes()


def test_block_bootstrap_reshuffles_returns_without_leaking_real_timestamps():
    real_start = 1_700_000_040_000
    src = [
        [real_start + i * 60_000, 60000.0 + i * 2.0, 60015.0 + i * 2.0, 59985.0 + i * 2.0, 60002.0 + i * 2.0, 10.0 + (i % 5)]
        for i in range(120)
    ]
    boot = generate_block_bootstrap(src, seed=5, n_bars=200, block_minutes=20)
    assert len(boot["candles_1m"]) == 200
    src_ts = {row[0] for row in src}
    assert all(row[0] not in src_ts for row in boot["candles_1m"])


def test_calibrated_generator_records_injected_events_and_passes_stats():
    params = json.loads(PARAMS_FILE.read_text(encoding="utf-8"))
    # 30 days = 43,200 bars -> triggers both drought and flash-wick events (~0.15s)
    ds = generate_calibrated_regime(params, seed=42, n_bars=43_200, inject_events=True)
    event_types = {ev["type"] for ev in ds["events"]}
    assert {"volume_drought", "flash_wick_with_ticks"} <= event_types

    val = compare_dataset_to_baseline(ds, params)
    passes = sum(1 for c in val["checks"] if c["status"] == "PASS")
    assert passes >= 7  # statistical metrics within target bounds


def test_committed_scenarios_stay_small_and_match_expected_outcomes(exchange):
    scenario_dirs = sorted(p for p in SCENARIOS_DIR.iterdir() if p.is_dir())
    assert len(scenario_dirs) == 6

    for sdir in scenario_dirs:
        total_bytes = sum(f.stat().st_size for f in sdir.rglob("*") if f.is_file())
        assert total_bytes < 250_000, f"{sdir.name} exceeded 250 KB ({total_bytes} bytes)"

        ds = exchange.load_scenario(sdir)
        exp = ds["expected"]
        if exp["kind"] == "resolution":
            trade = dict(exp["trade"])
            ledger_path = storage.ledger_path("defensive", trade["symbol"])
            history_path = storage.history_path("defensive", trade["symbol"])
            if history_path.exists():
                history_path.unlink()
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            storage.write_ledger(ledger_path, trade)

            pos = pipeline.check_open_positions(
                trade["symbol"],
                "defensive",
                exchange_id=config.EXCHANGE_ID,
                now_ms=exp["now_ms"],
            )
            assert pos is pipeline.Position.FREE, f"{sdir.name} expected CLOSED trade"
            closed = storage.read_history(history_path)[0]
            assert closed["result"] == exp["result"], sdir.name
            assert closed["resolution_method"] == exp["resolution_method"], sdir.name
            if "pnl_net" in exp:
                assert closed["pnl_net"] == pytest.approx(exp["pnl_net"], abs=0.02)
        elif exp["kind"] == "activity_gate":
            import pandas as pd
            cols = ["timestamp", "open", "high", "low", "close", "volume"]
            d4h = calculate_indicators(pd.DataFrame(exchange.candles["4h"], columns=cols), "4h")
            df15 = pd.DataFrame(exchange.candles["15m"], columns=cols)
            d15 = calculate_indicators(df15, "15m")
            gate = evaluate_activity_gate(d4h, d15, compute_rvol(df15))
            assert gate.passed is exp["passed"]
            for reason in exp["reasons"]:
                assert reason in gate.reasons


def test_mechanical_backtest_eval_and_html_report_run_offline(gemini):
    params = json.loads(PARAMS_FILE.read_text(encoding="utf-8"))
    # 30 days gives warm-up + active trading window for Layer 1 & Layer 2/3
    ds = generate_calibrated_regime(params, seed=42, n_bars=43_200, inject_events=True)
    val = compare_dataset_to_baseline(ds, params)
    bt = run_mechanical_backtest(ds, strategies=("always_long", "seeded_random"), cadence_minutes=60, seed=42)

    assert bt["total_slots"] > 0
    assert bt["strategies"]["seeded_random"]["trades"] > 0
    assert bt["strategies"]["seeded_random"]["null_test_status"] in ("PASS", "LOW_N")

    ev = run_evaluation(ds, mode="dry-run", count=8, golden=4, cadence_minutes=120, seed=42)
    assert gemini.calls == []  # 0 live Gemini calls
    assert ev["schema_compliance_pct"] == 100.0
    assert len(ev["scenarios"]) == 8

    html_doc = render_html_report(ds, val, bt, ev)
    assert "SYNTHETIC EVALUATION ONLY" in html_doc
    assert "Layer 1 Mechanical Walk-Forward Backtest" in html_doc
    assert "Layer 3 Tier Bake-Off" in html_doc
    assert "Interactive Scenario Inspector" in html_doc
    # Zero external CDN scripts or stylesheets
    assert not re.search(r'<(?:script|link)[^>]+https?://', html_doc, re.IGNORECASE)


def test_classify_historical_regimes_and_real_oos_provenance_banner():
    t0 = 1_767_225_600_000
    # Block 1: strong uptrend (+2%); Block 2: choppy/flat
    bars = []
    for i in range(480):
        px = 70000.0 * (1.0 + 0.0001 * i) if i < 240 else 71680.0 + (5.0 if i % 2 == 0 else -5.0)
        bars.append([t0 + i * 60_000, px, px + 10.0, px - 10.0, px, 10.0])

    spans = classify_historical_regimes(bars, window_minutes=240)
    assert len(spans) >= 2
    assert any(s[2] == "uptrend" for s in spans)

    oos_html = render_html_report(
        {"candles_1m": bars, "meta": {"data_source": "REAL_HISTORICAL_OOS", "generator": "binanceusdm_public_history", "n_bars": 480}},
        {"checks": []},
        {"strategies": {}},
        {"mode": "dry-run", "layer2_summary": {}, "layer3_bakeoff": {}, "scenarios": []},
    )
    assert "REAL HISTORICAL OUT-OF-SAMPLE REPLAY" in oos_html
    assert "Out-of-Sample Historical Replay Audit Report" in oos_html

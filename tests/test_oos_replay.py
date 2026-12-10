"""Offline tests for OOS liquidation persistence, Binance FAPI pagination, and backtest window filtering."""

import json
from pathlib import Path
import sys
from unittest.mock import MagicMock

import httpx
import pytest

from research import backtest_rules, eval_models, fetch_history_dataset, render_report
from synthetic_data.builders import load_dataset, write_dataset
from synthetic_data.generate import PARAMS_FILE, generate_calibrated_regime


def test_write_and_load_dataset_liquidation_deterministic_and_missing_defaults(tmp_path):
    t0 = 1_767_225_600_000
    candles = [[t0 + i * 60_000, 70000.0, 70050.0, 69950.0, 70010.0, 5.0] for i in range(10)]
    liq_15m = [
        {"timestamp": t0 + 900_000, "sumOpenInterestValue": 1_200_000_000.0, "longShortRatio": 1.35, "buySellRatio": 1.12},
        {"timestamp": t0, "sumOpenInterestValue": 1_100_000_000.0, "longShortRatio": 1.25, "buySellRatio": 0.98},
    ]
    liq_4h = [
        {"timestamp": t0, "sumOpenInterestValue": 1_150_000_000.0, "longShortRatio": 1.30, "buySellRatio": 1.05},
    ]

    d1 = write_dataset(tmp_path / "run1", candles, liq_15m_rows=liq_15m, liq_4h_rows=liq_4h)
    d2 = write_dataset(tmp_path / "run2", candles, liq_15m_rows=list(reversed(liq_15m)), liq_4h_rows=liq_4h)

    assert (d1 / "liq_15m.csv.gz").read_bytes() == (d2 / "liq_15m.csv.gz").read_bytes()
    assert (d1 / "liq_4h.csv.gz").read_bytes() == (d2 / "liq_4h.csv.gz").read_bytes()

    loaded = load_dataset(d1)
    assert loaded["liq_15m"] == [
        {"timestamp": t0, "sumOpenInterestValue": 1_100_000_000.0, "longShortRatio": 1.25, "buySellRatio": 0.98},
        {"timestamp": t0 + 900_000, "sumOpenInterestValue": 1_200_000_000.0, "longShortRatio": 1.35, "buySellRatio": 1.12},
    ]
    assert loaded["liq_4h"] == liq_4h

    # Empty list explicitly writes headers and loads back as []
    d_empty = write_dataset(tmp_path / "empty_list", candles, liq_15m_rows=[], liq_4h_rows=[])
    assert (d_empty / "liq_15m.csv.gz").exists()
    assert (d_empty / "liq_4h.csv.gz").exists()
    assert load_dataset(d_empty)["liq_15m"] == []
    assert load_dataset(d_empty)["liq_4h"] == []

    # Missing liquidation files default cleanly to []
    d_none = write_dataset(tmp_path / "no_liq", candles)
    assert not (d_none / "liq_15m.csv.gz").exists()
    assert load_dataset(d_none)["liq_15m"] == []
    assert load_dataset(d_none)["liq_4h"] == []


def test_fetch_binance_liquidation_history_clamps_29d_paginates_retries_and_aligns(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(fetch_history_dataset, "_sleep", lambda s: sleeps.append(s))

    now_ms = 1_770_000_000_000
    expected_min_start = now_ms - 29 * 86_400_000
    step = 900_000
    all_ts = [expected_min_start + i * step for i in range(505)]

    seen_starts: list[int] = []
    attempts = {"oi_p1": 0, "ls_p1": 0, "tk_p1": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        start_time = int(params["startTime"])
        seen_starts.append(start_time)
        assert start_time >= expected_min_start
        assert int(params["limit"]) == 500

        path = request.url.path
        # Inject one 429 on openInterestHist, one 503 on topLongShortPositionRatio, and one TransportError on taker
        if path.endswith("openInterestHist"):
            if start_time == expected_min_start and attempts["oi_p1"] == 0:
                attempts["oi_p1"] += 1
                return httpx.Response(429, headers={"Retry-After": "1"}, json={"msg": "rate limit"})
            chunk = [t for t in all_ts if t >= start_time][:500]
            return httpx.Response(
                200,
                json=[{"timestamp": t, "sumOpenInterestValue": str(1_000_000 + i)} for i, t in enumerate(chunk)],
            )
        if path.endswith("topLongShortPositionRatio"):
            if start_time == expected_min_start and attempts["ls_p1"] == 0:
                attempts["ls_p1"] += 1
                return httpx.Response(503, json={"msg": "unavailable"})
            # Drop the very first bar so alignment tests intersection on timestamp
            chunk = [t for t in all_ts[1:] if t >= start_time][:500]
            return httpx.Response(
                200,
                json=[{"timestamp": t, "longShortRatio": "1.4"} for t in chunk],
            )
        if path.endswith("takerlongshortRatio"):
            if start_time == expected_min_start and attempts["tk_p1"] == 0:
                attempts["tk_p1"] += 1
                raise httpx.ConnectError("transient network drop", request=request)
            # Drop the last bar as well to verify strict 3-way alignment
            chunk = [t for t in all_ts[:-1] if t >= start_time][:500]
            return httpx.Response(
                200,
                json=[{"timestamp": t, "buySellRatio": "0.95"} for t in chunk],
            )
        return httpx.Response(404, json={})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    rows = fetch_history_dataset.fetch_binance_liquidation_history(
        symbol_id="BTCUSDT",
        period="15m",
        days=90,  # exceeds 29d retention -> must clamp to 29d
        client=client,
        now_ms=now_ms,
    )

    assert min(seen_starts) == expected_min_start
    assert len(rows) == 503  # 505 minus first (missing in ls) and last (missing in taker)
    assert rows[0]["timestamp"] == all_ts[1]
    assert rows[-1]["timestamp"] == all_ts[-2]
    assert rows[0]["longShortRatio"] == pytest.approx(1.4)
    assert rows[0]["buySellRatio"] == pytest.approx(0.95)
    assert any(s >= 1.0 for s in sleeps)
    assert 0.1 in sleeps


def test_fetch_real_oos_dataset_records_liquidation_meta_and_respects_flag(tmp_path, monkeypatch):
    from datetime import datetime, timezone

    now_ms = (int(datetime.now(timezone.utc).timestamp() * 1000) // 60_000) * 60_000
    t0 = now_ms - 5 * 86_400_000
    mock_1m = [[t0 + i * 60_000, 70000.0, 70050.0, 69950.0, 70010.0, 10.0] for i in range(600)]
    mock_funding = [{"timestamp": t0 + 28_800_000, "fundingRate": 0.0001}]

    fake_ex = MagicMock()
    fake_ex.fetch_ohlcv.return_value = mock_1m
    fake_ex.fetch_funding_rate_history.return_value = mock_funding
    monkeypatch.setitem(sys.modules, "ccxt", MagicMock(binanceusdm=lambda cfg: fake_ex))
    monkeypatch.setattr(fetch_history_dataset, "_sleep", lambda s: None)

    liq_calls: list[tuple[str, str, int]] = []

    def fake_fetch_liq(symbol_id="BTCUSDT", period="15m", days=29, **kwargs):
        liq_calls.append((symbol_id, period, days))
        step = 900_000 if period == "15m" else 14_400_000
        return [
            {"timestamp": t0 + step, "sumOpenInterestValue": 5e8, "longShortRatio": 1.1, "buySellRatio": 1.05},
            {"timestamp": t0 + 2 * step, "sumOpenInterestValue": 5.1e8, "longShortRatio": 1.2, "buySellRatio": 1.08},
        ]

    monkeypatch.setattr(fetch_history_dataset, "fetch_binance_liquidation_history", fake_fetch_liq)

    out_with = fetch_history_dataset.fetch_real_oos_dataset(days=90, out_dir=tmp_path / "with_liq", with_liquidation=True)
    ds_with = load_dataset(out_with)
    assert liq_calls == [("BTCUSDT", "15m", 29), ("BTCUSDT", "4h", 29)]
    assert len(ds_with["liq_15m"]) == 2
    assert len(ds_with["liq_4h"]) == 2
    assert ds_with["meta"]["liq_15m_bars"] == 2
    assert ds_with["meta"]["liq_4h_bars"] == 2
    assert ds_with["meta"]["liquidation_start_utc"] is not None
    assert ds_with["meta"]["liquidation_end_utc"] is not None

    liq_calls.clear()
    out_no = fetch_history_dataset.fetch_real_oos_dataset(days=90, out_dir=tmp_path / "no_liq", with_liquidation=False)
    ds_no = load_dataset(out_no)
    assert liq_calls == []
    assert ds_no["liq_15m"] == []
    assert ds_no["liq_4h"] == []
    assert ds_no["meta"]["liq_15m_bars"] == 0
    assert ds_no["meta"]["liq_4h_bars"] == 0
    assert ds_no["meta"]["liquidation_start_utc"] is None
    assert ds_no["meta"]["liquidation_end_utc"] is None


def test_run_mechanical_backtest_start_after_ms_preserves_warmup_and_filters_window(tmp_path, monkeypatch):
    params = json.loads(PARAMS_FILE.read_text(encoding="utf-8"))
    # 35 days = 50,400 1m bars -> ~26.7d warm-up + ~8.3d active window
    ds = generate_calibrated_regime(params, seed=42, n_bars=50_400, inject_events=False)
    end_1m_ms = max(int(r[0]) for r in ds["candles_1m"])
    start_after_ms = end_1m_ms - 4 * 86_400_000

    full_bt = backtest_rules.run_mechanical_backtest(ds, strategies=("always_long",), cadence_minutes=60, seed=42)
    win_bt = backtest_rules.run_mechanical_backtest(
        ds,
        strategies=("always_long",),
        cadence_minutes=60,
        seed=42,
        start_after_ms=start_after_ms,
    )

    assert 0 < win_bt["total_slots"] < full_bt["total_slots"]
    assert win_bt["start_after_ms"] == start_after_ms
    eq_curve = win_bt["strategies"]["always_long"]["equity_curve"]
    assert all(pt[0] >= start_after_ms for pt in eq_curve)

    # Verify CLI --last-days wiring maps cleanly to start_after_ms = end_1m_ms - last_days * 86_400_000
    ds_dir = write_dataset(tmp_path / "ds", ds["candles_1m"], funding=ds["funding"], meta=ds["meta"])
    out_json = tmp_path / "bt.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["backtest_rules.py", "--dataset", str(ds_dir), "--cadence", "120", "--last-days", "4", "--out", str(out_json)],
    )
    backtest_rules.main()
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["start_after_ms"] == start_after_ms
    assert saved["total_slots"] > 0


def test_eval_no_liquidation_real_liq_and_ab_comparison_html():
    params = json.loads(PARAMS_FILE.read_text(encoding="utf-8"))
    ds = generate_calibrated_regime(params, seed=42, n_bars=43_200, inject_events=False)
    # Attach real-shaped 15m/4h liquidation series so REAL_BINANCE_FAPI path is exercised
    t0 = int(ds["candles_1m"][0][0])
    n_end = int(ds["candles_1m"][-1][0])
    ds["liq_15m"] = [
        {"timestamp": ts, "sumOpenInterestValue": 1_200_000_000.0, "longShortRatio": 1.25, "buySellRatio": 1.08}
        for ts in range(t0, n_end + 1, 900_000)
    ]
    ds["liq_4h"] = [
        {"timestamp": ts, "sumOpenInterestValue": 1_200_000_000.0, "longShortRatio": 1.25, "buySellRatio": 1.08}
        for ts in range(t0, n_end + 1, 14_400_000)
    ]

    ev_no_liq = eval_models.run_evaluation(
        ds, mode="dry-run", count=6, golden=2, split_recent_days=4, cadence_minutes=60, seed=42, liquidation_enabled=False,
    )
    assert ev_no_liq["liquidation_enabled"] is False
    assert ev_no_liq["scenarios"][0]["subagents"]["liquidation_heatmap"] is None

    ev_with_liq = eval_models.run_evaluation(
        ds,
        mode="dry-run",
        count=3,
        golden=2,
        only_last_days=4,
        exact_timestamps=[s["t_ms"] for s in ev_no_liq["scenarios"]],
        cadence_minutes=60,
        seed=42,
        liquidation_enabled=True,
    )
    assert ev_with_liq["liquidation_enabled"] is True
    assert ev_with_liq["liquidation_source"] == "REAL_BINANCE_FAPI"

    ab = eval_models.build_ab_comparison(ev_no_liq, ev_with_liq)
    assert ab["matched_snapshots"] == len(ev_with_liq["scenarios"])
    assert "defensive" in ab["strategies"] and "greedy" in ab["strategies"]

    ab_html = render_report.render_ab_comparison_html(ab)
    assert "INDEPENDENT 30-DAY LIQUIDATION A/B COMPARISON" in ab_html
    assert "Interactive Side-by-Side Scenario Inspector" in ab_html


def test_eval_live_stops_early_on_consecutive_tier3_outages(tmp_path, monkeypatch):
    params = json.loads(PARAMS_FILE.read_text(encoding="utf-8"))
    ds = generate_calibrated_regime(params, seed=42, n_bars=43_200, inject_events=False)

    calls = {"count": 0}

    def fake_cascade(*args, **kwargs):
        calls["count"] += 1
        raise eval_models.ModelQuotaError("tier_3_wide unavailable after cooldown rounds: HTTP 503")

    monkeypatch.setattr(eval_models.agents, "make_client", lambda api_key: object())
    monkeypatch.setattr(eval_models, "_call_tier3_with_cascade", fake_cascade)

    with pytest.raises(RuntimeError, match="Stopping early: tier_3_wide unavailable for 2 consecutive calls"):
        eval_models.run_evaluation(
            ds,
            mode="live",
            count=6,
            golden=0,
            cadence_minutes=60,
            seed=42,
            max_calls=50,
            cache_dir=tmp_path / "cache",
            liquidation_enabled=False,
        )

    assert calls["count"] == 2


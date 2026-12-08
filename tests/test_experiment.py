"""Offline tests for the paired-arm Experiment Layer (arms P, NL, RAW, M, B, shadow resolver, report, CLI)."""

from datetime import datetime, timedelta, timezone
import json

import pandas as pd
import pytest
from google.genai import errors

from btc_cli import config, data, experiment, experiment_report, storage
from tests.helpers import manager_report, read_json, tech_report, vol_report


def _liq_report(bias: str = "BULLISH") -> dict[str, str]:
    return {
        "general_analysis": "Short pool sits above price; longs remain balanced.",
        "nearest_15m_nodes": "ABOVE: $68,500 (+2.3%) | BELOW: $66,100 (-1.3%) | IMBALANCE: UPSIDE_POOL",
        "nearest_4h_nodes": "ABOVE: $70,000 (+4.5%) | BELOW: $64,500 (-3.7%) | IMBALANCE: UPSIDE_POOL",
        "crowding_and_squeeze": "CROWDING: CROWDED_SHORTS | FUNDING: +0.0010% | RISK: SQUEEZE_RISK",
        "bias": bias,
    }


def _replies_for_arms(
    *,
    include_m: bool = False,
    p_def: str = "GO LONG",
    p_greed: str = "GO LONG",
    nl_def: str = "SIT ON HANDS",
    nl_greed: str = "GO LONG",
    raw_def: str = "GO LONG",
    raw_greed: str = "SIT ON HANDS",
    m_def: str = "GO LONG",
    m_greed: str = "SIT ON HANDS",
) -> list[str]:
    script = [
        json.dumps(tech_report("BULLISH")),
        json.dumps(vol_report("BULLISH", "TARGET: 68500.00 | DISTANCE: 2.2%")),
        json.dumps(_liq_report("BULLISH")),
        json.dumps(manager_report(p_def, "defensive")),
        json.dumps(manager_report(p_greed, "greedy")),
        json.dumps(manager_report(nl_def, "defensive")),
        json.dumps(manager_report(nl_greed, "greedy")),
        json.dumps(manager_report(raw_def, "defensive")),
        json.dumps(manager_report(raw_greed, "greedy")),
    ]
    if include_m:
        script.extend([
            json.dumps(manager_report(m_def, "defensive")),
            json.dumps(manager_report(m_greed, "greedy")),
        ])
    return script


@pytest.fixture
def mock_liquidation_feed(monkeypatch, exchange):
    """Serve offline futures OI/ratio inputs without touching the network."""
    def fake_inputs(symbol: str = "BTC/USDT:USDT", timeframe: str = "15m", limit=None, client=None, now_ms=None):
        rows = exchange.candles[timeframe]
        df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df = data.filter_closed_candles(df, timeframe, now_ms=now_ms)
        ts = df["timestamp"].tolist()
        oi = pd.DataFrame([{"timestamp": t, "sumOpenInterestValue": 1_000_000_000.0 + idx * 1_000_000.0} for idx, t in enumerate(ts)])
        ls = pd.DataFrame([{"timestamp": t, "longShortRatio": 1.2} for t in ts])
        tk = pd.DataFrame([{"timestamp": t, "buySellRatio": 1.1} for t in ts])
        return {"ohlcv": df, "oi": oi, "top_ls": ls, "taker": tk, "funding_rate": 0.0001}

    monkeypatch.setattr(data, "fetch_liquidation_inputs", fake_inputs)


def test_gated_cycle_runs_9_flash_lite_calls_without_m_and_11_with_m(
    run_cli, gemini, mock_liquidation_feed, monkeypatch, tmp_path
):
    monkeypatch.setattr(config, "EXPERIMENT_ENABLED", True)
    monkeypatch.setattr(config, "EXPERIMENT_ARM_M_DAILY_BUDGET_PER_MODEL", 0)
    gemini.script = _replies_for_arms(include_m=False)

    out = run_cli("run")
    assert out.exit_code == 0, out.output
    assert len(gemini.calls) == 9
    assert gemini.models_used() == ["gemini-3.5-flash-lite"] * 9

    # Now enable arm M budget in a fresh cycle/dir
    monkeypatch.setattr(config, "EXPERIMENT_ARM_M_DAILY_BUDGET_PER_MODEL", 20)
    monkeypatch.setattr(config, "EXPERIMENT_ID", "study-with-m")
    gemini.calls.clear()
    gemini.script = _replies_for_arms(include_m=True)
    # Clear paper ledgers so cycle runs cleanly on both strategies too
    for s in ("defensive", "greedy"):
        lp = storage.ledger_path(s, "BTC/USDT:USDT")
        if lp.exists():
            lp.unlink()

    out2 = run_cli("run")
    assert out2.exit_code == 0, out2.output
    assert len(gemini.calls) == 11
    assert gemini.models_used() == (["gemini-3.5-flash-lite"] * 9) + ["gemini-4-hydrogen", "gemini-4-hydrogen"]

    # Check prompts for NL (no liquidation) vs RAW (raw map injected)
    assert "DISABLED (operating in 2-subagent no-liquidation mode" in gemini.calls[5]["contents"]
    assert "Liquidation Heatmap Data (RAW, no observer agent):" in gemini.calls[7]["contents"]

    exp_dir = tmp_path / "output_alpha" / "experiment" / "study-with-m"
    cycles = experiment.read_jsonl(exp_dir / "cycles.jsonl")
    decisions = experiment.read_jsonl(exp_dir / "decisions.jsonl")
    assert len(cycles) == 1
    # P(2) + NL(2) + RAW(2) + M(2) + B(4) = 12 decisions
    assert len(decisions) == 12


def test_experiment_runs_even_when_both_paper_strategies_have_open_positions(
    run_cli, gemini, exchange, mock_liquidation_feed, monkeypatch, tmp_path
):
    monkeypatch.setattr(config, "EXPERIMENT_ENABLED", True)
    monkeypatch.setattr(config, "EXPERIMENT_ARM_M_DAILY_BUDGET_PER_MODEL", 0)

    # Pre-seed BOTH defensive and greedy ledgers with recent OPEN positions
    now_iso = "2026-10-01T11:55:00Z"
    open_ts = datetime(2026, 10, 1, 11, 55, tzinfo=timezone.utc).timestamp()
    for s in ("defensive", "greedy"):
        storage.ensure_strategy_dir(s)
        storage.write_ledger(storage.ledger_path(s, "BTC/USDT:USDT"), {
            "symbol": "BTC/USDT:USDT",
            "status": "OPEN",
            "verdict": "GO LONG",
            "entry_timestamp": open_ts,
            "entry_time_utc": now_iso,
            "entry_price": 66900.0,
            "stop_loss": 65000.0,
            "take_profit": 72000.0,
            "position_size_usd": 3500.0,
            "risk_usd": 100.0,
            "risk_reward_ratio": 2.5,
            "trade_id": f"SEED-{s}",
        })
    # Provide non-triggering 1m bar so check_open_positions sees them stay OPEN
    open_min_ms = (int(open_ts) // 60) * 60_000
    exchange.candles["1m"] = [
        [open_min_ms, 66900.0, 67000.0, 66800.0, 66950.0, 10.0],
        [open_min_ms + 60_000, 66950.0, 67050.0, 66850.0, 67000.0, 10.0],
    ]

    gemini.script = _replies_for_arms(include_m=False)
    out = run_cli("run")
    assert out.exit_code == 0, out.output
    assert len(gemini.calls) == 9

    # Open paper ledgers stay untouched (still SEED-*)
    for s in ("defensive", "greedy"):
        assert read_json(storage.ledger_path(s, "BTC/USDT:USDT"))["trade_id"] == f"SEED-{s}"

    # Paired decisions still recorded (P(2) + NL(2) + RAW(2) + B(4) = 10)
    decisions = experiment.read_jsonl(tmp_path / "output_alpha" / "experiment" / config.EXPERIMENT_ID / "decisions.jsonl")
    assert len(decisions) == 10


def test_arm_m_respects_budget_and_never_falls_back_to_flash_lite(
    run_cli, clock, gemini, mock_liquidation_feed, monkeypatch, tmp_path
):
    monkeypatch.setattr(config, "EXPERIMENT_ENABLED", True)
    monkeypatch.setattr(config, "EXPERIMENT_ARM_M_DAILY_BUDGET_PER_MODEL", 2)
    monkeypatch.setattr(config, "EXPERIMENT_ARM_M_MODELS", ("gemini-4-hydrogen",))

    # Cycle 1: Arm M model hits 429 daily quota (retryDelay > max_retry_wait_seconds) -> must NOT cascade to flash-lite
    quota_429 = errors.ClientError(429, {"error": {
        "code": 429, "message": "quota exceeded", "status": "RESOURCE_EXHAUSTED",
        "details": [
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
                {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "quotaValue": "20"},
            ]},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "120s"},
        ],
    }})
    gemini.script = _replies_for_arms(include_m=False, p_def="SIT ON HANDS", p_greed="SIT ON HANDS") + [quota_429]

    out = run_cli("run")
    assert out.exit_code == 0, out.output
    # 9 Flash-Lite + 1 attempted M defensive call (marks gemini-4-hydrogen exhausted) + 0 M greedy call + NO flash-lite fallback!
    assert len(gemini.calls) == 10
    assert gemini.calls[-1]["model"] == "gemini-4-hydrogen"

    decisions = experiment.read_jsonl(tmp_path / "output_alpha" / "experiment" / config.EXPERIMENT_ID / "decisions.jsonl")
    m_rows = [d for d in decisions if d["arm"] == "M"]
    assert len(m_rows) == 2
    assert all(r["action"] == "SKIPPED_ERROR" for r in m_rows)

    # Advance to next PT day: 1 successful M cycle (2 calls) exhausts budget=2 -> next cycle same day skips M
    clock.advance(24 * 3600)
    monkeypatch.setattr(config, "EXPERIMENT_ID", "budget-cap")
    gemini.calls.clear()
    gemini.script = _replies_for_arms(include_m=True, p_def="SIT ON HANDS", p_greed="SIT ON HANDS")
    out2 = run_cli("run")
    assert out2.exit_code == 0, out2.output
    assert len(gemini.calls) == 11

    gemini.calls.clear()
    gemini.script = _replies_for_arms(include_m=False, p_def="SIT ON HANDS", p_greed="SIT ON HANDS")
    out3 = run_cli("run")
    assert out3.exit_code == 0, out3.output
    assert len(gemini.calls) == 9
    assert all(c["model"] == "gemini-3.5-flash-lite" for c in gemini.calls)


def test_arm_b_baselines_are_deterministic_and_zero_ai_calls():
    data_4h = {
        "price": 70000.0, "ema_34": 70200.0, "ema_89": 69800.0, "ema_144": 69000.0,
    }
    data_15m = {
        "price": 70100.0, "ema_34": 70050.0, "ema_89": 69900.0, "ema_144": 69500.0,
    }
    b1 = experiment.evaluate_baselines(
        data_4h, data_15m, tech_report("BULLISH"), vol_report("BULLISH"), "exp-1", "20261001T120000Z-BTCUSDTUSDT"
    )
    b2 = experiment.evaluate_baselines(
        data_4h, data_15m, tech_report("BULLISH"), vol_report("BULLISH"), "exp-1", "20261001T120000Z-BTCUSDTUSDT"
    )
    assert b1 == b2
    assert b1["B:trend_4h"] == "GO LONG"
    assert b1["B:ema_cross"] == "GO LONG"
    assert b1["B:consensus"] == "GO LONG"
    assert b1["B:random"] in ("GO LONG", "GO SHORT")


def test_shadow_resolver_scores_outcomes_and_4h_hit_rate_idempotently(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "EXPERIMENT_ID", "resolve-test")
    exp_dir = experiment.experiment_dir("resolve-test")
    entry_dt = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)
    entry_ms = int(entry_dt.timestamp() * 1000)

    decisions = [
        {
            "decision_id": "c1:P:defensive",
            "cycle_id": "c1",
            "timestamp_utc": "2026-10-01T12:00:00Z",
            "experiment_id": "resolve-test",
            "strategy_version": "0.4",
            "symbol": "BTC/USDT:USDT",
            "arm": "P",
            "strategy": "defensive",
            "verdict": "GO LONG",
            "action": "SHADOW_OPEN",
            "trade": {
                "symbol": "BTC/USDT:USDT",
                "status": "OPEN",
                "verdict": "GO LONG",
                "entry_timestamp": entry_dt.timestamp(),
                "entry_time_utc": "2026-10-01T12:00:00Z",
                "entry_price": 70000.0,
                "stop_loss": 68000.0,
                "take_profit": 74000.0,
                "position_size_usd": 3500.0,
                "risk_usd": 100.0,
            },
        },
        {
            "decision_id": "c1:NL:defensive",
            "cycle_id": "c1",
            "timestamp_utc": "2026-10-01T12:00:00Z",
            "experiment_id": "resolve-test",
            "strategy_version": "0.4",
            "symbol": "BTC/USDT:USDT",
            "arm": "NL",
            "strategy": "defensive",
            "verdict": "GO SHORT",
            "action": "SHADOW_OPEN",
            "trade": {
                "symbol": "BTC/USDT:USDT",
                "status": "OPEN",
                "verdict": "GO SHORT",
                "entry_timestamp": entry_dt.timestamp(),
                "entry_time_utc": "2026-10-01T12:00:00Z",
                "entry_price": 70000.0,
                "stop_loss": 72000.0,
                "take_profit": 66000.0,
                "position_size_usd": 3500.0,
                "risk_usd": 100.0,
            },
        },
    ]
    for row in decisions:
        experiment.append_jsonl(exp_dir / "decisions.jsonl", row)

    # 250 minutes of 1m candles: hits 72000 / 74000+ at minute 10
    candles = []
    for i in range(260):
        ts = entry_ms + i * 60_000
        if i == 0:
            candles.append([ts, 70000.0, 70100.0, 69900.0, 70050.0, 10.0])
        elif i == 10:
            candles.append([ts, 71000.0, 74200.0, 70900.0, 74100.0, 20.0])
        else:
            candles.append([ts, 71000.0, 71200.0, 70800.0, 71100.0, 10.0])

    s1 = experiment.resolve_shadow_trades(
        experiment_id="resolve-test",
        now_ms=entry_ms + 260 * 60_000,
        candle_fetcher=lambda sym, since, end: candles,
        tick_fetcher=lambda sym, m_ts: [],
        funding_fetcher=lambda sym, s_ms, e_ms: [],
    )
    assert s1 == {"checked": 2, "newly_resolved": 2, "still_open": 0, "already_resolved": 0}

    resolved = experiment.read_jsonl(exp_dir / "resolved.jsonl")
    by_id = {r["decision_id"]: r for r in resolved}
    assert by_id["c1:P:defensive"]["result"] == "WIN"
    assert by_id["c1:P:defensive"]["dir_hit_4h"] is True
    assert by_id["c1:NL:defensive"]["result"] == "LOSS"
    assert by_id["c1:NL:defensive"]["dir_hit_4h"] is False

    # Repeat call must be completely idempotent
    s2 = experiment.resolve_shadow_trades(
        experiment_id="resolve-test",
        now_ms=entry_ms + 260 * 60_000,
        candle_fetcher=lambda sym, since, end: candles,
    )
    assert s2 == {"checked": 0, "newly_resolved": 0, "still_open": 0, "already_resolved": 2}
    assert len(experiment.read_jsonl(exp_dir / "resolved.jsonl")) == 2


def test_experiment_stats_report_html_and_cli_commands(run_cli, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "EXPERIMENT_ID", "cli-exp")
    exp_dir = experiment.experiment_dir("cli-exp")

    # Seed 2 days of paired P, M, and B:trend_4h decisions (0 resolved for M-vs-P still computes agreement!)
    rows = []
    res_rows = []
    for day_idx, ts in enumerate(["2026-10-01T12:00:00Z", "2026-10-02T12:00:00Z"]):
        cid = f"c-{day_idx}"
        sample_trade = {
            "symbol": "BTC/USDT:USDT", "verdict": "GO LONG", "entry_time_utc": ts,
            "entry_price": 70000.0, "stop_loss": 68000.0, "take_profit": 74000.0,
            "position_size_usd": 3500.0, "risk_usd": 100.0,
        }
        rows.extend([
            {
                "decision_id": f"{cid}:P:defensive", "cycle_id": cid, "timestamp_utc": ts,
                "experiment_id": "cli-exp", "symbol": "BTC/USDT:USDT", "arm": "P", "strategy": "defensive",
                "verdict": "GO LONG", "action": "SHADOW_OPEN", "rejection_reason": None, "trade": sample_trade,
            },
            {
                "decision_id": f"{cid}:M:defensive", "cycle_id": cid, "timestamp_utc": ts,
                "experiment_id": "cli-exp", "symbol": "BTC/USDT:USDT", "arm": "M", "strategy": "defensive",
                "verdict": "GO LONG" if day_idx == 0 else "SIT ON HANDS",
                "action": "SHADOW_OPEN" if day_idx == 0 else "SIT_ON_HANDS",
                "rejection_reason": None, "trade": sample_trade if day_idx == 0 else None,
            },
            {
                "decision_id": f"{cid}:B:trend_4h:baseline", "cycle_id": cid, "timestamp_utc": ts,
                "experiment_id": "cli-exp", "symbol": "BTC/USDT:USDT", "arm": "B:trend_4h", "strategy": "baseline",
                "verdict": "GO LONG", "action": "SHADOW_OPEN", "rejection_reason": None, "trade": sample_trade,
            },
        ])
        res_rows.extend([
            {"decision_id": f"{cid}:P:defensive", "result": "WIN", "r_multiple": 1.8, "dir_hit_4h": True},
            {"decision_id": f"{cid}:B:trend_4h:baseline", "result": "LOSS", "r_multiple": -1.0, "dir_hit_4h": False},
        ])
    res_rows.append({"decision_id": "c-0:M:defensive", "result": "WIN", "r_multiple": 1.8, "dir_hit_4h": True})

    for r in rows:
        experiment.append_jsonl(exp_dir / "decisions.jsonl", r)
    for r in res_rows:
        experiment.append_jsonl(exp_dir / "resolved.jsonl", r)

    stats = experiment_report.compute_experiment_stats(rows, res_rows, n_boot=200)
    assert stats["total_cycles"] == 2
    q3 = [c for c in stats["comparisons"] if c["question"] == "Q3"]
    assert len(q3) == 1
    assert q3[0]["agreement_pct"] == 50.0
    q1 = [c for c in stats["comparisons"] if c["label"] == "P (defensive) vs B:trend_4h"][0]
    assert q1["delta_r"] == pytest.approx(2.8)
    assert q1["ci_low"] is not None and q1["ci_high"] is not None

    # CLI status + report
    out_status = run_cli("experiment", "status")
    assert out_status.exit_code == 0, out_status.output
    assert "Experiment cli-exp" in out_status.output

    out_report = run_cli("experiment", "report")
    assert out_report.exit_code == 0, out_report.output
    report_path = exp_dir / "report.html"
    assert report_path.exists()
    html_text = report_path.read_text(encoding="utf-8")
    assert "LIVE PAPER STUDY" in html_text
    assert "<script src=" not in html_text
    assert "https://" not in html_text and "http://" not in html_text

    # CLI resolve with empty pending set exits cleanly
    out_resolve = run_cli("experiment", "resolve")
    assert out_resolve.exit_code == 0, out_resolve.output
    assert "already_resolved=5" in out_resolve.output

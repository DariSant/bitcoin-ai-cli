"""End-to-end offline tests for the v2 autonomous `run` cycle (3 subagents -> Orchestrator -> Operator)."""

import json

import pandas as pd
import pytest
from google.genai import errors

from btc_cli import config, data, storage
from tests.helpers import cycle_replies, manager_report, read_json, stub_liquidation_feed, tech_report, vol_report
from tests.conftest import load_candles


def _liq_report(bias: str = "BULLISH") -> dict[str, str]:
    return {
        "general_analysis": "Short pool sits above price; longs remain balanced.",
        "nearest_15m_nodes": "ABOVE: $68,500 (+2.3%) | BELOW: $66,100 (-1.3%) | IMBALANCE: UPSIDE_POOL",
        "nearest_4h_nodes": "ABOVE: $70,000 (+4.5%) | BELOW: $64,500 (-3.7%) | IMBALANCE: UPSIDE_POOL",
        "crowding_and_squeeze": "CROWDING: CROWDED_SHORTS | FUNDING: +0.0010% | RISK: SQUEEZE_RISK",
        "bias": bias,
    }


def _script_replies(def_verdict: str = "GO LONG", greed_verdict: str = "SIT ON HANDS") -> list[str]:
    return [
        json.dumps(tech_report("BULLISH")),
        json.dumps(vol_report("BULLISH", "TARGET: 68500.00 | DISTANCE: 2.2%")),
        json.dumps(_liq_report("BULLISH")),
        json.dumps(manager_report(def_verdict, "defensive")),
        json.dumps(manager_report(greed_verdict, "greedy")),
    ]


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


def test_autonomous_run_cycle_routes_4_tiers_writes_schema_v2_and_opens_single_ledger(run_cli, gemini, mock_liquidation_feed, tmp_path):
    # FROZEN_UTC = 2026-10-01 12:00Z = 14:00 Europe/Paris (core_peak window!)
    gemini.script = _script_replies(def_verdict="GO LONG", greed_verdict="SIT ON HANDS")

    out = run_cli("run")

    assert out.exit_code == 0, out.output
    # 3 subagents (tier_2: gemini-3.6-flash) + 2 orchestrators (tier_0: gemini-4-hydrogen)
    assert gemini.models_used() == [
        "gemini-3.6-flash",
        "gemini-3.6-flash",
        "gemini-3.6-flash",
        "gemini-4-hydrogen",
        "gemini-4-hydrogen",
    ]
    assert "Liquidation Heatmap Observer" in out.output
    assert "Defensive Orchestrator Synthesis" in out.output
    assert "Greedy Orchestrator Synthesis" in out.output

    # Single ledger written in output_alpha with sanitized symbol filename
    ledger_file = tmp_path / "output_alpha" / "defensive" / "BTC_USDT_USDT_paper_ledger.json"
    assert ledger_file.exists()
    assert not (tmp_path / "output_alpha" / "greedy" / "BTC_USDT_USDT_paper_ledger.json").exists()
    assert not (tmp_path / "output_beta").exists()

    ledger_data = read_json(ledger_file)
    assert ledger_data["schema_version"] == config.SCHEMA_VERSION
    assert ledger_data["verdict"] == "GO LONG"
    assert ledger_data["market_type"] == "future"

    # Schema v2 analysis & O(1) latest.json pointer
    pointer = read_json(tmp_path / "output_alpha" / "analyze" / "defensive" / "latest.json")
    assert pointer["analysis"]["metadata"]["quota_window"] == "core_peak"
    assert set(pointer["analysis"]["subagents"]) == {"technical", "volume_liquidity", "liquidation_heatmap"}
    assert pointer["analysis"]["orchestrator_synthesis"]["final_verdict"] == "GO LONG"

    # Heartbeat last_run.json
    heartbeat = read_json(tmp_path / "last_run.json")
    assert heartbeat["status"] == "OK"
    assert heartbeat["quota_window"] == "core_peak"
    assert heartbeat["strategies"]["defensive"]["action"] == "OPENED"
    assert heartbeat["strategies"]["greedy"]["action"] == "SIT_ON_HANDS"


def test_quota_429_cascades_down_tiers_and_never_switches_to_output_beta(run_cli, gemini, mock_liquidation_feed, tmp_path):
    quota_429 = errors.ClientError(429, {"error": {
        "code": 429, "message": "quota exceeded", "status": "RESOURCE_EXHAUSTED",
        "details": [
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
                {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "quotaValue": "20"},
            ]},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "3600s"},
        ],
    }})
    r = _script_replies("GO LONG", "SIT ON HANDS")
    # Defensive Orchestrator hits 429 on gemini-4-hydrogen -> cascades to gemini-3.8-flash; Greedy also uses 3.8-flash
    gemini.script = [r[0], r[1], r[2], quota_429, r[3], r[4]]

    out = run_cli("run")

    assert out.exit_code == 0, out.output
    assert gemini.models_used() == [
        "gemini-3.6-flash",
        "gemini-3.6-flash",
        "gemini-3.6-flash",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.8-flash",
    ]
    # Single ledger stays in output_alpha (never output_beta!)
    assert (tmp_path / "output_alpha" / "defensive" / "BTC_USDT_USDT_paper_ledger.json").exists()
    assert not (tmp_path / "output_beta").exists()

    heartbeat = read_json(tmp_path / "last_run.json")
    assert len(heartbeat["model_alerts"]) == 1
    assert heartbeat["model_alerts"][0]["model"] == "gemini-4-hydrogen"


def test_open_positions_skip_ai_then_close_and_reanalyze_when_target_hits(run_cli, gemini, exchange, clock, mock_liquidation_feed, tmp_path):
    entry_min_ms = (int(clock.epoch * 1000) // 60_000) * 60_000
    exchange.candles["1m"] = [
        [entry_min_ms, 66819.0, 66900.0, 66700.0, 66850.0, 5.0],
        [entry_min_ms + 60_000, 66850.0, 66950.0, 66800.0, 66900.0, 5.0],
    ]
    gemini.script = _script_replies("GO LONG", "GO LONG")
    assert run_cli("run").exit_code == 0

    # Second run while both trades are OPEN -> 0 Gemini calls
    clock.advance(180)
    out2 = run_cli("run")
    assert out2.exit_code == 0
    assert "Skipping AI cycle" in out2.output
    assert read_json(tmp_path / "last_run.json")["status"] == "SKIPPED_OPEN_POSITIONS"

    # Price hits take profit on a subsequent closed 1m candle -> closes both trades and runs fresh analysis
    clock.advance(300)
    exchange.candles["1m"].extend([
        [entry_min_ms + 2 * 60_000, 66900.0, 69000.0, 66850.0, 68800.0, 20.0],
        [entry_min_ms + 3 * 60_000, 68800.0, 68900.0, 68700.0, 68850.0, 10.0],
    ])

    gemini.script = _script_replies("SIT ON HANDS", "SIT ON HANDS")
    out3 = run_cli("run")
    assert out3.exit_code == 0, out3.output
    assert "Trade Closed (DEFENSIVE): WIN" in out3.output
    assert "Trade Closed (GREEDY): WIN" in out3.output
    assert (tmp_path / "output_alpha" / "defensive" / "BTC_USDT_USDT_trade_history.json").exists()


def test_activity_gate_skips_before_any_gemini_call(run_cli, gemini, exchange, monkeypatch, tmp_path):
    # Force low 15m ATR volatility threshold so gate fails cleanly before Gemini
    monkeypatch.setattr(config, "ACTIVITY_GATE_ATR15_MIN_PCT", 5.0)

    out = run_cli("run")

    assert out.exit_code == 0, out.output
    assert "Market Activity Gate skipped cycle" in out.output
    assert "LOW_VOLATILITY_15M" in out.output
    assert gemini.calls == []
    hb = read_json(tmp_path / "last_run.json")
    assert hb["status"] == "GATE_SKIPPED"
    assert hb["strategies"]["defensive"]["action"] == "GATE_SKIPPED"
    decisions = (tmp_path / "output_alpha" / "decisions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(decisions) == 2
    assert json.loads(decisions[0])["action"] == "GATE_SKIPPED"


def test_invalid_subagent_stops_cycle_and_invalid_one_orchestrator_skips_only_that_strategy(run_cli, gemini, mock_liquidation_feed, tmp_path):
    # Invalid Liquidation Observer reply aborts cycle with exit 1
    gemini.script = [json.dumps(tech_report("BULLISH")), json.dumps(vol_report("BULLISH", "TARGET: 68500 | DISTANCE: 2%")), "{bad-json"]
    out = run_cli("run")
    assert out.exit_code == 1
    assert read_json(tmp_path / "last_run.json")["status"] == "ERROR"

    # Invalid Defensive Orchestrator skips only Defensive; Greedy still finishes and exit code is 1
    r = _script_replies("GO LONG", "SIT ON HANDS")
    gemini.script = [r[0], r[1], r[2], json.dumps({"final_verdict": "WRONG"}), r[4]]
    out2 = run_cli("run")
    assert out2.exit_code == 1
    hb = read_json(tmp_path / "last_run.json")
    assert hb["status"] == "PARTIAL_ERROR"
    assert hb["strategies"]["defensive"]["action"] == "SKIPPED_ERROR"
    assert hb["strategies"]["greedy"]["action"] == "SIT_ON_HANDS"


def test_run_command_respects_run_lock(run_cli, gemini, exchange, tmp_path):
    with storage.run_lock("held by another run"):
        out = run_cli("run")

    assert out.exit_code == 3
    assert "Another run is in progress" in out.output
    assert gemini.calls == [] and exchange.calls == []

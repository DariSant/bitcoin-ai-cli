"""Tests for the read-only information CLI commands: `status`, `history`, `last`."""

import json

from btc_cli import config, storage
from tests.helpers import cycle_replies, files_under, stub_liquidation_feed


def test_status_on_empty_directory_writes_zero_files_and_makes_no_network_calls(run_cli, exchange, gemini, tmp_path):
    out = run_cli("status")

    assert out.exit_code == 0, out.output
    assert "Bitcoin AI CLI Status" in out.output
    assert "Last Market Check: never" in out.output
    assert "Active Open Positions: none" in out.output
    assert "Realized P&L Summary (UTC)" in out.output
    assert exchange.calls == [] and gemini.calls == []
    assert files_under(tmp_path) == []  # strictly read-only, not even quota_state.json


def test_status_displays_last_check_open_trades_alerts_and_pnl(run_cli, gemini, exchange, clock, monkeypatch, tmp_path):
    stub_liquidation_feed(monkeypatch, exchange)
    gemini.script = cycle_replies("GO LONG", "SIT ON HANDS")
    assert run_cli("run").exit_code == 0

    # Add closed trade history across today + earlier this month
    hist_path = storage.history_path("defensive", "BTC/USDT:USDT")
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(
        json.dumps([
            {
                "symbol": "BTC/USDT:USDT",
                "strategy": "defensive",
                "verdict": "GO LONG",
                "result": "WIN",
                "pnl_net": 150.0,
                "r_multiple": 1.5,
                "resolved_at_utc": "2026-10-01T08:00:00Z",
                "strategy_version": "0.2",
            },
            {
                "symbol": "BTC/USDT:USDT",
                "strategy": "defensive",
                "verdict": "GO SHORT",
                "result": "LOSS",
                "pnl_net": -100.0,
                "r_multiple": -1.0,
                "resolved_at_utc": "2026-09-15T10:00:00Z",
                "strategy_version": "0.2",
            },
        ]),
        encoding="utf-8",
    )
    clock.advance(15 * 60)  # 15m elapsed since last run

    out = run_cli("status")

    assert out.exit_code == 0, out.output
    assert "15m ago (2026-10-01T12:00:00Z)" in out.output
    assert "Active Open Positions" in out.output
    assert "GO LONG" in out.output
    assert "+$150.00" in out.output
    assert "+$50.00" in out.output


def test_status_reports_damaged_ledger_without_touching_bytes(run_cli, tmp_path):
    damaged = storage.ledger_path("defensive", "BTC/USDT:USDT")
    damaged.parent.mkdir(parents=True, exist_ok=True)
    damaged.write_bytes(b"{broken-ledger")

    out = run_cli("status")

    assert out.exit_code == 0, out.output
    assert "Alerts & Warnings" in out.output
    assert "Damaged defensive ledger" in out.output
    assert damaged.read_bytes() == b"{broken-ledger"


def test_history_sorts_newest_first_and_filters_by_strategy(run_cli, tmp_path):
    def_hist = storage.history_path("defensive", "BTC/USDT:USDT")
    greed_hist = storage.history_path("greedy", "BTC/USDT:USDT")
    def_hist.parent.mkdir(parents=True, exist_ok=True)
    greed_hist.parent.mkdir(parents=True, exist_ok=True)

    def_hist.write_text(json.dumps([{
        "symbol": "BTC/USDT:USDT", "verdict": "GO LONG", "result": "WIN",
        "pnl_net": 150.0, "r_multiple": 1.5, "resolved_at_utc": "2026-10-01T09:00:00Z", "strategy_version": "0.2",
    }]), encoding="utf-8")
    greed_hist.write_text(json.dumps([{
        "symbol": "BTC/USDT:USDT", "verdict": "GO SHORT", "result": "LOSS",
        "pnl_net": -100.0, "r_multiple": -1.0, "resolved_at_utc": "2026-10-01T11:00:00Z", "strategy_version": "0.2",
    }]), encoding="utf-8")

    out_all = run_cli("history")
    assert out_all.exit_code == 0, out_all.output
    assert out_all.output.index("GREEDY") < out_all.output.index("DEFENSIVE")

    out_def = run_cli("history", "--def")
    assert out_def.exit_code == 0, out_def.output
    assert "DEFENSIVE" in out_def.output
    assert "GREEDY" not in out_def.output


def test_last_reads_v2_and_legacy_v1_analyses(run_cli, gemini, exchange, monkeypatch, tmp_path):
    # Empty state gives helpful hint
    empty = run_cli("last")
    assert empty.exit_code == 0
    assert "Run `uv run app.py run`" in empty.output

    # Legacy v1 analysis works cleanly
    v1_path = tmp_path / "output_alpha" / "analyze" / "defensive" / "2026-10" / "20261001_100000_BTCUSDT_DEF_analysis.json"
    v1_path.parent.mkdir(parents=True, exist_ok=True)
    v1_path.write_text(json.dumps({
        "metadata": {"timestamp": "2026-10-01T10:00:00", "timestamp_utc": "2026-10-01T10:00:00Z", "symbol": "BTC/USDT", "schema_version": 1, "strategy_version": "0.2"},
        "agent_1_technical": {"general_analysis": "Legacy tech.", "bias": "BULLISH"},
        "agent_2_volume": {"general_analysis": "Legacy vol.", "bias": "BULLISH"},
        "agent_3_synthesis": {"executive_summary": "Legacy summary.", "final_verdict": "GO LONG"},
    }), encoding="utf-8")

    out_v1 = run_cli("last", "--def")
    assert out_v1.exit_code == 0, out_v1.output
    assert "Legacy summary." in out_v1.output

    # Fresh v2 run supersedes via latest.json and shows all 3 subagents + Orchestrator
    stub_liquidation_feed(monkeypatch, exchange)
    gemini.script = cycle_replies("SIT ON HANDS", "SIT ON HANDS")
    assert run_cli("run").exit_code == 0

    out_v2 = run_cli("last")
    assert out_v2.exit_code == 0, out_v2.output
    assert "Liquidation Heatmap Observer" in out_v2.output
    assert "Defensive Orchestrator Synthesis" in out_v2.output
    assert "Greedy Orchestrator Synthesis" in out_v2.output

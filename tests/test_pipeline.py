"""Pipeline-level isolation, damaged record protection, and directory independence (v2)."""

import json

from btc_cli import config, storage
from tests.helpers import cycle_replies, files_under, read_json, stub_liquidation_feed


def _damage_defensive_ledger(tmp_path):
    damaged = tmp_path / "output_alpha" / "defensive" / "BTC_USDT_USDT_paper_ledger.json"
    damaged.parent.mkdir(parents=True, exist_ok=True)
    damaged.write_text("{broken", encoding="utf-8")
    return damaged


def test_damaged_ledger_blocks_only_its_strategy_while_healthy_strategy_completes(run_cli, gemini, exchange, monkeypatch, tmp_path):
    stub_liquidation_feed(monkeypatch, exchange)
    damaged = _damage_defensive_ledger(tmp_path)
    gemini.script = cycle_replies(None, "GO LONG")

    out = run_cli("run")

    assert out.exit_code == 1, out.output
    assert gemini.script == []
    assert damaged.read_text(encoding="utf-8") == "{broken"
    assert read_json(tmp_path / "output_alpha" / "greedy" / "BTC_USDT_USDT_paper_ledger.json")["status"] == "OPEN"
    hb = read_json(tmp_path / "last_run.json")
    assert hb["status"] == "PARTIAL_ERROR"
    assert hb["strategies"]["defensive"]["position"] == "DAMAGED"
    assert hb["strategies"]["greedy"]["action"] == "OPENED"


def test_run_with_every_requested_strategy_damaged_makes_no_ai_calls(run_cli, gemini, tmp_path):
    _damage_defensive_ledger(tmp_path)

    out = run_cli("run", "--def")

    assert out.exit_code == 1, out.output
    assert gemini.calls == []
    assert "Skipping AI cycle" not in out.output


def test_starting_directory_does_not_affect_where_files_go(run_cli, gemini, exchange, monkeypatch, tmp_path):
    stub_liquidation_feed(monkeypatch, exchange)
    elsewhere = tmp_path / "started_here"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    gemini.script = cycle_replies("SIT ON HANDS", None)

    assert run_cli("run", "--def").exit_code == 0

    assert list(elsewhere.iterdir()) == []
    assert (tmp_path / "last_run.json").is_file()
    assert (tmp_path / "output_alpha" / "analyze" / "defensive" / "latest.json").is_file()


def test_invalid_orchestrator_reply_logs_raw_text_and_skips_only_that_strategy(run_cli, gemini, exchange, monkeypatch, tmp_path, caplog):
    stub_liquidation_feed(monkeypatch, exchange)
    r = cycle_replies("GO LONG", "GO LONG")
    broken = json.dumps({k: v for k, v in json.loads(r[3]).items() if k != "final_verdict"})
    gemini.script = [r[0], r[1], r[2], broken, r[4]]

    out = run_cli("run")

    assert out.exit_code == 1, out.output
    assert "Orchestrator (Defensive) gave an invalid reply (final_verdict: Field required)" in out.output
    assert broken in caplog.text
    assert not (tmp_path / "output_alpha" / "defensive" / "BTC_USDT_USDT_paper_ledger.json").exists()
    assert (tmp_path / "output_alpha" / "greedy" / "BTC_USDT_USDT_paper_ledger.json").exists()


def test_damaged_history_keeps_bytes_and_leaves_open_trade_untouched(run_cli, gemini, exchange, clock, monkeypatch, tmp_path):
    stub_liquidation_feed(monkeypatch, exchange)
    ledger_path = storage.ledger_path("defensive", "BTC/USDT:USDT")
    history_path = storage.history_path("defensive", "BTC/USDT:USDT")
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    entry_epoch = clock.epoch - 1800
    entry_min_ms = (int(entry_epoch * 1000) // 60_000) * 60_000
    exchange.candles["1m"] = [
        [entry_min_ms + i * 60_000, 67000.0, 69000.0 if i == 5 else 67200.0, 66950.0, 68800.0 if i == 5 else 67100.0, 10.0]
        for i in range(10)
    ]
    storage.write_ledger(ledger_path, {
        "symbol": "BTC/USDT:USDT",
        "status": "OPEN",
        "entry_timestamp": entry_epoch,
        "verdict": "GO LONG",
        "entry_price": 67000.0,
        "stop_loss": 66000.0,
        "take_profit": 68500.0,
        "position_size_usd": 6700.0,
    })
    history_path.write_text("{corrupt-history", encoding="utf-8")

    out = run_cli("run", "--def")

    assert out.exit_code == 1, out.output
    assert history_path.read_text(encoding="utf-8") == "{corrupt-history"
    assert read_json(ledger_path)["status"] == "OPEN"
    assert gemini.calls == []

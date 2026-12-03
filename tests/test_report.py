"""Unit tests for the pure P&L and status aggregation helpers (btc_cli.report)."""

from datetime import datetime, timezone

from btc_cli import report

NOW = datetime(2026, 12, 3, 18, 0, tzinfo=timezone.utc)


def test_summarize_trades_buckets_today_month_year_and_historic_in_utc():
    trades = [
        {"result": "WIN", "pnl_net": 150.0, "r_multiple": 1.5, "resolved_at_utc": "2026-12-03T10:00:00Z"},
        {"result": "LOSS", "pnl_net": -100.0, "r_multiple": -1.0, "resolved_at_utc": "2026-12-01T15:00:00Z"},
        {"result": "WIN", "pnl_usd": 200.0, "close_timestamp": datetime(2026, 11, 10, 12, 0, tzinfo=timezone.utc).timestamp()},
        {"result": "LOSS", "pnl_usd": -100.0, "resolved_at_utc": "2025-12-20T09:00:00Z"},
    ]
    summary = report.summarize_trades(trades, NOW)

    assert summary["today"] == {"trades": 1, "wins": 1, "losses": 0, "win_rate_pct": 100.0, "pnl_usd": 150.0, "r_total": 1.5}
    assert summary["month"] == {"trades": 2, "wins": 1, "losses": 1, "win_rate_pct": 50.0, "pnl_usd": 50.0, "r_total": 0.5}
    assert summary["year"] == {"trades": 3, "wins": 2, "losses": 1, "win_rate_pct": 66.7, "pnl_usd": 250.0, "r_total": 2.5}
    assert summary["historic"] == {"trades": 4, "wins": 2, "losses": 2, "win_rate_pct": 50.0, "pnl_usd": 150.0, "r_total": 1.5}


def test_empty_history_and_format_elapsed():
    summary = report.summarize_trades([], NOW)
    assert summary["historic"] == {"trades": 0, "wins": 0, "losses": 0, "win_rate_pct": None, "pnl_usd": 0.0, "r_total": 0.0}

    assert report.format_elapsed(None, NOW) == "never"
    assert report.format_elapsed("2026-12-03T17:59:30Z", NOW) == "<1m ago"
    assert report.format_elapsed("2026-12-03T17:42:00Z", NOW) == "18m ago"
    assert report.format_elapsed("2026-12-03T15:45:00Z", NOW) == "2h 15m ago"
    assert report.format_elapsed("2026-11-30T14:00:00Z", NOW) == "3d 4h ago"


def test_build_status_summary_combines_open_trades_and_histories():
    last_run = {"timestamp_utc": "2026-12-03T17:30:00Z", "status": "OK", "symbol": "BTC/USDT:USDT", "model_alerts": []}
    open_trades = {
        "defensive": [{
            "symbol": "BTC/USDT:USDT",
            "verdict": "GO LONG",
            "entry_price": 53000.0,
            "stop_loss": 52000.0,
            "take_profit": 55000.0,
            "risk_reward_ratio": 2.0,
            "position_size_usd": 5300.0,
            "entry_time_utc": "2026-12-03T16:00:00Z",
        }],
        "greedy": [],
    }
    histories = {
        "defensive": [{"result": "WIN", "pnl_net": 150.0, "r_multiple": 1.5, "resolved_at_utc": "2026-12-03T11:00:00Z"}],
        "greedy": [{"result": "LOSS", "pnl_net": -100.0, "r_multiple": -1.0, "resolved_at_utc": "2026-12-02T11:00:00Z"}],
    }
    summary = report.build_status_summary(last_run, open_trades, histories, None, NOW)
    assert summary["last_check_elapsed"] == "30m ago"
    assert len(summary["open_trades"]) == 1
    assert summary["open_trades"][0]["age"] == "2h 0m ago"
    assert summary["pnl"]["combined"]["month"]["pnl_usd"] == 50.0
    assert summary["pnl"]["combined"]["month"]["r_total"] == 0.5

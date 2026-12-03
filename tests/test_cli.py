"""CLI-level behaviour: run lock around `run`, read-only info commands, --help surface, and `mock`."""

import json
import shutil

import pytest

from btc_cli import storage, trade_operator
from tests.conftest import REPO_ROOT
from tests.helpers import files_under


def test_run_exits_3_and_does_nothing_while_another_run_holds_the_lock(run_cli, gemini, exchange, tmp_path):
    with storage.run_lock("held by the test"):
        out = run_cli("run")

    assert out.exit_code == 3, out.output
    assert "Another run is in progress (pid" in out.output
    assert "command 'held by the test'" in out.output
    assert "Nothing was done." in out.output
    assert exchange.calls == [] and gemini.calls == []
    assert files_under(tmp_path) == []


def test_the_lock_is_released_after_run_cycle(run_cli, monkeypatch, exchange, gemini):
    from tests.helpers import cycle_replies, stub_liquidation_feed

    stub_liquidation_feed(monkeypatch, exchange)
    gemini.script = cycle_replies("SIT ON HANDS", "SIT ON HANDS")
    assert run_cli("run").exit_code == 0

    with storage.run_lock("next run"):
        pass


@pytest.mark.parametrize("args", [("status",), ("history",), ("last",), ("mock", "missing.json")])
def test_read_only_and_mock_commands_ignore_the_lock_and_write_zero_files(args, run_cli, tmp_path):
    with storage.run_lock("held by the test"):
        out = run_cli(*args)

    assert out.exit_code != 3, out.output
    assert "Another run is in progress" not in out.output
    assert files_under(tmp_path) == []


def test_cli_help_lists_v2_commands_and_drops_retired_v1_commands(run_cli):
    import re

    out = run_cli("--help")
    assert out.exit_code == 0, out.output
    for cmd in ("run", "status", "history", "last", "check-setup", "mock"):
        assert re.search(rf"(?m)^\s*│\s*{re.escape(cmd)}\b", out.output), cmd
    for legacy in ("analyze", "operate", "auto", "ask", "commands"):
        assert not re.search(rf"\b{re.escape(legacy)}\b", out.output), legacy


@pytest.mark.parametrize("name", ["mock_long.json", "mock_short.json", "mock_floor.json"])
def test_mock_shows_the_same_ticket_operate_would_compute(name, run_cli, tmp_path):
    shutil.copytree(REPO_ROOT / "mock_json", tmp_path / "mock_json")
    payload = json.loads((tmp_path / "mock_json" / name).read_text(encoding="utf-8"))
    order = trade_operator.compute_order(
        payload["verdict"], payload["current_price"], payload["atr_14"], payload["agent_1_threat_level"], payload["agent_2_magnet_target"]
    )
    report = trade_operator.build_operator_report(payload["current_price"], order)

    out = run_cli("mock", name)

    assert out.exit_code == 0, out.output
    assert f"Stop Loss: ${report['stop_loss']:,.2f}" in out.output
    assert f"Take Profit: ${report['take_profit']:,.2f}" in out.output
    assert f"Position Size USD: ${report['position_size_usd']:,.2f}" in out.output

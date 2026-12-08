"""Offline tests for Healthchecks.io heartbeat client and `run` CLI integration."""

import logging

import httpx
import pytest

from btc_cli import heartbeat, storage
from tests.helpers import cycle_replies, stub_liquidation_feed

SECRET_UUID = "60686fdc-dead-beef-cafe-000000000000"
TEST_PING_URL = f"https://hc-ping.com/{SECRET_UUID}"


def test_unset_blank_or_invalid_url_makes_no_http_requests(monkeypatch, caplog):
    for bad in ("", "   ", "ftp://example.com/123", "not-a-url"):
        monkeypatch.setenv("HEALTHCHECKS_PING_URL", bad)
        with caplog.at_level(logging.WARNING):
            assert heartbeat.ping("success", "ok") is False

    monkeypatch.delenv("HEALTHCHECKS_PING_URL", raising=False)
    assert heartbeat.ping("start", "run BTC/USDT:USDT") is False


@pytest.mark.parametrize(
    ("kind", "expected_suffix"),
    [
        ("start", "/start"),
        ("success", ""),
        ("fail", "/fail"),
    ],
)
def test_ping_posts_to_expected_endpoint_with_utf8_body(kind, expected_suffix, monkeypatch):
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({
            "method": request.method,
            "url": str(request.url),
            "content_type": request.headers.get("content-type"),
            "body": request.content.decode("utf-8"),
        })
        return httpx.Response(200, text="OK")

    monkeypatch.setenv("HEALTHCHECKS_PING_URL", f"{TEST_PING_URL}/")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        ok = heartbeat.ping(kind, "status=OK\ndefensive: OPENED", client=client)

    assert ok is True
    assert seen == [{
        "method": "POST",
        "url": f"{TEST_PING_URL}{expected_suffix}",
        "content_type": "text/plain; charset=utf-8",
        "body": "status=OK\ndefensive: OPENED",
    }]


def test_transport_error_and_non_2xx_return_false_without_logging_secret_url(caplog):
    def failing_transport(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("network down", request=request)

    with caplog.at_level(logging.WARNING):
        with httpx.Client(transport=httpx.MockTransport(failing_transport)) as client:
            assert heartbeat.ping("fail", "boom", url=TEST_PING_URL, client=client) is False

    with caplog.at_level(logging.WARNING):
        with httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(503))) as client:
            assert heartbeat.ping("success", "ok", url=TEST_PING_URL, client=client) is False

    assert SECRET_UUID not in caplog.text
    assert "ConnectError" in caplog.text
    assert "HTTP 503" in caplog.text


def test_format_cycle_summary_handles_ok_gate_skipped_error_and_none():
    assert heartbeat.format_cycle_summary(None) == ""

    ok_summary = heartbeat.format_cycle_summary({
        "status": "OK",
        "symbol": "BTC/USDT:USDT",
        "quota_window": "core_peak",
        "strategies": {
            "defensive": {"action": "OPENED", "verdict": "GO LONG"},
            "greedy": {"action": "REJECTED", "verdict": "GO SHORT", "rejection_reason": "RR_TOO_LOW"},
        },
    })
    assert "status=OK symbol=BTC/USDT:USDT window=core_peak" in ok_summary
    assert "defensive: OPENED (GO LONG)" in ok_summary
    assert "greedy: REJECTED (GO SHORT) [RR_TOO_LOW]" in ok_summary

    err_summary = heartbeat.format_cycle_summary({
        "status": "ERROR",
        "symbol": "BTC/USDT:USDT",
        "quota_window": "off_peak",
        "strategies": {},
        "error": "subagent_technical_unreachable",
    })
    assert "error: subagent_technical_unreachable" in err_summary


def test_cli_run_sends_start_then_success_on_clean_cycle(run_cli, gemini, exchange, monkeypatch):
    stub_liquidation_feed(monkeypatch, exchange)
    gemini.script = cycle_replies("SIT ON HANDS", "SIT ON HANDS")
    pings: list[tuple[str, str]] = []
    monkeypatch.setattr(heartbeat, "ping", lambda kind="success", body="", **kw: pings.append((kind, body)) or True)

    out = run_cli("run")

    assert out.exit_code == 0, out.output
    assert [k for k, _ in pings] == ["start", "success"]
    assert "BTC/USDT:USDT" in pings[0][1]
    assert "status=OK" in pings[1][1]


def test_cli_run_sends_start_then_fail_when_cycle_errors(run_cli, gemini, exchange, monkeypatch):
    stub_liquidation_feed(monkeypatch, exchange)
    gemini.script = ["{not-valid-json"]
    pings: list[tuple[str, str]] = []
    monkeypatch.setattr(heartbeat, "ping", lambda kind="success", body="", **kw: pings.append((kind, body)) or True)

    out = run_cli("run")

    assert out.exit_code == 1
    assert [k for k, _ in pings] == ["start", "fail"]
    assert "status=ERROR" in pings[1][1]


def test_cli_run_sends_zero_pings_when_run_lock_is_held(run_cli, monkeypatch):
    pings: list[tuple[str, str]] = []
    monkeypatch.setattr(heartbeat, "ping", lambda kind="success", body="", **kw: pings.append((kind, body)) or True)

    with storage.run_lock("held by test"):
        out = run_cli("run")

    assert out.exit_code == 3
    assert pings == []

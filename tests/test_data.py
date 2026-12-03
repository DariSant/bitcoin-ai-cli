"""Market data access: one exchange object, a timeout, and retries for temporary errors only (AGENTS.md §5)."""

import ccxt
import httpx
import pandas as pd
import pytest

from btc_cli import config, data, storage
from tests.helpers import cycle_replies, read_json, stub_liquidation_feed


class Flaky:
    """Fails with the given errors in turn, then returns the value."""

    def __init__(self, *errors: Exception, value: str = "ok") -> None:
        self.errors = list(errors)
        self.value = value
        self.calls = 0

    def __call__(self) -> str:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return self.value


@pytest.mark.parametrize("error", [ccxt.RequestTimeout("t"), ccxt.DDoSProtection("rate"), ccxt.ExchangeNotAvailable("down"), ccxt.OnMaintenance("m")])
def test_temporary_network_errors_are_retried(error, exchange):
    call = Flaky(error, error)

    assert data.with_retries(call, "candles") == "ok"
    assert call.calls == 3
    assert exchange.sleeps == [2.0, 4.0]


def test_it_gives_up_after_the_configured_attempts(exchange):
    call = Flaky(*[ccxt.NetworkError("down")] * 5)

    with pytest.raises(data.MarketDataError, match="after 3 attempts"):
        data.with_retries(call, "candles")
    assert call.calls == 3


@pytest.mark.parametrize("error", [ccxt.BadSymbol("no such market"), ccxt.BadRequest("bad"), ccxt.ExchangeError("other")])
def test_permanent_exchange_errors_are_not_retried(error, exchange):
    call = Flaky(error)

    with pytest.raises(data.MarketDataError, match="Exchange error"):
        data.with_retries(call, "candles")
    assert call.calls == 1 and exchange.sleeps == []


def test_one_exchange_object_per_run_with_timeout_and_rate_limit(run_cli, exchange, gemini, monkeypatch):
    stub_liquidation_feed(monkeypatch, exchange)
    gemini.script = cycle_replies("SIT ON HANDS", "SIT ON HANDS")

    assert run_cli("run").exit_code == 0

    assert exchange.instances == 1
    assert exchange.options == [{"timeout": config.EXCHANGE_TIMEOUT_SECONDS * 1000, "enableRateLimit": True}]


def test_a_short_outage_while_checking_a_trade_is_ridden_out(run_cli, exchange, gemini, clock, monkeypatch, tmp_path):
    stub_liquidation_feed(monkeypatch, exchange)
    ledger_path = storage.ledger_path("defensive", "BTC/USDT:USDT")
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
    original = exchange.fetch_ohlcv
    failures = [ccxt.RequestTimeout("slow")]

    def flaky_fetch(*args, **kwargs):
        if failures:
            raise failures.pop()
        return original(*args, **kwargs)

    exchange.fetch_ohlcv = flaky_fetch
    gemini.script = cycle_replies("SIT ON HANDS", None)

    out = run_cli("run", "--def")

    assert out.exit_code == 0, out.output
    assert read_json(storage.history_path("defensive", "BTC/USDT:USDT"))[0]["result"] == "WIN"
    assert exchange.sleeps == [2.0]


def test_an_outage_on_one_strategy_does_not_stop_the_other(run_cli, exchange, gemini, clock, monkeypatch, tmp_path):
    """Defensive has an open trade whose check fails; Greedy has none and still runs."""
    stub_liquidation_feed(monkeypatch, exchange)
    ledger_path = storage.ledger_path("defensive", "BTC/USDT:USDT")
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    storage.write_ledger(ledger_path, {
        "symbol": "BTC/USDT:USDT",
        "status": "OPEN",
        "entry_timestamp": clock.epoch - 1800,
        "verdict": "GO LONG",
        "entry_price": 67000.0,
        "stop_loss": 66000.0,
        "take_profit": 68500.0,
        "position_size_usd": 6700.0,
    })
    # Exhaust retries on Defensive's open-position check (3 attempts), then succeed for Greedy + cycle
    original = exchange.fetch_ohlcv
    calls = {"n": 0}

    def fail_first_check(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] <= config.EXCHANGE_MAX_ATTEMPTS:
            raise ccxt.NetworkError("outage")
        return original(*args, **kwargs)

    exchange.fetch_ohlcv = fail_first_check
    gemini.script = cycle_replies(None, "SIT ON HANDS")

    out = run_cli("run")

    assert out.exit_code == 1
    assert "Could not fetch market data to check the open DEFENSIVE trade" in out.output
    assert "Greedy Verdict: SIT ON HANDS" in out.output


# --- v2 Futures & Closed-Candle Helpers ---


def test_filter_closed_candles_drops_only_forming_bar():
    tf_ms = data.TIMEFRAME_MS["15m"]
    df = pd.DataFrame(
        [
            [1_000_000_000_000, 100.0, 105.0, 99.0, 102.0, 10.0],
            [1_000_000_000_000 + tf_ms, 102.0, 106.0, 101.0, 104.0, 12.0],
            [1_000_000_000_000 + 2 * tf_ms, 104.0, 108.0, 103.0, 107.0, 5.0],
        ],
        columns=["timestamp", "open", "high", "low", "close", "volume"],
    )
    # Now is 100 ms past the 3rd bar's open -> 1st and 2nd are closed, 3rd is still forming
    now_ms = 1_000_000_000_000 + 2 * tf_ms + 100
    closed = data.filter_closed_candles(df, "15m", now_ms=now_ms)
    assert len(closed) == 2
    assert closed["timestamp"].tolist() == [1_000_000_000_000, 1_000_000_000_000 + tf_ms]


def test_fetch_futures_ohlcv_and_liquidation_inputs_offline(exchange):
    tf_ms = data.TIMEFRAME_MS["15m"]
    t0 = 1_700_000_000_000
    exchange.candles["15m"] = [
        [t0, 50000.0, 50100.0, 49900.0, 50050.0, 100.0],
        [t0 + tf_ms, 50050.0, 50200.0, 50000.0, 50150.0, 20.0],
    ]
    exchange.fetch_funding_rate = lambda symbol: {"fundingRate": 0.0001}

    def fake_handler(request: httpx.Request) -> httpx.Response:
        if "openInterestHist" in request.url.path:
            return httpx.Response(200, json=[{"timestamp": t0, "sumOpenInterest": "1000", "sumOpenInterestValue": "50000000"}])
        if "topLongShortPositionRatio" in request.url.path:
            return httpx.Response(200, json=[{"timestamp": t0, "longShortRatio": "1.5"}])
        if "takerlongshortRatio" in request.url.path:
            return httpx.Response(200, json=[{"timestamp": t0, "buySellRatio": "1.2"}])
        return httpx.Response(404, json={})

    client = httpx.Client(transport=httpx.MockTransport(fake_handler))
    result = data.fetch_liquidation_inputs("BTC/USDT:USDT", "15m", limit=2, client=client, now_ms=t0 + tf_ms + 5_000)

    assert len(result["ohlcv"]) == 1  # forming bar dropped
    assert result["funding_rate"] == pytest.approx(0.0001)
    assert float(result["oi"].iloc[0]["sumOpenInterestValue"]) == 50_000_000.0
    assert float(result["top_ls"].iloc[0]["longShortRatio"]) == 1.5
    assert float(result["taker"].iloc[0]["buySellRatio"]) == 1.2


def test_fetch_1m_candles_since_paginates_dedupes_and_drops_forming(exchange):
    t0 = 1_700_000_040_000
    # 1201 bars -> page 1 returns 1000, page 2 returns 201 (last one forming)
    exchange.candles["1m"] = [
        [t0 + i * 60_000, 100.0, 101.0, 99.0, 100.5, 1.0]
        for i in range(1201)
    ]
    now_ms = t0 + 1200 * 60_000 + 5_000  # 1200th bar is closed, 1200+1th? Wait: index 1200 opens at +1200*60s so still forming!
    bars = data.fetch_1m_candles_since("BTC/USDT:USDT", t0, now_ms=now_ms)
    assert len(bars) == 1200
    assert bars[0][0] == t0
    assert bars[-1][0] == t0 + 1199 * 60_000


def test_fetch_minute_ticks_filters_strictly_to_minute_and_returns_none_on_error(exchange):
    min_open = 1_700_000_040_000
    exchange.trades[min_open] = [
        {"timestamp": min_open - 1, "price": 99.0, "id": "prev"},
        {"timestamp": min_open + 100, "price": 100.5, "id": "in1"},
        {"timestamp": min_open + 59_999, "price": 101.0, "id": "in2"},
        {"timestamp": min_open + 60_000, "price": 102.0, "id": "next"},
    ]
    ticks = data.fetch_minute_ticks("BTC/USDT:USDT", min_open)
    assert ticks == [
        {"timestamp": min_open + 100, "price": 100.5, "id": "in1"},
        {"timestamp": min_open + 59_999, "price": 101.0, "id": "in2"},
    ]

    exchange.error = ccxt.BadSymbol("nope")
    assert data.fetch_minute_ticks("BTC/USDT:USDT", min_open) is None


def test_fetch_funding_payments_filters_to_hold_window(exchange):
    start_ms = 1_700_000_000_000
    end_ms = start_ms + 8 * 3_600_000
    exchange.funding_history = [
        {"timestamp": start_ms, "fundingRate": 0.0001},            # exact start: ignored
        {"timestamp": start_ms + 3_600_000, "fundingRate": 0.0002},
        {"timestamp": end_ms + 1, "fundingRate": 0.0003},          # after exit: ignored
    ]
    events = data.fetch_funding_payments("BTC/USDT:USDT", start_ms, end_ms)
    assert events == [{"timestamp": start_ms + 3_600_000, "fundingRate": 0.0002}]
